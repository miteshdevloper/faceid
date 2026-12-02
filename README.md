# faceid — 100-person face + body recognition, 48 MB, CPU-only, fully offline

A complete recognition system that runs on a laptop with no GPU, no cloud calls,
and no training step:

- **YuNet** finds faces (0.23 MB), **SFace** turns each face into a 128-D vector
  (38.7 MB), and a cosine gallery decides *who* it is — or that it is nobody known.
- For CCTV, **YOLOv5n** finds full bodies (7.9 MB) and **OSNet x0.25** turns each
  body into a 512-D vector (0.91 MB). Face and body scores are blended at match
  time, so a side/back view or a poor face crop can still be recognized, and a
  face-only enrollment still works.

```
webcam / RTSP frame
  ├─ YuNet detect ──► SFace 128-D ─┐
  └─ YOLOv5n person ─► OSNet 512-D ┴─► weighted cosine fusion ─► identity / unknown
```

Everything stays on this machine. No API keys, no uploads, no inference server.

## Measured results

Evaluated on **LFW**, the standard *unconstrained* face benchmark (real people,
varied lighting, pose, age, image quality). Protocol: 100 identities, 3 photos
each to enroll, up to 20 unseen photos each to test. Nothing is trained; the
only step is storing 300 embeddings.

| metric | value |
|---|---|
| identities | 100 |
| enrolled images | 300 (3 per person) |
| test images | 1,726 unseen photos |
| **top-1 accuracy (closed set)** | **99.65%** |
| top-5 accuracy | 99.65% |
| top-1, macro-averaged per identity | 99.64% |
| equal error rate (verification) | 0.81% |
| TAR @ FAR = 1e-3 | 97.68% |
| unknown people correctly rejected | 100 / 100 images (20 people) |
| latency per face (detect + embed) | 24 ms (~42 faces/s) |
| model size on disk | 38.93 MB |
| peak RAM (incl. Python + OpenCV) | 148 MB |

Measured on an AMD Ryzen laptop CPU (12 threads), Python 3.12, OpenCV 5.0.
Reproduce it yourself: `python -m faceid demo`

The FAR-based threshold in this table is calibrated on the evaluation split.
A gallery built with `enroll` instead calibrates it from within/cross-identity
pairs in the enrollment data alone, so no test images are needed at deployment.

A literal "100x better accuracy" is not meaningful from 99.65% top-1 — that
would mean a 0.0035% error rate, effectively perfect. Real gains come from
better enrollment, more signal per frame, and caching:

- The webcam page captures an **8-frame burst** and drops blurry/dark/small/
  low-confidence frames before averaging the good ones into each identity.
- CCTV enrollment captures **full-body samples** as well as face samples, with
  quality gates that reject cut-off or tiny bodies.
- Both live modes cache an embedding while a person/head is essentially
  stationary, but still re-detect every frame.

### Live speed

The server detects on **every** frame, but caches a face/body embedding while
its box and landmarks stay essentially unchanged (IoU > 0.85, mean landmark
shift < 4 px, at most 5 reused frames). Movement, a new person, or an
enrollment invalidates the cache. Measured on the Ryzen laptop CPU:

| path | median latency |
|---|---|
| fresh face embedding (detect + align + embed + match) | ~12.7 ms (~79 fps) |
| cached face embedding (detect + match only) | ~5.7 ms (~175 fps) |
| OSNet body embedding, batch 1 | ~1.9 ms |

The face path posts at ~10 updates/sec with plenty of headroom. Each
`/identify` result includes `"cached": true|false`. Lower `--max-side` if you
need group photos to run faster; keep the default for accuracy. For CCTV, use
the camera's **sub-stream** (lower resolution) for lower latency and the main
stream only when detail matters.

Want it even smaller? `scripts/quantize_model.py` exports a **9.9 MB** INT8
copy of SFace whose embeddings match fp32 at cosine **0.9968** — but dynamic
INT8 is *slower* on CPU, so it is opt-in and not the default path.

## Install

```bash
cd faceid
pip install -r requirements.txt
python -m faceid models      # downloads/verifies all five ONNX weights (~48 MB total)
```

Face weights come from the official OpenCV model zoo. Body weights are
YOLOv5n ONNX and OSNet x0.25 MSMT17 ONNX; the OSNet graph is patched once at
runtime to accept dynamic batch size, which makes batch-1 inference ~10x faster
than the original fixed-batch-16 export.

## Quick start

```bash
# 1. full end-to-end: fetch LFW, enroll 100 people, evaluate, save a gallery
python -m faceid demo

# 2. identify your own photo against that gallery
python -m faceid identify photo.jpg --verbose

# 3. latency + throughput
python -m faceid benchmark
```

`demo` prints a table like the one above and writes `galleries/lfw100.npz`.
A tiny 3-person sample folder is included at `data/demo_faces` if you want to
try `enroll` without downloading LFW.

## Use your own faces

Any folder of `identity/image.jpg` works — no CSV, no annotations:

```
my_faces/
  alice/  a1.jpg a2.jpg a3.jpg
  bob/    b1.jpg b2.jpg
  carol/  c1.jpg
```

```bash
# enroll (3 images per person is plenty; more is better)
python -m faceid enroll --data my_faces --out galleries/team.npz --per-id 3

# identify
python -m faceid identify new_photo.jpg --gallery galleries/team.npz

# see how well the gallery separates your people
python -m faceid evaluate --data my_faces --identities 0 --per-id 2
```

Enrollment accepts 1 image per person, but **3–5 different photos** (angles,
lighting, glasses on/off) markedly improves robustness.

## Webcam page + JSON API

```bash
python -m faceid serve --gallery galleries/lfw100.npz --port 8000
```

Open **http://127.0.0.1:8000** in your browser and allow camera access.
The page draws live boxes/names, has an **Enroll** mode (adds your face to the
gallery from the camera), and accepts a photo upload as a fallback. All frames
stay on this machine.

The same server exposes:

```bash
curl -s localhost:8000/health
curl -s localhost:8000/gallery
curl -s -X POST localhost:8000/identify \
  -H 'Content-Type: application/json' \
  -d "{\"image\":\"$(base64 -w0 photo.jpg)\"}"
curl -s -X POST localhost:8000/enroll \
  -H 'Content-Type: application/json' \
  -d "{\"name\":\"alice\",\"images\":[\"$(base64 -w0 a.jpg)\",\"$(base64 -w0 b.jpg)\"]}"
```

`image` may be raw base64 or a `data:image/...;base64,...` URL (the browser
sends the latter). `/enroll` accepts one `image` or a burst of up to 32
`images`. For each frame it detects the largest face, rejects frames that are
too small, low-confidence, too dark/bright, or blurry, embeds the good ones,
appends them to the identity's centroid, and saves the gallery file back to
disk. The webcam page captures an 8-frame burst automatically.

Response:

```json
{"faces":[{"identity":"alice","known":true,"score":0.78,"margin":0.31,
  "cached":true,
  "top":[{"identity":"alice","score":0.78},{"identity":"carol","score":0.47}],
  "box":[41,52,120,120]}]}
```

`known:false` means the face passed detection but no enrolled identity was
close enough (below threshold, or too ambiguous between the top two).

## CCTV mode: face + body recognition

This is the mode for a mounted camera. It reads an RTSP stream directly, keeps
only the newest decoded frame (no growing queue), overlays person boxes and
face boxes, and blends the face and body similarities.

### 1. Where to mount the camera

Mount it so the **whole body and the face are both visible**:

| setting | recommendation | why |
|---|---|---|
| height | **2.5–3 m** above the floor | keeps face and feet in frame with a natural downward angle |
| tilt | **10–20° down** | avoids a ceiling-only view and reduces perspective distortion |
| distance | **2–5 m** from the walking line | gives a usable face (~80–120 px) and body (>180 px) |
| framing | leave ~10% margin around head and feet | cut-off bodies are rejected during capture |
| lighting | even, frontal light; avoid windows/behind-light | silhouettes destroy both face and body embeddings |
| mounting | rigid, no sway/vibration | blur ruins embeddings more than low resolution does |
| stream | sub-stream for live speed, main stream for quality | the saved CP Plus URL already uses `subtype=1` |

Avoid doorways where people are half cut off, tight corners with extreme yaw,
and direct backlight. If the face is tiny, move the camera closer or narrow its
field of view rather than relying on body ReID alone.

### 2. Connect the RTSP source

The live commands read the RTSP URL from, in order:

1. `--rtsp "rtsp://..."`
2. `FACEID_RTSP_URL` environment variable
3. `D:\converter\camera_url.txt` (the ATL KA CHASMMA converter's saved URL)

Credentials are masked in console output. Default transport is low-latency
UDP; add `--tcp` if your network drops frames or the stream freezes.

### 3. Enroll a person's body (+ face)

```bash
python -m faceid cctv-capture --name "Alice" --shots 20 --interval 1 --show
```

Stand/slow-walk in front of the mounted camera for the capture. The command:

- finds the largest detected person each second,
- rejects bodies that are cut off, too small (`--min-body-height`, default 180 px),
  or have an implausible aspect ratio,
- detects a face inside that person box and rejects dark/blurry alignments,
- stores a 512-D OSNet body embedding, and a 128-D SFace embedding when the
  face is usable, for that name,
- saves both `galleries/lfw100.npz` and `galleries/lfw100.body.npz`.

Take **15–30 samples over several seconds**, with small turns and a couple of
different walking positions. If people change clothes often, enroll a few
outfits; body ReID is clothing-sensitive, so the face signal carries identity
when clothing changes.

### 4. Run the live CCTV page

```bash
python -m faceid cctv --port 8000
```

Open **http://127.0.0.1:8000**. It shows the annotated MJPEG feed plus live
fused/face/body scores, stream status and frame lag. The original webcam UI is
still available at **http://127.0.0.1:8000/webcam** in CCTV mode.

Extra endpoints:

```bash
curl -s localhost:8000/cctv/latest   # identity, scores, lag, process time
curl -s localhost:8000/gallery       # face + body gallery summaries and weights
```

Blending is `0.65 * face + 0.35 * body` by default. Change it with
`--face-weight` / `--body-weight` (and `--body-threshold`, default `0.55`).
A person enrolled face-only still matches; missing modalities simply don't
contribute.

### 5. If recognition is weak on your camera

1. Check `/cctv/latest`: `status` must be `live` and `lag_ms` low. If it says
   `reconnecting`, fix the RTSP path/network or use `--tcp`.
2. Look at `width`/`height` and the overlay. If the body is <180 px tall or the
   face is <80 px, reposition the camera or use its main stream.
3. Re-enroll with more samples at the exact mounting height and lighting.
4. If clothing varies a lot, raise `--face-weight` (e.g. 0.8/0.2). If faces are
   frequently turned away or masked, lower it (e.g. 0.4/0.6).
5. Keep `--person-score` around 0.45; raising it drops darker/farther people.

## CLI reference

| command | purpose |
|---|---|
| `models` | download / verify face + body ONNX weights |
| `data` | fetch and describe LFW |
| `enroll` | build a face gallery from a folder |
| `identify` | label faces in images |
| `evaluate` | accuracy, EER, TAR@FAR, open-set rejection, latency |
| `demo` | everything face-related, end to end |
| `benchmark` | ms/face and faces/s |
| `cctv-capture` | enroll body (+ face) from an RTSP camera |
| `serve` | webcam page + tiny JSON HTTP API (optionally `--rtsp`) |
| `cctv` | live CCTV face + body page (RTSP from saved source by default) |

Useful flags: `--per-id`, `--agg {max,centroid,mean}`, `--far` (calibration
target), `--margin`, `--max-side` (downscale before detection), `--top`,
`--shots`, `--interval`, `--min-body-height`, `--tcp`, `--face-weight`,
`--body-weight`.

## Tuning notes

- **`--agg max`** (default for body) scores an identity by its best enrolled
  sample. Most robust when samples vary a lot.
- **`--agg centroid`** (default face gallery) averages each identity into one
  vector; cheaper at scale and stable with many clean samples.
- **`--margin`** adds a "top-1 must beat top-2 by X" rule. Raise it (0.05–0.15)
  if you see look-alikes being confused; lower it if real users are rejected.
- **`--far`** sets the threshold target when enrolling. 1e-3 is strict, 1e-2 is
  friendlier.
- **Small faces**: detection runs on the long side capped at `--max-side`
  (default 1024). Raise it for group photos, lower it for speed.

## Known limits

- SFace is strongest on frontal, reasonably large faces. Heavy profile,
  sunglasses, masks, or <40 px faces will degrade accuracy.
- Body ReID is a **soft signal**: clothing, carrying objects, occlusion,
  camera angle and lighting change a body embedding. It helps fusion, but it
  is not a substitute for a good face capture.
- A literal 100x accuracy gain from 99.65% top-1 is not possible; the practical
  gains here are robustness, full-body signal when the face is poor, and lower
  per-frame latency.
- This is a recognition library, not a biometric security system. Liveness /
  anti-spoofing is not included — a printed photo can fool it.
- Face recognition is regulated (GDPR/BIPA/CCPA). Get consent and keep
  embeddings, not photos, where you can.

## Layout

```
faceid/
  faceid/
    detect.py       YuNet wrapper (scaling, bbox + landmarks)
    embed.py        SFace wrapper (align, 128-D, cosine)
    gallery.py      enrollment, aggregation, thresholds, save/load
    evaluate.py     splits, top-1/EER/TAR@FAR, open-set, benchmark
    data.py         LFW + folder datasets, deterministic splits
    person.py       YOLOv5n person detector + OSNet 512-D body embeddings
    fusion.py       dual face/body galleries and weighted score fusion
    cctv.py         low-latency RTSP reader + overlay drawing
    cli.py          all commands + web/CCTV servers
    web/index.html  webcam UI (no build step, no dependencies)
    web/cctv.html   CCTV MJPEG UI
  tests/            gallery/matching unit tests (no data needed)
  models/           ONNX weights (auto-downloaded)
  galleries/        face gallery + body gallery
```

## Tests

```bash
python -m pytest tests -q
```

## Strong crowd recognition engine

The default YuNet/SFace path is retained for low-resource use. For a larger,
high-accuracy deployment, install `insightface` and `faiss-cpu`, build the
strong gallery, and run:

```powershell
python scripts\build_strong_gallery.py --identities 1000 --per-id 2
python -m faceid strong --gallery galleries/buffalo_l_lfw1000.npz --port 8002
```

Open `http://127.0.0.1:8002`. This path uses InsightFace `buffalo_l`:
SCRFD-10G detection, ArcFace ResNet-50 512-D embeddings, 2D/3D landmark
alignment, and a FAISS inner-product index. It detects multiple faces and is
configured for up to 1,000 faces per frame. Larger input resolution improves
small-face/crowd recall but costs CPU time.

The `buffalo_l` model pack is distributed by InsightFace for non-commercial
research use. Check its upstream model license before commercial deployment.

On an NVIDIA machine the strong server uses the fastest provider it can
actually load. See **GPU acceleration** below. WebGPU is not used for the
model inference: the model runs in the local Python service, while the browser only
renders the video and boxes. Both the CCTV page and `/webcam` now draw every
detected face as a clickable box. Unknown faces are **not** prompted
automatically; click an unknown box, enter the name, and it is marked present.
The active gallery starts empty at
`galleries/buffalo_l_active.npz`. The webcam page has a **Turbo** checkbox
(enabled by default) that uses a 320px detector and skips crowd tiles for much
faster single-face recognition; uncheck it to scan wide crowds at full recall.
The CCTV page uses person-guided detection by default. Face boxes are tracked
and interpolated in the browser at 60 fps, so the overlay follows movement
smoothly even while inference runs at its own rate.

### GPU acceleration

`--gpu auto` (the default) builds a provider chain and uses the first one the
target machine can actually start:

| Order | Provider | What it does |
|---|---|---|
| 1 | `tensorrt` | FP16 TensorRT engines, built once and cached in `~/.faceid/tensorrt` |
| 2 | `cuda` | cuDNN `EXHAUSTIVE` kernel search, max conv workspace, fixed arena |
| 3 | `cpu` | fallback, all cores |

ONNX Runtime **advertises** `TensorrtExecutionProvider` even when the native
`nvinfer` library is missing, so the engine probes the library at startup and
silently degrades instead of crashing. `/health` reports the provider that
actually won, and `--gpu tensorrt|cuda|cpu` forces one.

Deploying to a machine with an NVIDIA GPU:

```powershell
pip install -r requirements.txt          # installs onnxruntime-gpu
pip install tensorrt-cu12                # only if you want TensorRT; match your CUDA major
python -m faceid strong --gpu auto --det-size 640 --port 6162
```

TensorRT needs a CUDA 12 build of the runtime; without it the server runs on
tuned CUDA and still works. The first TensorRT start is slow because engines
are compiled, then cached. `FACEID_DISABLE_TENSORRT=1` skips TensorRT and
`FACEID_TRT_CACHE=<dir>` moves the engine cache.

Other GPU controls:

```powershell
--profile auto         # edge/balanced/quality/max chosen from VRAM + RAM
--det-size 960         # override the profile canvas (640 is fastest)
--no-fp16              # full-precision TensorRT engines
--model antelopev2     # ResNet-100 ArcFace, needs its own gallery
```

Nothing in this path is cloud-based: all inference stays on the target machine.

### Small edge box: 4 GB VRAM / 8 GB RAM / i5

`--profile auto` detects the card and RAM, then applies a memory-safe preset.
A 4 GB card gets `edge`, which is the fast-and-strong combination for this
class of machine: body detection moves to the GPU, so small faces come from
magnified head crops instead of the 9x full-frame tiling pass.

| Profile | Trigger | Canvas | Tiles | TRT workspace | Target |
|---|---|---|---|---|---|
| `edge` | VRAM <= 4.5 GB | 640 | off | 384 MB | 4 GB laptop/desktop GPU |
| `balanced` | <= 6.5 GB | 640 | off | 768 MB | 6 GB GPU |
| `quality` | <= 12 GB | 960 | on | 1.5 GB | 8-12 GB GPU |
| `max` | > 12 GB | 1280 | on | 2 GB | workstation |
| `cpu` | no GPU / forced | 640 | off | 0 | CPU-only |

Recommended command for that box:

```powershell
python -m faceid strong --gpu auto --profile auto --port 6162
```

What the profile does to protect 8 GB of RAM:

- **Body detection (YOLOv5n) runs on the GPU**, not the i5 — that removes the
  ~70 ms/frame CPU cost that guided mode used to add.
- **Only the newest decoded frame is kept**; the RTSP reader never queues, so
  a slow frame is dropped instead of buffered.
- **Unknown-face review is capped** (80 crops on an 8 GB box), because those
  thumbnails are the largest live objects.
- **ONNX worker threads are capped** at cores-1, so the desktop and browser
  stay responsive.
- **TensorRT workspace is build-time scratch**, released after engines are
  cached in `~/.faceid/tensorrt`; runtime VRAM is far below the workspace size.

Check what the box actually chose:

```powershell
curl http://127.0.0.1:6162/health
```

```json
{"engine":"buffalo_l","det_size":640,
 "profile":{"name":"edge","vram_mb":4096,"ram_mb":8192,
            "ram_budget_mb":5592,"threads":3,
            "tiles":false,"guided":true,"gpu_used_mb":1180}}
```

To go stronger on the same 4 GB card, enroll into an `antelopev2` gallery
(ResNet-100 ArcFace). The server follows the gallery's model automatically:

```powershell
python -m faceid strong --gallery galleries/antelopev2_active.npz --port 6162
```

### Model selection and gallery compatibility

`buffalo_l` (SCRFD-10G detector + ArcFace R50) is the default and the best
speed/accuracy balance. `antelopev2` swaps in ArcFace **ResNet-100** (Glint360K)
for better low-light and profile matching, at roughly 2x the recognition cost.

ArcFace embeddings are **not interchangeable between packs**. A gallery records
the model that built it, and the server refuses to start on a mismatch rather
than silently returning wrong names:

```powershell
# first run downloads the antelopev2 pack, then enroll into a separate gallery
python -m faceid strong --model antelopev2 \
  --gallery galleries/antelopev2_active.npz --port 6162
```

Existing galleries without model metadata are treated as `buffalo_l`.

### Person-guided small-face detection

Full-frame detection is only half the crowd problem: a face 30 px tall in a
1080p frame is near SCRFD's recall limit no matter how many tiles are used.
The strong server therefore also runs YOLOv5n person detection on a 960 px
copy of the frame. Each person's head region is cropped, magnified, and passed
through SCRFD again at a 320 px canvas; the results are mapped back to
full-frame coordinates and deduplicated against the full pass.

Person boxes are refreshed at most every 0.75 s and cached between frames, so
the cost is amortized. On the webcam's Turbo path YOLO only runs when the fast
SCRFD pass found no face at all, which keeps normal close-up guidance fast.
Disable the feature with `--no-person-guided`; tune the refresh with
`--person-interval` and the YOLO threshold with `--person-score`.

Tiled detection is still available with `--crowd-tiles on`. In the default
`auto` mode tiles are used only when person guidance is unavailable, because a
1080p tiled pass costs roughly nine times a full-frame pass. Use `on` for
group photos or scenes where bodies are hidden and only faces are visible. The
`/strong/latest` payload reports `detector.used`, `detector.persons`,
`detector.guided_faces`, and `detector.guided_ms` for each processed frame.

### Detection benchmark

`python -m faceid detbench <image-folder>` compares `full`, `tiles`, `guided`,
and `guided+tiles` on the same images. A folder laid out as
`root/<identity>/*.jpg` also reports top-1 recognition against the gallery;
a flat folder reports face counts and latency. Each mode is warmed up, timed,
and compared against the full pass by IoU, so the `+vs full` column shows faces
that mode recovered and `-vs full` shows faces it lost.

```powershell
python -m faceid detbench data\demo_faces --gallery galleries\buffalo_l_active.npz `
  --limit 30 --repeats 3 --json bench.json
```

On a synthetic 1080p set with 64 px faces, full-frame found 1 of 3 at ~79 ms,
while tiling found 3 of 3 at ~726 ms. Guided detection is the cheaper way to
recover small faces when people are visible; tiling remains the fallback for
face-only scenes.

The server also warms both CUDA
models at startup to remove the first-frame stall. The webcam page now lists
all locally attached video devices (built-in laptop camera, USB/desktop webcam,
OBS Virtual Camera, etc.); the chosen camera is remembered in the browser. For
a webcam on a *different* computer, run this app on that computer or feed its
stream into the existing RTSP/CCTV path. New enrollments and click-to-name
actions save a small face avatar; the attendance dashboard renders these as
animated image cards with status badges, hover lift, staggered entrance, angle
thumbnails, and respect for `prefers-reduced-motion`.

### Registered Faces page

Face registration lives on its own page:

```text
http://127.0.0.1:8000/registered
```

It has the camera picker, a name field, and the five guided-angle buttons.
The local webcam and CCTV pages no longer prompt for a name; clicking an
unknown box opens `/registered?track_id=...`, where the person is named and
registered. `/register` and `/registered.html` are aliases.

The page also shows live **head-position guidance** while the camera is on. The
overlay tells you what to fix — e.g. "Move closer", "Move left to center your
face", "Turn your head to the LEFT", "Lift your chin slightly", "Good — hold
still". During registration the five steps wait until the current pose looks
right before capturing, instead of blindly grabbing a frame every 1.4 seconds.
The local webcam page shows the same guidance for a centered front-facing pose.

Detection stays fast because guidance reuses the same `POST /identify` call
with `fast: true` (320 px SCRFD canvas). Raising the browser capture request to
1080p improves the saved registration crops without slowing the detector.

### Track-level evidence, not one-frame attendance

The live engine no longer marks attendance from a single good frame. Each
tracked person accumulates quality-weighted similarity evidence. A track is
reported as:

- `known` only after at least 3 good observations and about 1 second of track
  history;
- `uncertain` while evidence is still building or conflicting;
- `unknown` when no enrolled identity fits.

Only `known` tracks write attendance. If a different face appears in the same
screen position, the tracker checks the ArcFace embedding against the old track
before reusing its ID, so a confirmed person cannot hand their identity to
someone else. Short missed detections keep the track alive for 1.5 seconds
instead of restarting evidence.

The live overlays show `checking …` for uncertain tracks and `unknown` for
unmatched faces. `POST /identify` returns `quality` and `decision` fields for
each face, including evidence hits, dwell time, confidence, and the evidence
scores behind the decision.

### Multi-angle profiles (not one reference photo)

Guided enrollment saves a **labeled profile** for each person: front,
slight-left, left-profile, slight-right, right-profile. Frames that are almost
identical are rejected as the same angle, at least 3 distinct angles are
required, and enrolling the same name again **replaces** the old profile.
Click-to-name saves the current angle immediately, then keeps collecting up to
6 distinct angles for 5 seconds while that track stays visible. Recognition
compares against every saved angle and shows `support/samples` on the overlay.

### Cleaning up duplicate identities

If the same person was enrolled under different names, their samples are split
across profiles and the margin between the top two names shrinks. Inspect and
fix the gallery explicitly:

```powershell
python -m faceid gallery list
python -m faceid gallery merge "old name" "canonical name"
python -m faceid gallery rename "old name" "canonical name"
python -m faceid gallery remove "wrong name"
```

Merging moves samples that are not near-duplicates of the target, then removes
the source profile. Restart the server after editing the gallery so it reloads
the file; otherwise the in-memory copy can overwrite your change on the next
enrollment.

Important: ArcFace cannot identify the back of a head — no face embedding
exists there. A "360°" profile here means every usable face angle from frontal
through strong left/right profile. Keep the guided turns within that range.

### Remote review when you are not there

Unknown faces are queued locally for 10 minutes as small crops in
`GET /unknowns`. Open `/attendance` over Tailscale/ZeroTier, type a name beside
an unknown crop, and press **Mark**. `POST /unknowns/mark` saves that face into
the gallery and marks attendance even if the live track has already expired.
Known faces are removed from the queue automatically, and repeated sightings of
the same unknown are merged instead of creating duplicate cards. No cloud or
external service is used.
