"""HTTP server for the high-accuracy buffalo_l crowd recognizer."""

from __future__ import annotations

import base64
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse
from urllib.request import urlopen

import cv2
import numpy as np

from .attendance import AttendanceStore
from .cctv import RTSPReader
from .config import attendance_db_path, default_rtsp_url, live_gallery_path
from .evidence import TrackEvidenceEngine
from .guided import GuidedFaceDetector
from .person import PersonDetector
from .strong import StrongFaceEngine, StrongGallery, cosine, face_quality
from . import models
from . import gpu
from . import hardware

# Two frames this similar are the same angle, not a new reference view.
DUPLICATE_CUTOFF = 0.985
CAPTURE_SECONDS = 5.0
MAX_CAPTURE_ANGLES = 6
UNKNOWN_TTL = 600
REVIEW_DEDUPE = 0.93
TRACK_TTL = 1.5
TRACK_REID_CUTOFF = 0.35
MIN_EVIDENCE_HITS = 3
DWELL_SECONDS = 1.0
MIN_EVIDENCE_QUALITY = 0.30

# Approximate nose offset from the eye midpoint, normalized by eye distance.
# Positive means the person has turned to their LEFT (toward image right).
VIEW_YAW = {
    "front": 0.0,
    "sample": 0.0,
    "live-front": 0.0,
    "reviewed": 0.0,
    "slight-left": 0.14,
    "slight-right": -0.14,
    "left-profile": 0.34,
    "right-profile": -0.34,
}


def no_face_guidance() -> dict:
    message = "Look at the camera — no face detected"
    return {
        "message": message,
        "level": "error",
        "ready": False,
        "issues": [{"level": "error", "text": message}],
        "yaw": None,
        "pitch": None,
        "face_ratio": 0.0,
        "center": [0.5, 0.5],
        "target_view": None,
    }


def pose_guidance(face, image: np.ndarray, target_view: str | None = None) -> dict:
    """Turn detector geometry into simple 'move your head' instructions."""
    h, w = image.shape[:2]
    x, y, bw, bh = StrongFaceEngine.box(face)
    issues: list[tuple[str, str]] = []
    face_ratio = bh / max(1, h)
    cx = (x + bw / 2) / max(1, w)
    cy = (y + bh / 2) / max(1, h)

    if face_ratio < 0.16:
        issues.append(("error", "Move closer — your face is too small"))
    elif face_ratio < 0.26:
        issues.append(("warn", "Move a little closer"))
    elif face_ratio > 0.72:
        issues.append(("error", "Move back — your face is too close"))
    elif face_ratio > 0.58:
        issues.append(("warn", "Move back a little"))

    if cx < 0.28:
        issues.append(("warn", "Move right to center your face"))
    elif cx > 0.72:
        issues.append(("warn", "Move left to center your face"))
    if cy < 0.30:
        issues.append(("warn", "Move down — your face is too high in the frame"))
    elif cy > 0.72:
        issues.append(("warn", "Move up — your face is too low in the frame"))

    yaw = pitch = None
    kps = getattr(face, "kps", None)
    if kps is not None and len(kps) >= 3:
        pts = np.asarray(kps, dtype=np.float32)
        eye_gap = float(np.linalg.norm(pts[0] - pts[1]))
        if eye_gap > 1e-3:
            eye_mid = (pts[0] + pts[1]) * 0.5
            yaw = float((pts[2][0] - eye_mid[0]) / eye_gap)
            pitch = float((pts[2][1] - eye_mid[1]) / eye_gap)
            target = VIEW_YAW.get(str(target_view or "front").lower(), 0.0)
            tolerance = 0.09 if abs(target) < 0.2 else 0.13
            delta = yaw - target
            if delta > tolerance:
                level = "error" if delta > 0.28 else "warn"
                issues.append((level, "Turn your head to the RIGHT"))
            elif delta < -tolerance:
                level = "error" if delta < -0.28 else "warn"
                issues.append((level, "Turn your head to the LEFT"))
            if pitch > 0.73:
                issues.append(("warn", "Lift your chin slightly"))
            elif pitch < 0.37:
                issues.append(("warn", "Lower your chin slightly"))

    crop = image[max(0, y):min(h, y + bh), max(0, x):min(w, x + bw)]
    if crop.size:
        mean = float(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).mean())
        if mean < 55:
            issues.append(("warn", "Move into brighter light"))
        elif mean > 215:
            issues.append(("warn", "Reduce glare on your face"))

    priority = {"error": 0, "warn": 1, "ok": 2}
    issues.sort(key=lambda item: priority[item[0]])
    if not issues:
        issues.append(("ok", "Good — hold still"))
    level, message = issues[0]
    return {
        "message": message,
        "level": level,
        "ready": level == "ok",
        "issues": [{"level": item[0], "text": item[1]} for item in issues],
        "yaw": round(yaw, 3) if yaw is not None else None,
        "pitch": round(pitch, 3) if pitch is not None else None,
        "face_ratio": round(face_ratio, 3),
        "center": [round(cx, 3), round(cy, 3)],
        "target_view": target_view,
    }


def _decode(payload: dict) -> np.ndarray:
    raw = payload.get("image")
    if not isinstance(raw, str) or not raw:
        raise ValueError("missing image")
    if raw.startswith("data:"):
        raw = raw.split(",", 1)[-1]
    image = cv2.imdecode(np.frombuffer(base64.b64decode(raw), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("cannot decode image")
    return image


def _thumb(image: np.ndarray, box: list[int], size: int = 160) -> str:
    """Small square JPEG avatar for the animated people cards."""
    x, y, w, h = [int(v) for v in box]
    pad = int(max(w, h) * 0.2)
    x1, y1 = max(0, x - pad), max(0, y - pad)
    x2, y2 = min(image.shape[1], x + w + pad), min(image.shape[0], y + h + pad)
    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        return ""
    ch, cw = crop.shape[:2]
    side = max(ch, cw)
    square = np.full((side, side, 3), 18, dtype=np.uint8)
    ox, oy = (side - cw) // 2, (side - ch) // 2
    square[oy:oy + ch, ox:ox + cw] = crop
    small = cv2.resize(square, (size, size), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
    return base64.b64encode(buf.tobytes()).decode() if ok else ""


def run(args) -> int:
    # Pick a memory-safe profile for this box, then let explicit flags win.
    # The profile keeps body detection on the GPU and avoids full-frame
    # tiling on 4 GB cards, which is where the speed actually comes from.
    requested = str(getattr(args, "profile", "auto") or "auto").lower()
    tune = hardware.recommend(requested)
    det = int(getattr(args, "det_size", None) or tune["det_size"])
    fp16 = bool(tune["fp16"]) and not bool(getattr(args, "no_fp16", False))
    gpu_mode = str(getattr(args, "gpu", "auto") or "auto")
    if tune["profile"] == "cpu":
        gpu_mode = "cpu"

    gallery = StrongGallery.load(args.gallery)
    # "auto" follows whatever model built the gallery, so a stronger pack
    # can be adopted by enrolling into a new gallery instead of a flag.
    model = str(getattr(args, "model", "auto") or "auto")
    if model == "auto":
        model = gallery.model or "buffalo_l"
    if gallery.model and gallery.model != model:
        raise SystemExit(
            f"gallery was built with {gallery.model!r} but --model is {model!r}; "
            f"ArcFace embeddings are not interchangeable. Re-enroll into a "
            f"separate gallery (for example galleries/{model}_active.npz)."
        )

    engine = StrongFaceEngine(
        det_size=(det, det),
        model=model,
        gpu_mode=gpu_mode,
        fp16=fp16,
        workspace_mb=int(tune["trt_workspace_mb"]),
        threads=int(tune["threads"]),
    )
    engine.warmup()
    info = engine.provider_info
    print(
        f"profile={tune['profile']} vram={tune['vram_mb']}MB ram={tune['ram_mb']}MB "
        f"threads={tune['threads']}"
    )
    print(
        f"engine: {engine.model} det={det} provider={info['active'].upper()} "
        f"fp16={info['fp16']} workspace={info['workspace_mb']}MB"
        + (f" (fallback: {'; '.join(info['attempts'])})" if info.get("attempts") else "")
    )

    person_detector = None
    if tune["guided"] and not getattr(args, "no_person_guided", False):
        try:
            person_model, _ = models.ensure_body_models(quiet=True)
            person_detector = PersonDetector(
                person_model,
                score_threshold=float(getattr(args, "person_score", 0.45)),
                providers=list(engine.providers),
                threads=int(tune["threads"]),
            )
            print(f"body detector: {person_detector.provider}")
        except Exception as exc:  # guidance is an enhancement, never a startup blocker
            print(f"person-guided detection disabled: {exc}")

    detector = GuidedFaceDetector(
        engine,
        person_detector,
        enabled=person_detector is not None,
        interval=float(getattr(args, "person_interval", 0.75)),
    )
    # Tiling costs ~9x a full 1080p pass.  When person guidance is available
    # it magnifies each head more cheaply, so auto mode prefers guidance.
    tile_mode = str(getattr(args, "crowd_tiles", "auto")).lower()
    use_tiles = tile_mode == "on" or (
        tile_mode == "auto" and person_detector is None and tune["tiles"]
    )
    evidence = TrackEvidenceEngine(
        threshold=gallery.threshold,
        margin_threshold=gallery.margin_threshold,
        min_hits=MIN_EVIDENCE_HITS,
        dwell_seconds=DWELL_SECONDS,
        min_quality=MIN_EVIDENCE_QUALITY,
    )
    attendance = AttendanceStore(args.attendance_db, on_time=args.on_time)
    lock = threading.Lock()
    frame_state = {"jpg": None, "seq": 0, "info": {"status": "connecting"}}
    rtsp_url = args.rtsp.replace("subtype=1", "subtype=0") if args.rtsp and not getattr(args, "no_rtsp", False) else None
    reader = RTSPReader(rtsp_url, fast=not args.tcp) if rtsp_url else None
    web = Path(__file__).parent / "web"
    tracks: dict[int, dict] = {}
    next_track_id = 1
    asked_tracks: set[int] = set()
    marked_tracks: set[int] = set()
    pending_captures: dict[int, dict] = {}
    unknown_queue: dict[int, dict] = {}
    next_review_id = 1

    def queue_unknown(track_id: int, embedding: np.ndarray, thumb: str, score: float) -> None:
        """Persist a small unknown-face crop for remote review."""
        nonlocal next_review_id
        now = time.time()
        with lock:
            for review_id, entry in list(unknown_queue.items()):
                if now - entry["last_seen"] > UNKNOWN_TTL:
                    unknown_queue.pop(review_id, None)
                    continue
                if cosine(embedding, entry["embedding"]) >= REVIEW_DEDUPE:
                    entry["track_id"] = track_id
                    entry["last_seen"] = now
                    entry["score"] = max(entry["score"], float(score))
                    if thumb and not entry.get("thumb"):
                        entry["thumb"] = thumb
                    return
            unknown_queue[next_review_id] = {
                "track_id": track_id,
                "embedding": np.asarray(embedding, dtype=np.float32).copy(),
                "thumb": thumb,
                "score": float(score),
                "first_seen": now,
                "last_seen": now,
            }
            next_review_id += 1
            # Bounded on 8 GB boxes: thumbnails are the largest live objects,
            # so drop the oldest reviews instead of growing without limit.
            while len(unknown_queue) > int(tune["unknown_queue_max"]):
                unknown_queue.pop(next(iter(unknown_queue)), None)

    def resolve_review(track_id: int, embedding: np.ndarray | None = None) -> None:
        with lock:
            for review_id, entry in list(unknown_queue.items()):
                same_track = entry["track_id"] == track_id
                same_face = embedding is not None and cosine(embedding, entry["embedding"]) >= REVIEW_DEDUPE
                if same_track or same_face:
                    unknown_queue.pop(review_id, None)

    def draw(
        image: np.ndarray,
        faces: list,
        matches: list[dict],
        decisions: list[dict] | None = None,
    ) -> np.ndarray:
        out = image.copy()
        for index, (face, match) in enumerate(zip(faces, matches)):
            decision = decisions[index] if decisions and index < len(decisions) else {}
            status = decision.get("status", "known" if match["known"] else "unknown")
            x1, y1, x2, y2 = [int(round(float(x))) for x in face.bbox]
            if status == "known":
                color = (70, 220, 100)
                label = (f"{decision.get('identity') or match['identity']} {match['score']:.2f} "
                         f"{match.get('support', 1)}/{match.get('samples', 1)}")
            elif status == "uncertain":
                color = (40, 190, 255)
                label = f"CHECKING {decision.get('identity') or '?'} {match['score']:.2f}"
            else:
                color = (40, 190, 255)
                label = f"UNKNOWN {match['score']:.2f}"
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
            cv2.rectangle(out, (x1, max(0, y1 - 25)), (x1 + max(130, len(label) * 9), y1), color, -1)
            cv2.putText(out, label, (x1 + 5, max(17, y1 - 7)), cv2.FONT_HERSHEY_SIMPLEX, .55, (5, 12, 18), 2, cv2.LINE_AA)
        return out

    def capture_angle(track_id: int, embedding: np.ndarray, thumb: str) -> None:
        """Add a genuinely new angle from a just-named live track."""
        with lock:
            capture = pending_captures.get(track_id)
            if capture is None:
                return
            now = time.time()
            if now > capture["deadline"] or len(capture["embeddings"]) >= MAX_CAPTURE_ANGLES:
                pending_captures.pop(track_id, None)
                return
            if any(cosine(embedding, old) >= DUPLICATE_CUTOFF for old in capture["embeddings"]):
                return
            index = len(capture["embeddings"]) + 1
            view = f"live-{index}"
            gallery.add(capture["name"], embedding, thumb, view)
            gallery.save(args.gallery)
            capture["embeddings"].append(np.asarray(embedding, dtype=np.float32).copy())
            capture["views"].append(view)
            if len(capture["embeddings"]) >= MAX_CAPTURE_ANGLES:
                pending_captures.pop(track_id, None)

    def process(
        image: np.ndarray,
        crowd_tiles: bool = True,
        det_size: tuple[int, int] | None = None,
        target_view: str | None = None,
    ) -> dict:
        nonlocal tracks, next_track_id
        t0 = time.perf_counter()
        wall_now = time.time()
        evidence_now = time.monotonic()
        faces = detector.detect(image, crowd_tiles=crowd_tiles, det_size=det_size)
        matches = []
        decisions: list[dict] = []
        output_faces = []
        new_tracks: dict[int, dict] = {}
        main_guidance = pose_guidance(faces[0], image, target_view) if faces else no_face_guidance()
        for face in faces[: args.max_faces]:
            box = engine.box(face)
            best_id = None
            best_iou = 0.0
            candidate = None
            for track_id, old in tracks.items():
                if wall_now - old.get("last_seen", wall_now) > TRACK_TTL:
                    continue
                iou = _iou(box, old["box"])
                if iou > best_iou:
                    best_id, best_iou, candidate = track_id, iou, old
            current_embedding = None
            if best_id is None or best_iou < 0.25:
                candidate = None
                best_id = next_track_id
                next_track_id += 1
            else:
                status = candidate.get("decision", {}).get("status")
                reid_needed = (
                    status in ("known", "uncertain")
                    or candidate.get("age", 0) >= 2
                    or best_iou < 0.85
                )
                if reid_needed:
                    current_embedding = engine.recognize(image, face)
                    if cosine(current_embedding, candidate["embedding"]) < TRACK_REID_CUTOFF:
                        candidate = None
                        best_id = next_track_id
                        next_track_id += 1

            capture = pending_captures.get(best_id)
            capturing = (
                capture is not None
                and time.time() <= capture["deadline"]
                and len(capture["embeddings"]) < MAX_CAPTURE_ANGLES
            )
            if capture is not None and not capturing:
                pending_captures.pop(best_id, None)
            old = candidate if candidate is not None and best_iou >= 0.85 else None
            stable = old is not None and old.get("age", 0) < 5 and not capturing
            if stable:
                embedding = old["embedding"]
                match = old["match"]
            else:
                embedding = current_embedding if current_embedding is not None else engine.recognize(image, face)
                match = gallery.identify(embedding, top_k=5)
            quality = face_quality(face, image)
            decision = evidence.update(best_id, match, quality["score"], now=evidence_now).as_dict()
            matches.append(match)
            decisions.append(decision)

            if decision["status"] == "known" and decision["identity"]:
                attendance.observe(
                    decision["identity"],
                    max(float(match.get("score", 0.0)), decision["confidence"]),
                    source="strong-cctv",
                )
                resolve_review(best_id, embedding)
            new_tracks[best_id] = {
                "box": box,
                "embedding": embedding,
                "identity": match.get("identity"),
                "match": match,
                "decision": decision,
                "quality": quality,
                "age": candidate.get("age", 0) + 1 if candidate is not None else 0,
                "thumb": old.get("thumb") if stable else _thumb(image, box),
                "last_seen": wall_now,
            }
            if capturing:
                capture_angle(best_id, embedding, new_tracks[best_id]["thumb"])
            if decision["status"] != "known" and best_id not in marked_tracks:
                queue_unknown(best_id, embedding, new_tracks[best_id]["thumb"], match.get("score", 0.0))
            output_faces.append({
                "track_id": best_id,
                "box": box,
                **match,
                "quality": quality,
                "decision": decision,
                "guidance": pose_guidance(face, image, target_view),
            })

        # Keep a short track memory so one missed frame does not restart evidence.
        for track_id, old in tracks.items():
            if track_id not in new_tracks and wall_now - old.get("last_seen", wall_now) <= TRACK_TTL:
                new_tracks[track_id] = old
        tracks = new_tracks
        evidence.prune(set(tracks), now=evidence_now)

        out = draw(image, faces[: args.max_faces], matches, decisions)
        ok, buf = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        if ok:
            with lock:
                frame_state["jpg"], frame_state["seq"] = buf.tobytes(), frame_state["seq"] + 1
        main_face = output_faces[0] if output_faces else {}
        main_decision = main_face.get("decision", {})
        info = {
            "status": "live" if reader is None or reader.connected else "reconnecting",
            "identity": main_decision.get("identity") if main_decision.get("status") == "known" else None,
            "known": main_decision.get("status") == "known",
            "score": main_face.get("score", 0.0),
            "decision": main_decision,
            "quality": main_face.get("quality"),
            "faces": len(faces),
            "identities": len(set(gallery.names)),
            "lag_ms": reader.age_ms() if reader else 0.0,
            "process_ms": round((time.perf_counter() - t0) * 1000, 2),
            "detector": detector.stats(),
            "unknowns": [
                {"track_id": item["track_id"], "box": item["box"], "score": item["score"]}
                for item in output_faces
                if item["decision"]["status"] != "known" and item["track_id"] not in marked_tracks
            ],
            "faces_detail": output_faces,
            "guidance": main_guidance,
            "capturing": [
                {
                    "track_id": track_id,
                    "name": capture["name"],
                    "angles": len(capture["embeddings"]),
                    "target": MAX_CAPTURE_ANGLES,
                }
                for track_id, capture in pending_captures.items()
                if time.time() <= capture["deadline"]
            ],
        }
        with lock:
            frame_state["info"] = info
        return {"faces": output_faces, "guidance": main_guidance}

    def camera_loop() -> None:
        fps = float(getattr(args, "cctv_fps", 0) or 0) or float(tune["cctv_fps"])
        while True:
            image = reader.latest() if reader else None
            if image is not None:
                process(image, crowd_tiles=use_tiles)
            time.sleep(1.0 / max(1.0, fps))

    if reader:
        threading.Thread(target=reader.run, daemon=True).start()
        threading.Thread(target=camera_loop, daemon=True).start()

    class Handler(BaseHTTPRequestHandler):
        converter_base = "http://127.0.0.1:8765"

        def send_json(self, code: int, obj: dict) -> None:
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def send_bytes(self, code: int, content_type: str, body: bytes) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def converter_json(self, endpoint: str) -> None:
            try:
                with urlopen(f"{self.converter_base}{endpoint}", timeout=5) as response:
                    data = response.read()
                self.send_bytes(200, "application/json", data)
            except Exception as exc:
                self.send_json(503, {"ok": False, "error": f"converter unavailable: {exc}"})

        def converter_mjpeg(self) -> None:
            """Relay the local converter so the FaceID page is self-contained."""
            try:
                with urlopen(f"{self.converter_base}/mjpeg", timeout=10) as upstream:
                    content_type = upstream.headers.get(
                        "Content-Type",
                        "multipart/x-mixed-replace; boundary=frame",
                    )
                    self.send_response(200)
                    self.send_header("Content-Type", content_type)
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    while True:
                        chunk = upstream.read(64 * 1024)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                # Browser navigated away from the continuous MJPEG response.
                return
            except Exception:
                # An <img> retries automatically; avoid noisy server traces.
                return

        def html(self, name: str) -> None:
            body = (web / name).read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                self.html("converter.html")
            elif path in ("/converter", "/converter.html"):
                self.html("converter.html")
            elif path == "/converter/status":
                self.converter_json("/status")
            elif path == "/converter/start":
                self.converter_json("/start")
            elif path == "/converter/stop":
                self.converter_json("/stop")
            elif path == "/converter/mjpeg":
                self.converter_mjpeg()
            elif path == "/strong":
                self.html("strong.html" if reader else "index.html")
            elif path == "/webcam":
                self.html("index.html")
            elif path in ("/registered", "/register", "/registered.html"):
                self.html("registered.html")
            elif path in ("/attendance", "/attendance.html"):
                self.html("attendance.html")
            elif path == "/health":
                with lock:
                    info = dict(frame_state["info"])
                mem = hardware.gpu_usage_mb()
                self.send_json(200, {
                    "ok": True,
                    "engine": engine.model,
                    "providers": gpu.provider_names(engine.providers),
                    "gpu": engine.provider_info,
                    "det_size": engine.det_size[0],
                    "profile": {
                        "name": tune["profile"],
                        "vram_mb": tune["vram_mb"],
                        "ram_mb": tune["ram_mb"],
                        "ram_budget_mb": tune["ram_budget_mb"],
                        "threads": tune["threads"],
                        "tiles": bool(use_tiles),
                        "guided": person_detector is not None,
                        "gpu_used_mb": (mem or {}).get("used_mb"),
                    },
                    "attendance": True,
                    **info,
                })
            elif path == "/gallery":
                self.send_json(200, gallery.summary())
            elif path == "/people":
                people = []
                for name in dict.fromkeys(gallery.names):
                    profile = gallery.profile(name)
                    pairs = [
                        (view, thumb)
                        for view, thumb in zip(profile["views"], profile["thumbs"])
                        if thumb
                    ][:6]
                    people.append({
                        "name": name,
                        "thumb": pairs[0][1] if pairs else "",
                        "thumbs": [thumb for _, thumb in pairs],
                        "views": [view for view, _ in pairs],
                        "samples": profile["samples"],
                    })
                self.send_json(200, {"people": people})
            elif path == "/unknowns":
                now = time.time()
                with lock:
                    for review_id in [
                        key for key, entry in unknown_queue.items()
                        if now - entry["last_seen"] > UNKNOWN_TTL
                    ]:
                        unknown_queue.pop(review_id, None)
                    items = [
                        {
                            "id": review_id,
                            "track_id": entry["track_id"],
                            "thumb": entry["thumb"],
                            "score": round(entry["score"], 4),
                            "first_seen": time.strftime("%H:%M:%S", time.localtime(entry["first_seen"])),
                            "last_seen": time.strftime("%H:%M:%S", time.localtime(entry["last_seen"])),
                            "age_seconds": round(now - entry["last_seen"]),
                        }
                        for review_id, entry in sorted(unknown_queue.items(), reverse=True)
                    ]
                self.send_json(200, {"unknowns": items, "ttl": UNKNOWN_TTL})
            elif path == "/strong/latest":
                with lock:
                    self.send_json(200, dict(frame_state["info"]))
            elif path == "/strong/mjpeg":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                last = -1
                try:
                    while True:
                        with lock:
                            jpg, seq = frame_state["jpg"], frame_state["seq"]
                        if jpg is not None and seq != last:
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                            last = seq
                        else:
                            time.sleep(.05)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
            elif path == "/attendance/data":
                day = (parse_qs(urlparse(self.path).query).get("date") or [None])[0]
                self.send_json(200, attendance.snapshot(day, roster=sorted(set(gallery.names))))
            elif path == "/attendance/export.csv":
                day = (parse_qs(urlparse(self.path).query).get("date") or [None])[0]
                body = attendance.export_csv(day).encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/csv")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path == "/unknowns/mark":
                try:
                    n = int(self.headers.get("Content-Length", 0))
                    payload = json.loads(self.rfile.read(n))
                    review_id = int(payload["id"])
                    name = str(payload.get("name", "")).strip()[:80]
                    if not name:
                        raise ValueError("name is required")
                    with lock:
                        entry = unknown_queue.get(review_id)
                        if entry is None:
                            raise ValueError("this review item expired; wait for it to reappear")
                        embedding = np.asarray(entry["embedding"], dtype=np.float32).copy()
                        gallery.add(name, embedding, entry.get("thumb"), "reviewed")
                        gallery.save(args.gallery)
                        attendance.mark(name)
                        track_id = entry["track_id"]
                        marked_tracks.add(track_id)
                        if tracks.get(track_id) is not None:
                            pending_captures[track_id] = {
                                "name": name,
                                "deadline": time.time() + CAPTURE_SECONDS,
                                "embeddings": [embedding],
                                "views": ["reviewed"],
                            }
                        for key, other in list(unknown_queue.items()):
                            if key == review_id or cosine(other["embedding"], embedding) >= REVIEW_DEDUPE:
                                unknown_queue.pop(key, None)
                    self.send_json(200, {
                        "ok": True,
                        "name": name,
                        "id": review_id,
                        "track_id": track_id,
                        "samples": gallery.profile(name)["samples"],
                    })
                except Exception as exc:
                    self.send_json(400, {"error": str(exc)})
                return
            if self.path == "/strong/mark-unknown":
                try:
                    n = int(self.headers.get("Content-Length", 0))
                    payload = json.loads(self.rfile.read(n))
                    name = str(payload.get("name", "")).strip()[:80]
                    track_id = int(payload["track_id"])
                    if not name:
                        raise ValueError("name is required")
                    with lock:
                        track = tracks.get(track_id)
                        if track is None:
                            raise ValueError("unknown track expired; wait for it to reappear")
                        gallery.add(name, track["embedding"], track.get("thumb"), "live-front")
                        gallery.save(args.gallery)
                        marked_tracks.add(track_id)
                        attendance.mark(name)
                        for key, entry in list(unknown_queue.items()):
                            if (entry["track_id"] == track_id
                                    or cosine(entry["embedding"], track["embedding"]) >= REVIEW_DEDUPE):
                                unknown_queue.pop(key, None)
                        pending_captures[track_id] = {
                            "name": name,
                            "deadline": time.time() + CAPTURE_SECONDS,
                            "embeddings": [np.asarray(track["embedding"], dtype=np.float32).copy()],
                            "views": ["live-front"],
                        }
                    self.send_json(200, {
                        "ok": True,
                        "name": name,
                        "track_id": track_id,
                        "angles": 1,
                        "collecting": True,
                        "capture_seconds": CAPTURE_SECONDS,
                    })
                except Exception as exc:
                    self.send_json(400, {"error": str(exc)})
                return
            if self.path == "/enroll":
                try:
                    n = int(self.headers.get("Content-Length", 0))
                    payload = json.loads(self.rfile.read(n))
                    name = str(payload.get("name", "")).strip()[:80]
                    images = payload.get("images")
                    if images is None:
                        images = [payload.get("image")]
                    if not name or not isinstance(images, list) or not images:
                        raise ValueError("name and at least one image are required")
                    images = images[:16]
                    raw_views = payload.get("views") or []
                    views = raw_views if isinstance(raw_views, list) else []
                    replace = bool(payload.get("replace", False))
                    with lock:
                        existing = gallery.profile(name)["embeddings"]

                    entries: list[dict] = []
                    accepted_here: list[np.ndarray] = []
                    rejected: list[str] = []
                    for index, item in enumerate(images):
                        image = _decode({"image": item})
                        faces = engine.detect(image, crowd_tiles=False)
                        if not faces:
                            rejected.append(f"{index + 1}: no face detected")
                            continue
                        face = max(
                            faces,
                            key=lambda f: float(f.bbox[2] - f.bbox[0]) * float(f.bbox[3] - f.bbox[1]),
                        )
                        if float(getattr(face, "det_score", 0.0)) < 0.65:
                            rejected.append(f"{index + 1}: low detection confidence")
                            continue
                        embedding = engine.recognize(image, face)
                        references = ([] if replace else existing) + accepted_here
                        if references and max(cosine(embedding, old) for old in references) >= DUPLICATE_CUTOFF:
                            rejected.append(f"{index + 1}: same angle — turn further")
                            continue
                        raw_view = str(views[index]).strip()[:32] if index < len(views) else ""
                        view = raw_view or f"angle-{index + 1}"
                        entries.append({
                            "embedding": embedding,
                            "thumb": _thumb(image, engine.box(face)),
                            "view": view,
                        })
                        accepted_here.append(embedding)

                    guided = bool(views) and replace
                    if guided and len(entries) < 3:
                        raise ValueError(
                            f"only {len(entries)} distinct angles captured; "
                            "turn your head further between prompts"
                        )
                    if not entries:
                        raise ValueError("no usable face was captured")
                    with lock:
                        samples = gallery.add_many(name, entries, replace=replace)
                        gallery.save(args.gallery)
                    self.send_json(200, {
                        "ok": True,
                        "name": name,
                        "added": len(entries),
                        "saved": len(entries),
                        "replaced": replace,
                        "samples": samples,
                        "views": [entry["view"] for entry in entries],
                        "rejected": rejected,
                        "identities": len(set(gallery.names)),
                    })
                except Exception as exc:
                    self.send_json(400, {"error": str(exc)})
                return
            if self.path != "/identify":
                self.send_json(404, {"error": "not found"})
                return
            try:
                n = int(self.headers.get("Content-Length", 0))
                payload = json.loads(self.rfile.read(n))
                fast = bool(payload.get("fast", False))
                view = payload.get("view")
                result = process(
                    _decode(payload),
                    crowd_tiles=use_tiles and not fast,
                    det_size=(tune["fast_det_size"], tune["fast_det_size"]) if fast else None,
                    target_view=str(view) if view else None,
                )
                self.send_json(200, result)
            except Exception as exc:
                self.send_json(400, {"error": str(exc)})

        def log_message(self, fmt, *args):
            return

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"strong {engine.model} server: http://{args.host}:{args.port}")
    print(
        f"gallery: {args.gallery} ({len(set(gallery.names))} identities, "
        f"model={gallery.model})"
    )
    server.serve_forever()
    return 0


def _iou(a: list[int], b: list[int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union else 0.0
