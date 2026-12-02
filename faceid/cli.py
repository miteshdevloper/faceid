"""Command line interface: enroll, identify, evaluate, demo, serve."""

from __future__ import annotations

import argparse
import base64
import json
import sys
import threading
import time
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

from . import config, models
from .attendance import AttendanceStore
from .data import (
    cap_per_identity,
    ensure_lfw,
    find_lfw_root,
    imread,
    index_folder,
    pick_identities,
)
from .detect import Face, FaceDetector
from .embed import FaceEmbedder, l2_normalize
from .evaluate import _rng_for, calibrate_threshold, run_evaluation
from .fusion import DualGallery, TemporalVoter
from .gallery import FaceGallery, Match
from .person import PersonDetector, PersonEmbedder


# --------------------------------------------------------------------- utils
def _build(args) -> tuple[FaceDetector, FaceEmbedder]:
    det_p, emb_p = models.ensure_models(quiet=True)
    return (
        FaceDetector(det_p, score_threshold=args.score_threshold, max_side=args.max_side),
        FaceEmbedder(emb_p),
    )


def _build_body(args) -> tuple[PersonDetector, PersonEmbedder]:
    det_p, reid_p = models.ensure_body_models(quiet=True)
    return (
        PersonDetector(det_p, score_threshold=getattr(args, "person_score", 0.45)),
        PersonEmbedder(reid_p),
    )


class FaceVoter:
    """Small temporal stabilizer for face-only CCTV matches."""

    def __init__(self, window: int = 8, min_votes: int = 4) -> None:
        self.window = max(2, int(window))
        self.min_votes = max(1, int(min_votes))
        self._items: list[Match] = []

    def reset(self) -> None:
        self._items.clear()

    def update(self, match: Match | None) -> Match | None:
        if match is None:
            self.reset()
            return None
        self._items.append(match)
        del self._items[:-self.window]
        accepted = [m for m in self._items if m.accepted and m.identity]
        if not accepted:
            return match
        counts: dict[str, int] = {}
        for item in accepted:
            counts[item.identity] = counts.get(item.identity, 0) + 1
        identity, votes = max(counts.items(), key=lambda item: (item[1], item[0]))
        if votes < self.min_votes:
            return Match(None, match.score, match.margin, match.ranking, False)
        chosen = max(
            (m for m in accepted if m.identity == identity),
            key=lambda item: item.score,
        )
        return chosen


def _load_dual(args) -> DualGallery:
    body_path = getattr(args, "body_gallery", None)
    if body_path and not Path(body_path).exists():
        body = FaceGallery(dim=512)
        body.threshold = float(getattr(args, "body_threshold", 0.55))
        body.margin_threshold = 0.0
        body.save(body_path)
    return DualGallery.load(
        args.gallery,
        body_path,
        face_weight=getattr(args, "face_weight", 0.65),
        body_weight=getattr(args, "body_weight", 0.35),
        margin_threshold=getattr(args, "fusion_margin", 0.02),
    )


def _resolve_data(args, need_identities: int = 100) -> dict[str, list[Path]]:
    if getattr(args, "data", None):
        return pick_identities(index_folder(args.data), args.identities, args.min_images)
    root = find_lfw_root() or ensure_lfw()
    return pick_identities(index_folder(root), args.identities, args.min_images)


def _fmt_ranking(match, k: int = 5) -> str:
    if not match.ranking:
        return "  (empty gallery)"
    out = []
    for i, (name, score) in enumerate(match.ranking[:k], 1):
        flag = " <-- match" if (i == 1 and match.accepted) else ""
        out.append(f"  {i}. {name:<28} {score:.3f}{flag}")
    return "\n".join(out)


# ------------------------------------------------------------------ commands
def cmd_models(args) -> int:
    face = models.ensure_models(force=args.force)
    body = models.ensure_body_models(force=args.force, quiet=True)
    for p in (*face, *body):
        print(f"{p.name:<48} {p.stat().st_size / 1e6:7.2f} MB")
    total = sum(p.stat().st_size for p in (*face, *body)) / 1e6
    print(f"{'total':<48} {total:7.2f} MB")
    return 0


def cmd_data(args) -> int:
    root = ensure_lfw()
    idx = index_folder(root)
    kept = pick_identities(idx, None, args.min_images)
    counts = np.array([len(v) for v in kept.values()])
    print(f"dataset root : {root}")
    print(f"identities   : {len(idx)} total, {len(kept)} with >= {args.min_images} images")
    print(f"images       : {int(counts.sum())} in those identities "
          f"(min {counts.min()}, max {counts.max()}, median {int(np.median(counts))})")
    return 0


def cmd_enroll(args) -> int:
    detector, embedder = _build(args)
    paths_by_id = _resolve_data(args)

    print(f"enrolling {len(paths_by_id)} identities ...")
    gallery = FaceGallery()
    missed = 0
    for i, (ident, paths) in enumerate(paths_by_id.items(), 1):
        use = paths if not args.per_id else paths[: args.per_id]
        n = 0
        for p in use:
            img = imread(p)
            if img is None:
                missed += 1
                continue
            faces = detector.detect(img)
            if not faces:
                missed += 1
                continue
            gallery.add(ident, embedder.embed(img, faces[0]))
            n += 1
        if args.verbose:
            print(f"  [{i:3d}/{len(paths_by_id)}] {ident:<28} {n} embeddings")
        if n == 0:
            print(f"  warning: no usable image for {ident}", file=sys.stderr)

    if len(gallery) == 0:
        print("nothing enrolled", file=sys.stderr)
        return 1

    embs_by_id: dict[str, list[np.ndarray]] = {
        ident: list(gallery.samples(ident)) for ident in gallery.identities
    }
    gallery.threshold = calibrate_threshold(embs_by_id, far=args.far)
    gallery.margin_threshold = args.margin
    gallery.agg = args.agg
    gallery.meta["source"] = str(args.data or "lfw")
    gallery.meta["missed_images"] = missed

    out = Path(args.out) if args.out else config.default_gallery_path()
    gallery.save(out)
    print(f"\nsaved gallery -> {out}")
    print(json.dumps(gallery.summary(), indent=2))
    return 0


def cmd_identify(args) -> int:
    detector, embedder = _build(args)
    gallery = FaceGallery.load(args.gallery)
    print(f"gallery: {len(gallery.identities)} identities, {len(gallery)} embeddings, "
          f"agg={gallery.agg}, threshold={gallery.threshold:.3f}\n")

    worst = 0
    for path in args.images:
        img = imread(path)
        if img is None:
            print(f"{path}: cannot read image")
            worst = 1
            continue
        faces = detector.detect(img)
        if not faces:
            print(f"{path}: no face detected")
            worst = 1
            continue
        for j, face in enumerate(faces[: args.max_faces]):
            emb = embedder.embed(img, face)
            m = gallery.identify(emb, top_k=args.top)
            label = m.identity if m.accepted else "unknown"
            print(f"{path}{'' if len(faces) == 1 else f' [face {j + 1}]'}: {label} "
                  f"(score {m.score:.3f}, margin {m.margin:.3f})")
            if args.verbose:
                print(_fmt_ranking(m, args.top))
    return worst


def cmd_evaluate(args) -> int:
    detector, embedder = _build(args)
    all_ids = _resolve_data(args, need_identities=args.identities)
    names = list(all_ids)

    n_known = args.known
    known = {k: all_ids[k] for k in names[:n_known]}
    unknown = {k: all_ids[k] for k in names[n_known:]}
    if not unknown:
        print("(no held-out identities for the open-set check; use --identities larger "
              "than --known to enable it)", file=sys.stderr)

    # bound the work: a person with 500 photos does not need all of them
    cap = args.per_id + (args.test_cap or 0)
    known = cap_per_identity(known, cap, args.seed)
    unknown = cap_per_identity(unknown, 5, args.seed)

    t0 = time.perf_counter()
    report, gallery = run_evaluation(
        known,
        unknown or None,
        detector,
        embedder,
        per_id=args.per_id,
        test_cap=args.test_cap,
        seed=args.seed,
        max_side=args.max_side,
        model_mb=models.model_size_mb(),
    )
    elapsed = time.perf_counter() - t0

    print()
    print(report.table())
    print(f"\nwall time: {elapsed:.1f} s")

    if args.save:
        gallery.meta["source"] = str(args.data or "lfw")
        gallery.save(args.save)
        print(f"saved gallery -> {args.save}")

    if args.fail_under is not None and report.best.top1_macro * 100 < args.fail_under:
        print(f"\nFAIL: top-1 {report.best.top1_macro * 100:.2f}% < {args.fail_under}%",
              file=sys.stderr)
        return 2
    return 0


def cmd_demo(args) -> int:
    args.identities = max(args.identities, args.known + 1)
    args.data = None
    args.save = args.save or str(config.GALLERY_DIR / "lfw100.npz")
    args.min_images = 10
    args.verbose = False
    rc = cmd_evaluate(args)
    if rc != 0:
        return rc

    # qualitative check: identify held-out photos that were never enrolled
    detector, embedder = _build(args)
    gallery = FaceGallery.load(args.save)
    idx = index_folder(find_lfw_root() or ensure_lfw())
    names = [n for n in gallery.identities if n in idx]

    cap = args.per_id + (args.test_cap or 0)
    capped = cap_per_identity({n: idx[n] for n in names}, cap, args.seed)

    print("\nheld-out identifications (these images were not used for enrollment):")
    rng = np.random.default_rng(7)
    shown = 0
    for name in rng.permutation(names):
        paths = capped[name]
        if len(paths) <= args.per_id:
            continue
        order = _rng_for(name, args.seed).permutation(len(paths))
        path = paths[order[args.per_id]]
        img = imread(path)
        faces = detector.detect(img)
        if not faces:
            continue
        m = gallery.identify(embedder.embed(img, faces[0]))
        ok = "OK  " if m.identity == name else "MISS"
        print(f"  [{ok}] truth={name:<26} -> {str(m.identity):<26} score={m.score:.3f}")
        shown += 1
        if shown >= 5:
            break
    print(f"\ngallery saved at {args.save}")
    print("try: python -m faceid identify <your_photo.jpg>")
    return 0


def cmd_cctv_capture(args) -> int:
    """Walk in front of the CCTV camera and collect full-body enrolment shots."""
    import cv2

    from .cctv import RTSPReader

    url = args.rtsp or config.default_rtsp_url()
    if not url:
        print("error: no RTSP URL (use --rtsp or D:\\converter\\camera_url.txt)", file=sys.stderr)
        return 2

    detector, embedder = _build(args)
    person_det, person_emb = _build_body(args)
    dual = _load_dual(args)
    reader = RTSPReader(url, fast=not args.tcp)
    reader.start()
    print(f"[cctv] capturing {args.name} from {url.split('@')[-1]}")
    print("[cctv] walk slowly, turn slightly, keep full body visible")

    captured = 0
    last = 0.0
    last_body: np.ndarray | None = None
    deadline = time.monotonic() + args.timeout
    try:
        while captured < args.shots and time.monotonic() < deadline:
            frame = reader.latest()
            if frame is None:
                time.sleep(0.05)
                continue
            if time.monotonic() - last < args.interval:
                time.sleep(0.05)
                continue

            people = person_det.detect(frame)
            if not people:
                time.sleep(0.05)
                continue
            people.sort(key=lambda p: p.area, reverse=True)
            person = people[0]

            x, y, w, h = person.bbox()
            fh, fw = frame.shape[:2]
            # Reject cut-off or tiny bodies: they teach OSNet the wrong shape.
            if (
                h < args.min_body_height
                or x < 2
                or y < 2
                or x + w > fw - 2
                or y + h > fh - 2
                or not (0.25 <= w / max(h, 1) <= 1.2)
            ):
                time.sleep(0.05)
                continue

            roi = frame[y : y + h, x : x + w]
            face = _detect_roi_face(detector, roi, None, upscale=not args.no_upscale)
            face_emb = None
            face_q = 0.0
            if face is not None:
                aligned = embedder.align(roi, face)
                face_q = _face_quality_score(face, roi, aligned)
                if face_q >= 0.25:
                    face_emb = embedder.embed_aligned(aligned)
            body_emb = person_emb.embed(frame, person)

            # A stationary person would otherwise give 20 near-identical OSNet
            # vectors; keep only genuinely new viewpoints.
            if last_body is not None and float(np.dot(body_emb, last_body)) > 0.985:
                time.sleep(0.05)
                continue

            dual.add(args.name, face_emb, body_emb)
            last_body = body_emb
            captured += 1
            last = time.monotonic()
            print(
                f"  [{captured}/{args.shots}] body={body_emb.shape[0]}D "
                f"face={'yes' if face_emb is not None else 'no'} "
                f"face_q={face_q:.2f}"
            )
            if args.show:
                view = frame.copy()
                cv2.rectangle(view, (x, y), (x + w, y + h), (80, 200, 80), 2)
                cv2.imshow("ATL KA CHASMMA capture", view)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        reader.stop()
        if args.show:
            cv2.destroyAllWindows()
        if captured:
            if dual.body is not None and len(dual.body.identities) >= 2:
                embs = {
                    ident: list(dual.body.samples(ident)) for ident in dual.body.identities
                }
                try:
                    dual.body.threshold = float(
                        max(0.35, min(0.75, calibrate_threshold(embs, far=1e-3)))
                    )
                except Exception:  # noqa: BLE001 - calibration is best-effort
                    pass
            dual.save(args.gallery, getattr(args, "body_gallery", None))

    print(f"captured {captured} samples for {args.name}")
    if dual.body is not None:
        print(f"body threshold: {dual.body.threshold:.3f}")
    if not captured:
        print("no full-body frames were captured — check camera position/lighting", file=sys.stderr)
        return 1
    return 0


def cmd_secure_assign(args) -> int:
    from .secure import load_assignments, save_assignments

    data = load_assignments(args.assignments)
    current = set(data.get("assigned", []))
    if args.remove:
        current.discard(args.name)
        action = "removed"
    else:
        current.add(args.name)
        action = "assigned"
    data["assigned"] = sorted(current)
    save_assignments(args.assignments, data)
    print(f"{action}: {args.name}")
    print(f"assigned people: {', '.join(data['assigned']) or '(none)'}")
    return 0


def cmd_secure_unlock(args) -> int:
    from .secure import SecureUnlockEngine, load_assignments, serve_secure

    if args.host not in ("127.0.0.1", "localhost", "::1"):
        print("error: secure unlock is localhost-only by design", file=sys.stderr)
        return 2
    detector, embedder = _build(args)
    person_det, person_emb = _build_body(args)
    assignments = load_assignments(args.assignments)
    dual = _load_dual(args)
    url = args.rtsp or config.default_rtsp_url()
    if not url:
        print("error: no RTSP URL (use --rtsp or D:\\converter\\camera_url.txt)", file=sys.stderr)
        return 2
    engine = SecureUnlockEngine(
        url,
        dual,
        detector,
        embedder,
        person_det,
        person_emb,
        assignments,
        evidence=args.evidence,
        unlock_seconds=args.unlock_seconds,
        tcp=args.tcp,
    )
    serve_secure(engine, args.host, args.port)
    return 0


def cmd_gallery(args) -> int:
    from .strong import StrongGallery

    path = Path(args.gallery)
    if not path.exists():
        print(f"gallery not found: {path}", file=sys.stderr)
        return 1
    gallery = StrongGallery.load(path)
    action = args.action
    names = list(args.names)

    if action == "list":
        summary = gallery.summary()
        print(f"gallery: {path}")
        print(f"identities: {summary['identities']}  samples: {summary['samples']}")
        for name in sorted(set(gallery.names)):
            profile = gallery.profile(name)
            views = ", ".join(profile["views"]) or "-"
            print(f"  {name:<24} {profile['samples']:>3} samples  [{views}]")
        return 0

    required = {"remove": 1, "rename": 2, "merge": 2}[action]
    if len(names) < required:
        print(f"{action} needs {required} name(s)", file=sys.stderr)
        return 2

    if action == "remove":
        removed = gallery.remove(names[0])
        message = f"removed {removed} sample(s) from {names[0]}"
    elif action == "rename":
        changed = gallery.rename(names[0], names[1])
        message = f"renamed {changed} sample(s): {names[0]} -> {names[1]}"
    else:
        moved = gallery.merge(names[0], names[1])
        message = f"merged {moved} sample(s): {names[0]} -> {names[1]}"

    gallery.save(path)
    print(message)
    print(f"identities: {len(set(gallery.names))}  samples: {len(gallery.names)}")
    return 0


def cmd_detbench(args) -> int:
    from .detbench import format_table, list_images, run_detbench
    from .strong import StrongFaceEngine, StrongGallery

    modes = [m.strip() for m in str(args.modes).split(",") if m.strip()]
    valid = {"full", "tiles", "guided", "guided+tiles"}
    unknown = [m for m in modes if m not in valid]
    if unknown:
        print(f"unknown modes: {', '.join(unknown)}", file=sys.stderr)
        return 2
    images = list_images(args.images, args.limit)
    if not images:
        print("no images found", file=sys.stderr)
        return 1

    engine = StrongFaceEngine(det_size=(640, 640))
    engine.warmup()
    gallery = None
    if args.gallery and Path(args.gallery).exists():
        gallery = StrongGallery.load(args.gallery)
    person = None
    if any(mode.startswith("guided") for mode in modes):
        person_path, _ = models.ensure_body_models(quiet=True)
        person = PersonDetector(person_path, score_threshold=args.person_score)

    results = run_detbench(
        engine,
        gallery,
        images,
        modes,
        person_detector=person,
        repeats=args.repeats,
    )
    print(format_table(results))
    if args.json:
        Path(args.json).write_text(
            json.dumps([item.as_dict() for item in results], indent=2),
            encoding="utf-8",
        )
        print(f"wrote {args.json}")
    return 0


def cmd_benchmark(args) -> int:
    detector, embedder = _build(args)
    paths_by_id = _resolve_data(args, need_identities=args.identities)
    flat = [p for ps in paths_by_id.values() for p in ps]
    step = max(1, len(flat) // args.images)
    sample = flat[::step][: args.images]

    from .evaluate import benchmark

    res = benchmark(detector, embedder, sample, models.model_size_mb())
    if not res:
        print("no faces found in sample", file=sys.stderr)
        return 1
    print(json.dumps({k: round(v, 3) for k, v in res.items()}, indent=2))
    return 0


def cmd_serve(args) -> int:
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    detector, embedder = _build(args)
    lock = threading.Lock()
    web_dir = Path(__file__).parent / "web"
    tracks: list[dict] = []
    frame_id = 0

    rtsp_url = getattr(args, "rtsp", None)
    reader = None
    draw_overlay = None
    frame_state: dict = {"jpg": None, "info": {"status": "connecting"}, "seq": 0}
    rtsp_track: dict = {"box": None, "embedding": None, "match": None,
                        "landmarks": None, "hits": 0, "frame": 0}
    voter: FaceVoter | None = None
    gallery = FaceGallery.load(args.gallery)

    attendance: AttendanceStore | None = None
    if not getattr(args, "no_attendance", False):
        attendance = AttendanceStore(
            getattr(args, "attendance_db", config.attendance_db_path()),
            on_time=getattr(args, "on_time", config.ATTENDANCE_ON_TIME),
        )

    if rtsp_url:
        from .cctv import RTSPReader, draw_overlay as _draw

        draw_overlay = _draw
        voter = FaceVoter(
            window=max(4, getattr(args, "evidence", 4) * 2),
            min_votes=getattr(args, "evidence", 4),
        )
        reader = RTSPReader(rtsp_url, fast=not args.tcp)
        page = web_dir / "cctv.html"
    else:
        page = web_dir / "index.html"

    print(f"serving {len(gallery.identities)} identities on http://{args.host}:{args.port}")
    print(f"open http://{args.host}:{args.port} for the {'CCTV' if rtsp_url else 'webcam'} page")
    if attendance is not None:
        print(f"attendance: {attendance.path} (on time until {attendance.on_time.strftime('%H:%M')})")

    def image_from_payload(payload: dict) -> np.ndarray:
        data = payload.get("image")
        if not isinstance(data, str) or not data:
            raise ValueError("missing 'image'")
        if data.startswith("data:"):
            data = data.split(",", 1)[-1]
        img = imread_bytes(base64.b64decode(data))
        if img is None:
            raise ValueError("cannot decode image")
        return img

    def process_rtsp(frame: np.ndarray) -> dict:
        import cv2

        nonlocal frame_id
        t0 = time.perf_counter()
        with lock:
            frame_id += 1

        faces = detector.detect(frame)
        faces.sort(key=lambda f: f.area, reverse=True)
        faces = faces[: max(1, args.max_faces)]

        raw_match = None
        if faces:
            face = faces[0]
            box = face.bbox()
            stable = (
                rtsp_track["box"] is not None
                and _box_iou(box, rtsp_track["box"]) > 0.85
                and rtsp_track["landmarks"] is not None
                and _landmark_shift(face.landmarks, rtsp_track["landmarks"]) < 4.0
                and rtsp_track["hits"] < 5
                and frame_id - rtsp_track["frame"] <= 2
            )
            if stable and rtsp_track["embedding"] is not None:
                embedding = rtsp_track["embedding"]
                raw_match = rtsp_track["match"]
            else:
                embedding = embedder.embed(frame, face)
                raw_match = gallery.identify(embedding, top_k=len(gallery.identities))
            hits = rtsp_track["hits"] + 1 if stable else 0
            rtsp_track.update(
                {
                    "box": box,
                    "embedding": embedding,
                    "match": raw_match,
                    "landmarks": face.landmarks.copy(),
                    "hits": hits,
                    "frame": frame_id,
                }
            )
        else:
            rtsp_track.update(
                {"box": None, "embedding": None, "match": None, "landmarks": None, "hits": 0}
            )
            if voter is not None:
                voter.reset()

        match = voter.update(raw_match) if voter is not None else raw_match

        marked = None
        if attendance is not None and match is not None and match.accepted and match.identity:
            record = attendance.observe(match.identity, match.score, source="cctv")
            if record.get("new"):
                marked = record

        overlay = draw_overlay(frame, faces, match)
        ok, buf = cv2.imencode(".jpg", overlay, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        if ok:
            with lock:
                frame_state["jpg"] = buf.tobytes()
                frame_state["seq"] += 1

        info = {
            "status": "live" if reader.connected else "reconnecting",
            "identity": match.identity if match is not None else None,
            "known": bool(match is not None and match.accepted),
            "score": round(match.score, 4) if match is not None else 0.0,
            "margin": round(match.margin, 4) if match is not None else 0.0,
            "threshold": round(match.threshold if match is not None else gallery.threshold, 4),
            "faces": len(faces),
            "attendance": marked,
            "lag_ms": reader.age_ms(),
            "width": frame.shape[1],
            "height": frame.shape[0],
            "process_ms": round((time.perf_counter() - t0) * 1000, 2),
        }
        with lock:
            frame_state["info"] = info
        return info

    def rtsp_loop() -> None:
        period = 1.0 / max(1.0, getattr(args, "cctv_fps", 10.0))
        next_t = time.monotonic()
        while True:
            frame = reader.latest()
            if frame is not None:
                process_rtsp(frame)
            else:
                with lock:
                    frame_state["info"]["status"] = "reconnecting"
            now = time.monotonic()
            if now < next_t:
                time.sleep(next_t - now)
            else:
                next_t = now
            next_t += period

    class Handler(BaseHTTPRequestHandler):
        server_version = "faceid/1.0"

        def _send(self, code: int, obj: dict) -> None:
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_html(self, html_path: Path) -> None:
            try:
                body = html_path.read_bytes()
            except OSError as exc:
                self._send(500, {"error": f"missing web page: {exc}"})
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_page(self) -> None:
            self._send_html(page)

        def _send_mjpeg(self) -> None:
            """Push the newest already-annotated frame, never a growing queue."""
            boundary = "frame"
            self.send_response(200)
            self.send_header("Content-Type", f"multipart/x-mixed-replace; boundary={boundary}")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            last_seq = -1
            try:
                while True:
                    with lock:
                        jpg = frame_state["jpg"]
                        seq = frame_state["seq"]
                    if jpg is not None and seq != last_seq:
                        packet = (
                            f"--{boundary}\r\n".encode()
                            + b"Content-Type: image/jpeg\r\n"
                            + f"Content-Length: {len(jpg)}\r\n\r\n".encode()
                            + jpg
                            + b"\r\n"
                        )
                        self.wfile.write(packet)
                        last_seq = seq
                    else:
                        time.sleep(0.05)
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass

        def log_message(self, fmt, *a):  # keep the console quiet
            if args.verbose:
                super().log_message(fmt, *a)

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                self._send_page()
            elif path == "/webcam" and rtsp_url:
                self._send_html(web_dir / "index.html")
            elif path == "/health":
                with lock:
                    n = len(gallery.identities)
                    info = dict(frame_state["info"])
                out = {"ok": True, "identities": n, "attendance": attendance is not None}
                if rtsp_url:
                    out.update({"mode": "cctv", "stream": info.get("status")})
                self._send(200, out)
            elif path == "/gallery":
                with lock:
                    summary = gallery.summary()
                self._send(200, summary)
            elif path in ("/attendance", "/attendance.html"):
                self._send_html(web_dir / "attendance.html")
            elif path == "/attendance/data":
                if attendance is None:
                    self._send(200, {"disabled": True})
                    return
                query = parse_qs(urlparse(self.path).query)
                day = (query.get("date") or [None])[0]
                self._send(200, attendance.snapshot(day, roster=gallery.identities))
            elif path == "/attendance/export.csv":
                if attendance is None:
                    self._send(400, {"error": "attendance is disabled"})
                    return
                query = parse_qs(urlparse(self.path).query)
                day = (query.get("date") or [None])[0]
                body = attendance.export_csv(day).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/csv; charset=utf-8")
                self.send_header(
                    "Content-Disposition",
                    f'attachment; filename="attendance-{day or "today"}.csv"',
                )
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
            elif path == "/cctv/latest" and rtsp_url:
                with lock:
                    self._send(200, dict(frame_state["info"]))
            elif path == "/cctv/mjpeg" and rtsp_url:
                self._send_mjpeg()
            elif path == "/favicon.ico":
                self.send_response(204)
                self.send_header("Content-Length", "0")
                self.end_headers()
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            nonlocal tracks, frame_id
            path = self.path.split("?", 1)[0]
            if path not in ("/identify", "/enroll", "/attendance/mark"):
                self._send(404, {"error": "not found"})
                return
            try:
                n = int(self.headers.get("Content-Length", 0))
                payload = json.loads(self.rfile.read(n) or b"{}")
            except Exception as exc:  # noqa: BLE001
                self._send(400, {"error": str(exc)})
                return

            try:
                if path == "/attendance/mark":
                    if attendance is None:
                        raise ValueError("attendance is disabled")
                    name = str(payload.get("name", "")).strip()[:80]
                    if not name:
                        raise ValueError("missing 'name'")
                    when = None
                    clock = str(payload.get("time", "")).strip()
                    if clock:
                        from datetime import datetime as _dt

                        today = _dt.now().date()
                        when = _dt.combine(today, _dt.strptime(clock, "%H:%M").time())
                    record = attendance.mark(name, when=when)
                    self._send(200, {"ok": True, "record": record})
                    return

                if path == "/identify":
                    img = image_from_payload(payload)
                    with lock:
                        frame_id += 1
                        faces = detector.detect(img)
                        results = []
                        new_tracks: list[dict] = []
                        for face in faces[: args.max_faces]:
                            box = face.bbox()
                            best: dict | None = None
                            best_rank = -1.0
                            for track in tracks:
                                overlap = _box_iou(box, track["box"])
                                shift = _landmark_shift(face.landmarks, track["landmarks"])
                                if overlap > 0.85 and shift < 4.0:
                                    rank = overlap - shift / 20.0
                                    if rank > best_rank:
                                        best, best_rank = track, rank

                            # Reuse the SFace embedding while the head is essentially
                            # stationary. Detection still runs every frame, so new
                            # faces and movement are never missed.
                            reuse = (
                                best is not None
                                and best["hits"] < 5
                                and frame_id - best["frame"] <= 2
                            )
                            if reuse:
                                emb = best["embedding"]
                                m = best["match"]
                                hits = best["hits"] + 1
                            else:
                                emb = embedder.embed(img, face)
                                m = gallery.identify(emb)
                                hits = 0
                            new_tracks.append(
                                {
                                    "box": box,
                                    "landmarks": face.landmarks.copy(),
                                    "embedding": emb,
                                    "match": m,
                                    "hits": hits,
                                    "frame": frame_id,
                                }
                            )
                            record = None
                            if attendance is not None and m.accepted and m.identity:
                                record = attendance.observe(
                                    m.identity, m.score, source="webcam"
                                )
                            results.append(
                                {
                                    "identity": m.identity,
                                    "known": m.accepted,
                                    "score": round(m.score, 4),
                                    "margin": round(m.margin, 4),
                                    "cached": reuse,
                                    "top": [
                                        {"identity": name, "score": round(score, 4)}
                                        for name, score in m.ranking[:5]
                                    ],
                                    "box": list(box),
                                    "attendance": record,
                                }
                            )
                        tracks = new_tracks
                    self._send(200, {"faces": results})
                    return

                name = str(payload.get("name", "")).strip()[:80]
                if not name:
                    raise ValueError("missing 'name'")
                sources = payload.get("images")
                if sources is None:
                    sources = [payload.get("image")]
                if not isinstance(sources, list) or not sources:
                    raise ValueError("missing 'image' or 'images'")
                sources = sources[:32]

                added = 0
                rejected: list[str] = []
                with lock:
                    for item in sources:
                        img = image_from_payload({"image": item})
                        face = detector.detect_largest(img)
                        if face is None:
                            rejected.append("no face")
                            continue
                        if face.score < 0.75:
                            rejected.append("low confidence")
                            continue
                        if face.area < 0.01 * img.shape[0] * img.shape[1]:
                            rejected.append("face too small")
                            continue
                        aligned = embedder.align(img, face)
                        ok, why = _aligned_quality(aligned)
                        if not ok:
                            rejected.append(why)
                            continue
                        gallery.add(name, embedder.embed_aligned(aligned))
                        added += 1
                    if added:
                        gallery.save(args.gallery)
                        tracks = []  # cached matches are stale after enrollment
                    identities, samples = len(gallery.identities), len(gallery)
                if not added:
                    detail = ", ".join(sorted(set(rejected))) or "no usable frames"
                    raise ValueError(f"enrollment failed: {detail}")
                self._send(
                    200,
                    {
                        "ok": True,
                        "name": name,
                        "added": added,
                        "rejected": rejected,
                        "identities": identities,
                        "samples": samples,
                    },
                )
            except Exception as exc:  # noqa: BLE001
                self._send(400, {"error": str(exc)})

    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    if reader is not None:
        reader.start()
        threading.Thread(target=rtsp_loop, name="rtsp-infer", daemon=True).start()
        print(f"[cctv] reading RTSP from {rtsp_url.split('@')[-1]} (masked)")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        if reader is not None:
            reader.stop()
            reader.join(timeout=2.0)
        httpd.server_close()
    return 0


def cmd_attendance(args) -> int:
    """Serve the attendance dashboard and JSON/CSV API without opening a camera."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    store = AttendanceStore(args.attendance_db, on_time=args.on_time)
    roster = FaceGallery.load(args.gallery).identities if Path(args.gallery).exists() else []
    page = Path(__file__).parent / "web" / "attendance.html"

    class Handler(BaseHTTPRequestHandler):
        server_version = "faceid-attendance/1.0"

        def log_message(self, fmt, *a):
            if args.verbose:
                super().log_message(fmt, *a)

        def _send(self, code: int, obj: dict) -> None:
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            query = parse_qs(parsed.query)
            if path in ("/", "/attendance", "/attendance.html", "/index.html"):
                try:
                    body = page.read_bytes()
                except OSError as exc:
                    self._send(500, {"error": f"missing web page: {exc}"})
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
            elif path == "/attendance/data":
                day = (query.get("date") or [None])[0]
                self._send(200, store.snapshot(day, roster=roster))
            elif path == "/attendance/export.csv":
                day = (query.get("date") or [None])[0]
                body = store.export_csv(day).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/csv; charset=utf-8")
                self.send_header(
                    "Content-Disposition",
                    f'attachment; filename="attendance-{day or "today"}.csv"',
                )
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path == "/health":
                self._send(200, {"ok": True, "identities": len(roster), "attendance": True})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            if self.path.split("?", 1)[0] != "/attendance/mark":
                self._send(404, {"error": "not found"})
                return
            try:
                n = int(self.headers.get("Content-Length", 0))
                payload = json.loads(self.rfile.read(n) or b"{}")
                name = str(payload.get("name", "")).strip()[:80]
                if not name:
                    raise ValueError("missing 'name'")
                when = None
                clock = str(payload.get("time", "")).strip()
                if clock:
                    from datetime import datetime as _dt

                    today = _dt.now().date()
                    when = _dt.combine(today, _dt.strptime(clock, "%H:%M").time())
                record = store.mark(name, when=when)
            except Exception as exc:  # noqa: BLE001
                self._send(400, {"error": str(exc)})
                return
            self._send(200, {"ok": True, "record": record})

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"attendance dashboard: http://{args.host}:{args.port}")
    print(f"database: {store.path} · on time until {store.on_time.strftime('%H:%M')}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        server.server_close()
        store.close()
    return 0


def imread_bytes(raw: bytes) -> np.ndarray | None:
    import cv2

    img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    return img if img is not None and img.size else None


def _aligned_quality(aligned: np.ndarray) -> tuple[bool, str]:
    """Cheap gate so bad webcam frames never pollute an identity's centroid."""
    import cv2

    gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
    mean = float(gray.mean())
    if mean < 40.0 or mean > 220.0:
        return False, "bad lighting"
    if float(cv2.Laplacian(gray, cv2.CV_64F).var()) < 25.0:
        return False, "blurry"
    return True, ""


def _box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def _landmark_shift(a: np.ndarray, b: np.ndarray) -> float:
    """Mean landmark pixel movement between two detections."""
    if a.shape != b.shape:
        return 1e6
    return float(np.mean(np.abs(a.astype(np.float32) - b.astype(np.float32))))


def _quality_score(aligned: np.ndarray) -> float:
    """Continuous 0..1 face-crop quality (lighting + sharpness)."""
    import cv2

    if aligned is None or aligned.size == 0:
        return 0.0
    gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
    mean = float(gray.mean())
    lighting = float(max(0.0, 1.0 - abs(mean - 128.0) / 150.0))
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return float(max(0.0, min(1.0, 0.45 * lighting + 0.55 * min(1.0, sharpness / 120.0))))


def _face_quality_score(face: Face, roi: np.ndarray, aligned: np.ndarray) -> float:
    q = _quality_score(aligned)
    confidence = float(max(0.0, min(1.0, face.score / 0.9)))
    size = float(max(0.0, min(1.0, face.area / 2500.0)))
    return float(max(0.0, min(1.0, 0.60 * q + 0.20 * confidence + 0.20 * size)))


def _body_quality_score(person, frame: np.ndarray) -> float:
    fh, fw = frame.shape[:2]
    x, y, w, h = person.bbox()
    inside = x >= 0 and y >= 0 and x + w <= fw and y + h <= fh
    confidence = float(max(0.0, min(1.0, person.score / 0.85)))
    size = float(max(0.0, min(1.0, h / 300.0)))
    shape = 1.0 if 0.25 <= w / max(h, 1) <= 1.2 else 0.6
    return float(
        max(0.0, min(1.0, 0.50 * confidence + 0.30 * size + 0.10 * shape + 0.10 * (1.0 if inside else 0.6)))
    )


def _ema_embedding(previous: np.ndarray | None, fresh: np.ndarray, alpha: float = 0.35) -> np.ndarray:
    """Noise-reducing running average of recent embeddings for one track."""
    if previous is None:
        return l2_normalize(fresh)
    a = float(max(0.05, min(1.0, alpha)))
    return l2_normalize((1.0 - a) * np.asarray(previous, np.float32) + a * np.asarray(fresh, np.float32))


def _scale_face(face: Face, scale: float) -> Face:
    return Face(
        x=face.x * scale,
        y=face.y * scale,
        w=face.w * scale,
        h=face.h * scale,
        landmarks=face.landmarks.astype(np.float32) * scale,
        score=face.score,
    )


def _offset_face(face: Face, dx: float, dy: float) -> Face:
    return Face(
        x=face.x + dx,
        y=face.y + dy,
        w=face.w,
        h=face.h,
        landmarks=face.landmarks.copy(),
        score=face.score,
    )


def _detect_roi_face(
    detector: FaceDetector,
    roi: np.ndarray,
    previous_box: tuple[int, int, int, int] | None,
    upscale: bool = True,
    min_area: float = 2500.0,
) -> Face | None:
    """Find the tracked face in a person crop, with 2x rescue for tiny faces."""
    import cv2

    faces = detector.detect(roi)
    if faces:
        chosen = (
            max(faces, key=lambda f: _box_iou(f.bbox(), previous_box))
            if previous_box is not None
            else max(faces, key=lambda f: f.area)
        )
        if not upscale or chosen.area >= min_area:
            return chosen

    if not upscale or roi.size == 0:
        return None
    big = cv2.resize(roi, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    up_faces = [_scale_face(f, 0.5) for f in detector.detect(big)]
    if not up_faces:
        return chosen if faces else None
    if previous_box is not None:
        return max(up_faces, key=lambda f: _box_iou(f.bbox(), previous_box))
    return max(up_faces, key=lambda f: f.area)


# -------------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="faceid",
        description="Ultra-light local face recognition (YuNet + SFace).",
    )
    p.add_argument("--score-threshold", type=float, default=0.7, help="detector confidence")
    p.add_argument("--max-side", type=int, default=1024, help="downscale long side before detection")
    sub = p.add_subparsers(dest="cmd", required=True)

    m = sub.add_parser("models", help="download/verify ONNX weights")
    m.add_argument("--force", action="store_true")
    m.set_defaults(func=cmd_models)

    d = sub.add_parser("data", help="fetch and describe the LFW sample dataset")
    d.add_argument("--min-images", type=int, default=10)
    d.set_defaults(func=cmd_data)

    def data_args(sp, default_ids=100):
        sp.add_argument("--data", type=str, default=None, help="folder of <identity>/*.jpg")
        sp.add_argument("--identities", type=int, default=default_ids)
        sp.add_argument("--min-images", type=int, default=2)

    e = sub.add_parser("enroll", help="build a gallery from a folder dataset")
    data_args(e)
    e.add_argument("--out", type=str, default=None)
    e.add_argument("--per-id", type=int, default=3, help="images per identity (0 = all)")
    e.add_argument("--agg", choices=["max", "centroid", "mean"], default="max")
    e.add_argument("--far", type=float, default=1e-3, help="target false-accept rate for threshold")
    e.add_argument("--margin", type=float, default=0.0)
    e.add_argument("--verbose", action="store_true")
    e.set_defaults(func=cmd_enroll)

    i = sub.add_parser("identify", help="identify faces in one or more images")
    i.add_argument("images", nargs="+")
    i.add_argument("--gallery", type=str, default=str(config.default_gallery_path()))
    i.add_argument("--top", type=int, default=5)
    i.add_argument("--max-faces", type=int, default=5)
    i.add_argument("--verbose", action="store_true")
    i.set_defaults(func=cmd_identify)

    v = sub.add_parser("evaluate", help="measure accuracy on 100 identities")
    data_args(v)
    v.add_argument("--known", type=int, default=100, help="identities to enroll")
    v.add_argument("--per-id", type=int, default=3, help="enrollment images per identity")
    v.add_argument("--test-cap", type=int, default=20, help="max test images per identity")
    v.add_argument("--seed", type=int, default=0)
    v.add_argument("--save", type=str, default=None)
    v.add_argument("--fail-under", type=float, default=None, help="exit 2 below this top-1 %%")
    v.set_defaults(func=cmd_evaluate)

    dm = sub.add_parser("demo", help="download data, evaluate 100 identities, save gallery")
    dm.add_argument("--identities", type=int, default=120)
    dm.add_argument("--known", type=int, default=100)
    dm.add_argument("--per-id", type=int, default=3)
    dm.add_argument("--test-cap", type=int, default=20)
    dm.add_argument("--seed", type=int, default=0)
    dm.add_argument("--save", type=str, default=None)
    dm.add_argument("--fail-under", type=float, default=None)
    dm.set_defaults(func=cmd_demo)

    b = sub.add_parser("benchmark", help="latency and throughput")
    data_args(b, default_ids=50)
    b.add_argument("--images", type=int, default=100)
    b.set_defaults(func=cmd_benchmark)

    db = sub.add_parser(
        "detbench",
        help="compare full-frame, tiled, and person-guided detection",
    )
    db.add_argument("images", help="image folder, optionally root/<identity>/*.jpg")
    db.add_argument("--gallery", type=str, default=str(config.live_gallery_path()))
    db.add_argument("--modes", type=str, default="full,tiles,guided,guided+tiles")
    db.add_argument("--limit", type=int, default=30)
    db.add_argument("--repeats", type=int, default=3)
    db.add_argument("--person-score", type=float, default=0.45)
    db.add_argument("--json", type=str, default=None)
    db.set_defaults(func=cmd_detbench)

    gl = sub.add_parser("gallery", help="list, rename, merge, or remove strong identities")
    gl.add_argument("action", choices=["list", "remove", "rename", "merge"])
    gl.add_argument("names", nargs="*")
    gl.add_argument(
        "--gallery",
        type=str,
        default=str(config.PROJECT_ROOT / "galleries" / "buffalo_l_active.npz"),
    )
    gl.set_defaults(func=cmd_gallery)

    def face_args(sp, rtsp_default=None):
        sp.add_argument("--gallery", type=str, default=str(config.live_gallery_path()))
        sp.add_argument("--host", type=str, default="127.0.0.1")
        sp.add_argument("--port", type=int, default=8000)
        sp.add_argument("--rtsp", type=str, default=rtsp_default)
        sp.add_argument("--tcp", action="store_true")
        sp.add_argument("--max-faces", type=int, default=5)
        sp.add_argument("--cctv-fps", type=float, default=10.0)
        sp.add_argument("--evidence", type=int, default=4,
                        help="recent agreeing frames required before showing a name")
        sp.add_argument("--attendance-db", type=str, default=str(config.attendance_db_path()))
        sp.add_argument("--on-time", type=str, default=config.ATTENDANCE_ON_TIME,
                        help="HH:MM cutoff; a first check-in after this is marked Late")
        sp.add_argument("--no-attendance", action="store_true",
                        help="recognise faces without writing attendance records")
        sp.add_argument("--verbose", action="store_true")

    cap = sub.add_parser("cctv-capture", help="enrol faces from a CCTV RTSP stream")
    cap.add_argument("--name", required=True)
    cap.add_argument("--gallery", type=str, default=str(config.live_gallery_path()))
    cap.add_argument("--rtsp", type=str, default=None)
    cap.add_argument("--shots", type=int, default=20)
    cap.add_argument("--interval", type=float, default=1.0)
    cap.add_argument("--timeout", type=float, default=120.0)
    cap.add_argument("--tcp", action="store_true", help="force TCP instead of low-latency UDP")
    cap.add_argument("--show", action="store_true")
    cap.set_defaults(func=cmd_cctv_capture)

    a = sub.add_parser("secure-assign", help="assign/remove a gallery identity for device unlock")
    a.add_argument("name")
    a.add_argument("--remove", action="store_true")
    a.add_argument(
        "--assignments",
        type=str,
        default=str(config.PROJECT_ROOT / "assigned_people.json"),
    )
    a.set_defaults(func=cmd_secure_assign)

    u = sub.add_parser(
        "secure-unlock",
        help="localhost-only deny-by-default secure device authorization page",
    )
    u.add_argument("--gallery", type=str, default=str(config.live_gallery_path()))
    u.add_argument(
        "--assignments",
        type=str,
        default=str(config.PROJECT_ROOT / "assigned_people.json"),
    )
    u.add_argument("--rtsp", type=str, default=None)
    u.add_argument("--host", type=str, default="127.0.0.1")
    u.add_argument("--port", type=int, default=8010)
    u.add_argument("--tcp", action="store_true")
    u.add_argument("--unlock-seconds", type=float, default=5.0)
    u.add_argument("--evidence", type=int, default=4,
                   help="recent agreeing frames required before authorizing")
    u.set_defaults(func=cmd_secure_unlock)

    s = sub.add_parser("serve", help="face recognition page + attendance API")
    face_args(s)
    s.set_defaults(func=cmd_serve)

    c = sub.add_parser("cctv", help="live CCTV face recognition page")
    face_args(c, rtsp_default=config.default_rtsp_url())
    c.set_defaults(func=cmd_serve)

    at = sub.add_parser("attendance", help="attendance dashboard + records (no camera)")
    at.add_argument("--gallery", type=str, default=str(config.live_gallery_path()))
    at.add_argument("--attendance-db", type=str, default=str(config.attendance_db_path()))
    at.add_argument("--on-time", type=str, default=config.ATTENDANCE_ON_TIME)
    at.add_argument("--host", type=str, default="127.0.0.1")
    at.add_argument("--port", type=int, default=8020)
    at.add_argument("--verbose", action="store_true")
    at.set_defaults(func=cmd_attendance)

    st = sub.add_parser(
        "strong",
        help="high-accuracy buffalo_l/SCRFD-10G/ArcFace crowd recognition",
    )
    st.add_argument(
        "--gallery",
        type=str,
        default=str(config.PROJECT_ROOT / "galleries" / "buffalo_l_lfw1000.npz"),
    )
    st.add_argument("--host", type=str, default="127.0.0.1")
    st.add_argument("--port", type=int, default=8002)
    st.add_argument("--rtsp", type=str, default=config.default_rtsp_url())
    st.add_argument("--no-rtsp", action="store_true", help="serve only the local webcam; disable RTSP")
    st.add_argument("--tcp", action="store_true")
    st.add_argument("--max-faces", type=int, default=1000)
    st.add_argument("--no-person-guided", action="store_true",
                    help="disable YOLO person-guided head crops for small faces")
    st.add_argument("--person-score", type=float, default=0.45,
                    help="YOLOv5n person confidence for guided detection")
    st.add_argument("--person-interval", type=float, default=0.75,
                    help="seconds between person-detector refreshes")
    st.add_argument("--crowd-tiles", choices=["auto", "on", "off"], default="auto",
                    help="tiled full-frame pass: auto disables tiles when person guidance is active")
    st.add_argument("--cctv-fps", type=float, default=0,
                    help="processing rate; 0 auto-tunes from the hardware profile")
    st.add_argument("--profile", choices=["auto", "edge", "balanced", "quality", "max", "cpu"],
                    default="auto",
                    help="hardware budget preset; auto detects VRAM/RAM (edge = 4 GB VRAM)")
    st.add_argument("--model", type=str, default="auto",
                    help="auto follows the gallery, or force buffalo_l / antelopev2 (R100)")
    st.add_argument("--gpu", choices=["auto", "tensorrt", "cuda", "cpu"], default="auto",
                    help="auto = TensorRT FP16 when available, else tuned CUDA, else CPU")
    st.add_argument("--det-size", type=int, default=0,
                    help="SCRFD canvas override; 0 uses the profile (640 on 4 GB)")
    st.add_argument("--no-fp16", action="store_true",
                    help="disable FP16 TensorRT engines (slightly slower, higher precision)")
    st.add_argument("--attendance-db", type=str, default=str(config.attendance_db_path()))
    st.add_argument("--on-time", type=str, default=config.ATTENDANCE_ON_TIME)
    st.set_defaults(func=lambda args: __import__(
        "faceid.strong_server", fromlist=["run"]
    ).run(args))

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args) or 0)
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
