"""Headless verification suite: models, crow video matte, segmentation, seal
geometry, renderer, 4-stage transition timeline, debug overlay, virtual camera.

Run:  uv run main.py --selftest
Writes outputs/selftest_report.json + outputs/selftest_*.png
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np

from .audio import SfxPlayer
from .camera_out import VirtualCamera, list_virtual_cameras
from .compositor import (
    apply_camera_shake,
    compose,
    red_flash_overlay,
    solid_silhouette,
)
from .config import Config
from .crow_mesh import load_crow_obj
from .crow_video import load_crow_burst
from .demo import DemoScene
from .eyes import draw_eye_glow
from .renderer import CROW_WING_ANGLES, KIND_CROW, create_renderer, make_crow_atlas
from .tracker import SealDetector, Tracker


def _fake_hand(cx: float, cy: float, span: float, width: int, height: int, fingers_down: bool = False) -> list[Any]:
    """Build 21 synthetic landmarks for a hand pointing up (or down)."""
    pts = np.zeros((21, 2), np.float32)
    pts[0] = (cx, cy + 0.55 * span)            # wrist
    pts[9] = (cx, cy - 0.30 * span)            # middle MCP
    pts[5] = (cx - 0.25 * span, cy - 0.15 * span)
    pts[13] = (cx + 0.30 * span, cy - 0.15 * span)
    pts[17] = (cx + 0.55 * span, cy - 0.10 * span)
    finger_defs = [
        (5, 6, 8, -0.30, 0.95), (9, 10, 12, -0.02, 1.05), (13, 14, 16, 0.26, 0.95), (17, 18, 20, 0.50, 0.80),
    ]
    for mcp, pip, tip, off, length in finger_defs:
        bx, by = pts[mcp]
        pts[pip] = (bx + off * 0.15 * span, by - 0.45 * length * span)
        pts[tip] = (bx + off * 0.22 * span, by - 0.92 * length * span)
    # thumb
    pts[1] = (cx - 0.35 * span, cy + 0.20 * span)
    pts[2] = (cx - 0.55 * span, cy - 0.02 * span)
    pts[3] = (cx - 0.58 * span, cy - 0.22 * span)
    pts[4] = (cx - 0.52 * span, cy - 0.40 * span)
    if fingers_down:
        pts[:, 1] = 2 * cy - pts[:, 1]
    pts = np.clip(pts, 0, [width - 1, height - 1])
    return [SimpleNamespace(x=float(x) / width, y=float(y) / height) for x, y in pts]


def _mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    ab = (a > 0.5) & (b > 0.5)
    au = (a > 0.5) | (b > 0.5)
    denom = float(au.sum())
    return float(ab.sum() / denom) if denom > 0 else 0.0


def _rotated_hand(hand: list[Any], deg: float, width: int, height: int) -> list[Any]:
    """Rotate a synthetic 21-landmark hand around its centroid (screen space)."""
    pts = np.array([[lm.x, lm.y] for lm in hand], np.float64)
    c = pts.mean(axis=0)
    px = (pts - c) * np.array([width, height], np.float64)
    th = math.radians(deg)
    rot = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    out = (px @ rot.T) / np.array([width, height], np.float64) + c
    return [SimpleNamespace(x=float(x), y=float(y)) for x, y in out]


def run_selftest(cfg: Config, args: Any = None) -> int:
    W = int(cfg.get("camera.width", 1280))
    H = int(cfg.get("camera.height", 720))
    FPS = int(cfg.get("camera.fps", 30))
    out_dir = cfg.path("paths.output_dir", "outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    checks: list[dict[str, Any]] = []

    def record(name: str, ok: bool, detail: str = "", hard: bool = True) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail, "hard": hard})
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")

    # 1 — config sanity
    record("config", W > 0 and H > 0 and FPS > 0,
           f"{W}x{H}@{FPS} flash={cfg.get('transition.flash_seconds')}s "
           f"black={cfg.get('transition.black_seconds')}s crow={cfg.get('transition.crow_seconds')}s")

    # 2 — models on disk
    models_dir = cfg.path("paths.models_dir", "assets/models")
    seg_path = models_dir / str(cfg.get("paths.segment_model", "selfie_segmenter.tflite"))
    hand_path = models_dir / str(cfg.get("paths.hand_model", "hand_landmarker.task"))
    face_path = models_dir / str(cfg.get("paths.face_model", "face_landmarker.task"))
    record("models_present",
           seg_path.exists() and hand_path.exists() and face_path.exists(),
           f"{seg_path.name}={seg_path.stat().st_size if seg_path.exists() else 0}B, "
           f"{hand_path.name}={hand_path.stat().st_size if hand_path.exists() else 0}B, "
           f"{face_path.name}={face_path.stat().st_size if face_path.exists() else 0}B")
    crow_path = models_dir / str(cfg.get("paths.crow_model", "crow.obj"))
    crow_mesh = load_crow_obj(crow_path) if crow_path.exists() else None
    record("crow_model_present",
           crow_mesh is not None and crow_mesh.n_verts > 200 and crow_mesh.n_faces > 200,
           f"{crow_path.name}={crow_path.stat().st_size if crow_path.exists() else 0}B "
           f"verts={crow_mesh.n_verts if crow_mesh else 0} faces={crow_mesh.n_faces if crow_mesh else 0}")

    # 2b — crow dispersion video: decodes, active segment located, chroma matte is clean
    video_path = cfg.path("paths.crow_video", "assets/crow_dispersion_clean.mp4")
    seq = load_crow_burst(
        video_path,
        key_lo=float(cfg.get("transition.crow_key_lo", 34.0)),
        key_hi=float(cfg.get("transition.crow_key_hi", 106.0)),
    )
    record("crow_video_asset",
           seq is not None and seq.n_frames >= 20 and video_path.exists(),
           f"{video_path.name}={video_path.stat().st_size if video_path.exists() else 0}B "
           f"frames={seq.n_frames if seq else 0} crop={seq.width if seq else 0}x{seq.height if seq else 0} "
           f"seg={seq.segment if seq else None} fps={seq.source_fps if seq else 0:.0f}")

    if seq is not None:
        from .crow_video import chroma_key

        spr, spr_a = seq.sample(0.55)
        opaque = spr_a > 200
        # chroma quality: nothing left green-dominant among keyed pixels
        ex = spr[..., 1].astype(np.int16) - np.maximum(spr[..., 0], spr[..., 2]).astype(np.int16)
        spill = int(ex[opaque].max()) if bool(opaque.any()) else 0
        # a pure sample of the clip's green plate must key out to zero alpha
        plate_probe = np.full((32, 32, 3), (64, 204, 66), np.uint8)
        _, plate_alpha = chroma_key(plate_probe)
        plate_alpha_max = int(plate_alpha.max())
        first_clear = int(seq.sample(0.0)[1].max())
        record("crow_video_key",
               float(opaque.mean()) > 0.20 and spill < 24 and plate_alpha_max == 0 and first_clear < 24,
               f"opaque={float(opaque.mean()) * 100:.1f}% peak_excess_green={spill} "
               f"plate_probe_alpha_max={plate_alpha_max} frame0_alpha_max={first_clear}")
    else:
        record("crow_video_key", False, "video not loaded")

    # 3 — demo scene + tracker segmentation
    scene = DemoScene(W, H, FPS)
    tracker = Tracker(cfg, W, H)
    tracker.start()
    try:
        raw = scene.frame(3.0)
        snap = tracker.process_sync(raw, now=100.0)
        # Ground-truth mask from the scene draw routine
        gt = scene._draw_person(scene.plate(), 3.0)
        iou = _mask_iou(snap.mask, gt)
        coverage = float(np.mean(snap.mask > 0.5))
        person_pixels = int(np.sum(snap.mask > 0.5))
        record("segmentation", snap.mask.shape == (H, W) and iou > 0.75 and coverage > 0.05,
               f"backend={snap.backend} iou={iou:.3f} coverage={coverage:.3f}")
        # background corner must stay empty
        corner = float(np.mean(snap.mask[: int(H * 0.2), : int(W * 0.2)]))
        record("segmentation_clean_bg", corner < 0.01, f"top-left bg mask mean={corner:.4f}")

        # temporal smoothing: one frame later mask stays stable
        snap2 = tracker.process_sync(scene.frame(3.03), now=100.04)
        drift = float(np.mean(np.abs(snap2.mask - snap.mask)))
        record("temporal_smoothing", drift < 0.05, f"mean |mask delta| over 33ms = {drift:.4f}")

        # seal geometry (synthetic landmarks)
        det = SealDetector(cfg.get("hand_seal", {}))
        span = 0.048 * W  # ~61 px at 1280
        pos = [_fake_hand(W * 0.47, H * 0.53, span, W, H), _fake_hand(W * 0.53, H * 0.53, span, W, H)]
        neg_far = [_fake_hand(W * 0.28, H * 0.53, span, W, H), _fake_hand(W * 0.72, H * 0.53, span, W, H)]
        neg_down = [_fake_hand(W * 0.47, H * 0.53, span, W, H, fingers_down=True),
                    _fake_hand(W * 0.53, H * 0.53, span, W, H, fingers_down=True)]
        neg_low = [_fake_hand(W * 0.47, H * 0.97, span, W, H), _fake_hand(W * 0.53, H * 0.97, span, W, H)]
        ok_pos, score_pos, _ = det.evaluate(pos, W, H)
        ok_far, score_far, _ = det.evaluate(neg_far, W, H)
        ok_down, _, _ = det.evaluate(neg_down, W, H)
        ok_low, _, _ = det.evaluate(neg_low, W, H)
        record("seal_geometry", ok_pos and not ok_far and not ok_down and not ok_low,
               f"prayer={ok_pos} (score={score_pos:.2f}) far={ok_far} fingers_down={ok_down} out_of_chest={ok_low}")
        record("seal_single_hand", det.evaluate(pos[:1], W, H)[0] is False, "one hand must not trigger")
        # Tilt tolerance: hands rotated ~40 deg about their centroids still seal.
        tilted = [_rotated_hand(pos[0], 40.0, W, H), _rotated_hand(pos[1], 40.0, W, H)]
        ok_tilt, score_tilt, _ = det.evaluate(tilted, W, H)
        tilted_neg = [_rotated_hand(pos[0], 110.0, W, H), _rotated_hand(pos[1], 110.0, W, H)]
        ok_tilt_neg = det.evaluate(tilted_neg, W, H)[0]
        record("seal_tilt_tolerance", ok_tilt and not ok_tilt_neg,
               f"tilt40={ok_tilt} (score={score_tilt:.2f}) tilt110={ok_tilt_neg}")
        # FaceLandmarker VIDEO mode needs a short continuous stream to lock onto
        # the synthetic face; feed ~14 frames before asserting eye contours.
        for k in range(14):
            snap = tracker.process_sync(scene.frame(2.0 + k * 0.033), now=100.1 + k * 0.033)
        eye_shape_ok = (
            len(snap.eyes) == 2
            and all(isinstance(e, dict) and np.asarray(e["polygon"]).shape == (16, 2)
                    and "center" in e and "radius" in e for e in snap.eyes)
        )
        if eye_shape_ok:
            px_min = min(float(np.asarray(e["polygon"])[:, 0].min()) for e in snap.eyes)
            px_max = max(float(np.asarray(e["polygon"])[:, 0].max()) for e in snap.eyes)
            py_min = min(float(np.asarray(e["polygon"])[:, 1].min()) for e in snap.eyes)
            py_max = max(float(np.asarray(e["polygon"])[:, 1].max()) for e in snap.eyes)
            eye_detail = (f"eyes=2 contours=16pt full-res bbox x[{px_min:.0f},{px_max:.0f}] "
                          f"y[{py_min:.0f},{py_max:.0f}] r={snap.eyes[0]['radius']:.1f}px")
        else:
            eye_detail = f"eyes={len(snap.eyes)}"
        record("eye_contour_detect", eye_shape_ok, eye_detail)
    finally:
        tracker.close()

    # 4 — renderer: burst + converge render non-empty alpha at the right places
    renderer = create_renderer(cfg, W, H)
    test_counts = {"smoke": 90, "ink": 150, "feathers": 240, "crows": 20}
    try:
        renderer.particles.burst(snap.mask, test_counts)
        n_burst = int(np.sum(renderer.particles.age < renderer.particles.life))
        peak_alpha = 0.0
        peak_frames = 0
        for _ in range(20):
            renderer.update(1 / FPS)
            rgb, a = renderer.render()
            peak_alpha = max(peak_alpha, float(a.max()) / 255.0)
            if float(a.max()) / 255.0 > 0.05:
                peak_frames += 1
        record("renderer_burst", n_burst > 100 and peak_alpha > 0.3 and peak_frames >= 15,
               f"backend={renderer.backend} spawned={n_burst} peak_alpha={peak_alpha:.2f} active_frames={peak_frames}/20")

        renderer.particles.clear()
        renderer.particles.converge(snap.mask, test_counts)
        n_conv = int(np.sum(renderer.particles.age < renderer.particles.life))
        conv_alpha = 0.0
        for _ in range(15):
            renderer.update(1 / FPS)
            _rgb, a = renderer.render()
            conv_alpha = max(conv_alpha, float(a.max()) / 255.0)
        record("renderer_converge", n_conv > 100 and conv_alpha > 0.2,
               f"spawned={n_conv} peak_alpha={conv_alpha:.2f}")
        renderer.particles.clear()
        _rgb, a = renderer.render()
        record("renderer_clear", int(a.max()) == 0, f"max alpha after clear = {int(a.max())}/255")

        # 3D crow path: crow_instances emits 10-col 3D transforms with flap + depth
        renderer.particles.clear()
        renderer.particles.burst(snap.mask, test_counts)
        for _ in range(6):
            renderer.update(1 / FPS)
        crows3d = renderer.particles.crow_instances(float(H * 1.35), 3)
        nc3 = int(np.sum((renderer.particles.age < renderer.particles.life) &
                         (renderer.particles.kind == KIND_CROW)))
        z_span = float(crows3d[:, 2].max() - crows3d[:, 2].min()) if len(crows3d) else 0.0
        flap_span = float(crows3d[:, 7].max() - crows3d[:, 7].min()) if len(crows3d) else 0.0
        record("crow_3d_instances",
               len(crows3d) >= nc3 * 2 and crows3d.shape[1] == 10 and z_span > 1.0 and flap_span > 0.05,
               f"active_crows={nc3} samples={len(crows3d)} cols={crows3d.shape[1] if len(crows3d) else 0} "
               f"z_span={z_span:.0f}px flap_span={flap_span:.2f}")
        renderer.particles.clear()
    finally:
        renderer.close()

    # 4b — crow atlas has six distinct wing-beat frames
    atlas = make_crow_atlas(256)
    n_frames = len(CROW_WING_ANGLES)
    atlas_arr = np.asarray(atlas)
    frame_sums = {int(atlas_arr[:, i * 256:(i + 1) * 256, 3].sum()) for i in range(n_frames)}
    record("crow_atlas",
           n_frames == 6 and atlas.size == (256 * n_frames, 256) and len(frame_sums) >= 4,
           f"frames={n_frames} atlas={atlas.size} distinct_alpha_sums={len(frame_sums)}")

    # 5 — composite invariants
    plate = scene.plate()
    live = scene.frame(3.0)
    zeros = np.zeros((H, W), np.float32)
    gone = compose(live, plate, zeros)
    record("composite_invisible_is_clean_plate", float(np.max(np.abs(gone.astype(np.int16) - plate.astype(np.int16)))) == 0,
           "alpha=0 frame equals the clean background plate byte-for-byte")
    vis_frame = compose(live, plate, snap.mask)
    record("composite_visible_uses_live", vis_frame.shape == (H, W, 3) and float(vis_frame.mean()) > 0,
           f"mean={float(vis_frame.mean()):.1f}")
    solid_frame = compose(live, plate, snap.mask, solid=True)
    record("composite_visible_exact_live", np.array_equal(solid_frame, live),
           "VISIBLE fast path returns the raw live frame byte-for-byte (zero plate bleed)")

    # 5b — Stage B: silhouette is 100% pure black (0,0,0) on the clean plate
    black_frame = solid_silhouette(plate, snap.mask)
    core = cv2.erode((snap.mask > 0.9).astype(np.uint8), np.ones((13, 13), np.uint8)) > 0
    outside = cv2.erode((snap.mask < 0.02).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    core_max = int(black_frame[core].max()) if bool(core.any()) else 255
    outside_eq = np.array_equal(black_frame[outside], plate[outside]) if bool(outside.any()) else False
    record("silhouette_solid_black",
           bool(core.any()) and core_max == 0 and outside_eq,
           f"interior pixels={int(core.sum())} max BGR={core_max} (pure black) outside==plate={outside_eq}")

    # 5b2 — Stage A/D: crimson (255,0,0) / pure-black duotone flash
    probe = np.zeros((64, 64, 3), np.uint8)
    probe[:, :32] = (240, 240, 240)   # bright -> red
    probe[:, 32:] = (12, 12, 12)      # dark -> black
    fl1 = red_flash_overlay(probe, 1.0)
    fl0 = red_flash_overlay(probe, 0.0)
    bright = fl1[32, 8].astype(np.float32)
    dark = fl1[32, 56].astype(np.float32)
    pure_duotone = int(fl1[..., 0].max()) == 0 and int(fl1[..., 1].max()) == 0
    bright_red = float(bright[2]) == 255.0
    dark_black = float(dark.max()) == 0.0
    record("flash_crimson_black",
           pure_duotone and bright_red and dark_black and np.array_equal(fl0, probe),
           f"bright->BGR={bright.astype(int).tolist()} dark->BGR={dark.astype(int).tolist()} "
           f"B/G channels zero everywhere={pure_duotone} s=0 unchanged={np.array_equal(fl0, probe)}")

    # 5c — eyelid-clipped Sharingan eye glow overlay
    eye_base = live.copy()
    ang = np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False)
    eyes = []
    for cx, cy, rx, ry in ((W * 0.42, H * 0.43, W * 0.028, H * 0.014),
                           (W * 0.58, H * 0.43, W * 0.028, H * 0.014)):
        poly = np.stack([cx + np.cos(ang) * rx, cy + np.sin(ang) * ry], axis=1).astype(np.float32)
        eyes.append({"polygon": poly, "center": (cx, cy), "radius": rx * 0.38})
    eye_glow = draw_eye_glow(eye_base.copy(), eyes, 1.0, 0.4)
    eye_zero = draw_eye_glow(eye_base.copy(), eyes, 0.0, 0.4)
    inside_ok = True
    outside_ok = True
    red_delta = 0.0
    for e in eyes:
        poly = np.asarray(e["polygon"], np.float32)
        cx, cy = e["center"]
        r = float(e["radius"])
        mask_i = np.zeros((H, W), np.uint8)
        cv2.fillPoly(mask_i, [np.round(poly * 16).astype(np.int32).reshape(-1, 1, 2)], 255, shift=4)
        test_mask = np.zeros((H, W), np.uint8)
        cv2.ellipse(test_mask, (int(cx), int(cy)), (max(1, int(r * 0.5)), max(1, int(r * 0.4))), 0, 0, 360, 255, -1)
        if mask_i.sum() == 0:
            inside_ok = False
        ring = cv2.dilate(mask_i, np.ones((9, 9), np.uint8)) - mask_i
        if float(np.abs(eye_glow.astype(np.int16) - eye_base.astype(np.int16))[ring > 0].max()) != 0:
            outside_ok = False
        sel = (mask_i > 0) & (test_mask > 0)
        if np.any(sel):
            red_delta = max(red_delta, float(eye_glow[..., 2][sel].mean() - eye_base[..., 2][sel].mean()))
        else:
            inside_ok = False
    cv2.imwrite(str(out_dir / "selftest_eyes.png"), eye_glow)
    record("eye_glow_render", inside_ok and outside_ok and red_delta > 20.0 and np.array_equal(eye_zero, eye_base),
           f"red delta inside lid={red_delta:.1f}, outside-contour untouched={outside_ok}, "
           f"zero-intensity unchanged={np.array_equal(eye_zero, eye_base)}")

    # 5d — trauma camera shake
    shake_base = scene.frame(3.0)
    shake_zero = apply_camera_shake(shake_base, 1.234, 0.0, 9.0, 0.35)
    shake_on = apply_camera_shake(shake_base, 1.234, 1.0, 9.0, 0.35)
    diff_mean = float(np.mean(np.abs(shake_on.astype(np.float32) - shake_base.astype(np.float32))))
    record("camera_shake",
           np.array_equal(shake_zero, shake_base) and diff_mean > 1.0 and shake_on.shape == shake_base.shape,
           f"trauma=0 identical, trauma=1 mean|delta|={diff_mean:.2f}px")

    # 5e — crow SFX assets (extracted from the dispersion clip) + mapping
    try:
        sfx_helper = object.__new__(SfxPlayer)
        mapping = sfx_helper._candidate_files(cfg)
        dis = mapping.get("disappear")
        app_snd = mapping.get("appear")
        sfx_ok = (dis is not None and app_snd is not None
                  and dis.stem.lower() == "crow_out" and app_snd.stem.lower() == "crow_in"
                  and dis.stat().st_size > 10000 and app_snd.stat().st_size > 10000)
        record("sfx_assets", sfx_ok,
               f"disappear={dis.name if dis else None} ({dis.stat().st_size if dis else 0}B), "
               f"appear={app_snd.name if app_snd else None} ({app_snd.stat().st_size if app_snd else 0}B)")
    except Exception as exc:  # noqa: BLE001
        record("sfx_assets", False, repr(exc))

    # 6 — virtual camera probe (graceful fallback is a pass)
    devices = list_virtual_cameras()
    vcam = VirtualCamera(cfg, W, H, FPS, enabled=True)
    vcam_info = {"active": vcam.active, "status": vcam.status, "error": vcam.error, "devices": devices}
    vcam.close()
    record("virtual_camera_probe", True,
           f"active={vcam_info['active']} status={vcam_info['status']} devices={devices or 'none'}")

    # 7 — 4-stage transition timeline through the real app state machine
    timeline_ok = False
    save_names = ("selftest_stage_flash.png", "selftest_stage_black.png", "selftest_stage_crows.png",
                  "selftest_stage_invisible.png", "selftest_stage_reverse.png", "selftest_stage_live.png")
    try:
        from .demo import DemoSource
        from .main import (
            PHASE_INVISIBLE,
            PHASE_IN_BLACK,
            PHASE_IN_CROWS,
            PHASE_IN_FLASH,
            PHASE_OUT_BLACK,
            PHASE_OUT_CROWS,
            PHASE_OUT_FLASH,
            PHASE_VISIBLE,
            CrowJutsuApp,
        )

        dt = 1.0 / FPS
        scene3 = DemoScene(W, H, FPS)
        app = CrowJutsuApp(cfg, DemoSource(W, H, FPS), enable_vcam=False, enable_preview=False)
        try:
            image3 = scene3.frame(3.0)
            snap3 = app.tracker.process_sync(image3, now=500.0)
            app.plate = scene3.plate()
            app.tracker.set_plate(app.plate)
            plate3 = app.plate

            app.toggle(snap3.mask)

            order: list[str] = []
            frames: dict[str, np.ndarray] = {}
            counts: dict[str, int] = {}
            reverse_progress: list[float] = []
            reappeared = False
            for _ in range(400):
                ph = app.phase
                if ph not in frames:
                    frames[ph] = app.compose_frame(image3, snap3).copy()
                    order.append(ph)
                if ph == PHASE_IN_CROWS:
                    reverse_progress.append(app._crow_progress())
                counts[ph] = counts.get(ph, 0) + 1
                if ph == PHASE_INVISIBLE and not reappeared:
                    reappeared = True
                    app.toggle(snap3.mask)  # start the reverse sequence
                    continue
                if ph == PHASE_VISIBLE and reappeared:
                    break
                app._advance(dt, snap3.mask)

            out_ok = order[:4] == [PHASE_OUT_FLASH, PHASE_OUT_BLACK, PHASE_OUT_CROWS, PHASE_INVISIBLE]
            in_ok = [p for p in order if p in (PHASE_IN_CROWS, PHASE_IN_BLACK, PHASE_IN_FLASH, PHASE_VISIBLE)] == [
                PHASE_IN_CROWS, PHASE_IN_BLACK, PHASE_IN_FLASH, PHASE_VISIBLE
            ]
            flash_s = float(cfg.get("transition.flash_seconds", 0.15))
            black_s = float(cfg.get("transition.black_seconds", 0.20))
            crow_s = float(cfg.get("transition.crow_seconds", 0.95))

            def near(count: int, seconds: float) -> bool:
                return abs(count * dt - seconds) <= dt * 1.5 + 1e-6

            durations_ok = (
                near(counts.get(PHASE_OUT_FLASH, 0), flash_s)
                and near(counts.get(PHASE_OUT_BLACK, 0), black_s)
                and near(counts.get(PHASE_OUT_CROWS, 0), crow_s)
                and near(counts.get(PHASE_IN_CROWS, 0), crow_s)
                and near(counts.get(PHASE_IN_BLACK, 0), black_s)
                and near(counts.get(PHASE_IN_FLASH, 0), flash_s)
            )

            # Stage A frame: duotone crimson/black only (B=G=0 everywhere)
            f_flash = frames.get(PHASE_OUT_FLASH)
            flash_ok = f_flash is not None and int(f_flash[..., 0].max()) == 0 and int(f_flash[..., 1].max()) == 0

            # Stage B frame: silhouette interior is exactly 0,0,0
            f_black = frames.get(PHASE_OUT_BLACK)
            core3 = cv2.erode((snap3.mask > 0.9).astype(np.uint8), np.ones((13, 13), np.uint8)) > 0
            black_ok = f_black is not None and bool(core3.any()) and int(f_black[core3].max()) == 0

            # Stage C first frame: silhouette hidden -> matches clean plate
            f_crows = frames.get(PHASE_OUT_CROWS)
            hidden_ok = (f_crows is not None
                         and float(np.mean(np.abs(f_crows.astype(np.int16) - plate3.astype(np.int16)))) < 6.0)

            # Reappear crows play in reverse: progress starts at 1 and decreases
            rev_ok = len(reverse_progress) >= 3 and reverse_progress[0] > 0.9 and reverse_progress[-1] < 0.2

            # Stage D final: live user is back (much closer to live than to the plate)
            f_live = frames.get(PHASE_VISIBLE)
            d_live = float(np.mean(np.abs(f_live.astype(np.float32) - image3.astype(np.float32)))) if f_live is not None else 999.0
            d_plate = float(np.mean(np.abs(f_live.astype(np.float32) - plate3.astype(np.float32)))) if f_live is not None else 0.0
            live_ok = f_live is not None and d_live < 8.0 and d_live < d_plate

            timeline_ok = bool(out_ok and in_ok and durations_ok and flash_ok and black_ok and hidden_ok
                               and rev_ok and live_ok)
            record("transition_timeline", timeline_ok,
                   f"order={order} counts={ {k: counts.get(k, 0) for k in order} } "
                   f"flash={flash_ok} black={black_ok} hidden={hidden_ok} reverse={rev_ok} live={live_ok}")

            for name, key in zip(save_names, (PHASE_OUT_FLASH, PHASE_OUT_BLACK, PHASE_OUT_CROWS,
                                              PHASE_INVISIBLE, PHASE_IN_CROWS, PHASE_VISIBLE)):
                if key in frames:
                    cv2.imwrite(str(out_dir / name), frames[key])
        finally:
            app.close()
    except Exception as exc:  # noqa: BLE001
        record("transition_timeline_error", False, repr(exc))

    record("transition_frames_written", all((out_dir / n).exists() for n in save_names), f"{out_dir}")

    # 8 — `d` debug overlay: hand skeleton + seal status + eye-contour polygons
    try:
        from .main import draw_debug_overlay

        dbg_live = scene.frame(3.0)
        fake_pts = np.array(
            [[x * W, y * H] for x, y in
             ((0.50, 0.62), (0.47, 0.60), (0.45, 0.57), (0.44, 0.54), (0.43, 0.52),
              (0.47, 0.55), (0.46, 0.51), (0.45, 0.48), (0.44, 0.45),
              (0.50, 0.55), (0.50, 0.50), (0.50, 0.46), (0.50, 0.42),
              (0.53, 0.55), (0.54, 0.51), (0.54, 0.47), (0.55, 0.44),
              (0.56, 0.57), (0.58, 0.54), (0.59, 0.51), (0.60, 0.48))],
            np.float32,
        )
        fake_snap = SimpleNamespace(mask=snap.mask, eyes=snap.eyes, hand_points=[fake_pts],
                                    seal=True, seal_score=0.98, hands=2, hold_progress=1.0)
        dbg = dbg_live.copy()
        draw_debug_overlay(dbg, fake_snap, "visible")
        delta = np.abs(dbg.astype(np.int16) - dbg_live.astype(np.int16)).max(axis=2)
        panel_changed = bool(delta[14:118, 16:408].max() > 20)
        # hand region
        hx, hy = fake_pts[:, 0], fake_pts[:, 1]
        hand_changed = bool(delta[int(hy.min()) - 3:int(hy.max()) + 3, int(hx.min()) - 3:int(hx.max()) + 3].max() > 20)
        # eye contours drawn at the FaceLandmarker polygon vertices
        eye_changed = True
        for e in snap.eyes:
            poly = np.asarray(e["polygon"], np.float32)
            ok_pts = 0
            for px, py in poly:
                x, y = int(round(float(px))), int(round(float(py)))
                if 2 <= x < W - 2 and 2 <= y < H - 2 and int(delta[y - 2:y + 3, x - 2:x + 3].max()) > 20:
                    ok_pts += 1
            if ok_pts < 10:
                eye_changed = False
        dbg_path = out_dir / "selftest_debug.png"
        cv2.imwrite(str(dbg_path), dbg)
        record("debug_overlay",
               panel_changed and hand_changed and eye_changed and dbg_path.exists(),
               f"hands={len(snap.hand_points) and 'drawn'} panel={panel_changed} hand_skeleton={hand_changed} "
               f"eye_contours={eye_changed} ({len(snap.eyes)} eyes) -> {dbg_path.name}")
    except Exception as exc:  # noqa: BLE001
        record("debug_overlay", False, repr(exc))

    # 9 — HUD preview render (status bar + hold meter), saved as an image
    try:
        from .main import draw_hold_meter, draw_status_bar

        hud = scene.frame(1.4).copy()
        draw_hold_meter(hud, 0.65, True)
        draw_status_bar(
            hud,
            "READY: join hands at chest (or 'i') to disappear",
            (120, 235, 150),
            f"plate: yes  |  vcam: ON  |  {24} fps",
            int(cfg.get("preview.status_bar", 62)),
        )
        hud_path = out_dir / "selftest_hud.png"
        cv2.imwrite(str(hud_path), hud)
        record("hud_render", hud_path.exists() and hud_path.stat().st_size > 10000, str(hud_path))
    except Exception as exc:  # noqa: BLE001
        record("hud_render", False, repr(exc))

    hard_failed = [c for c in checks if c["hard"] and not c["ok"]]
    report = {
        "ok": len(hard_failed) == 0,
        "checked_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "resolution": [W, H],
        "fps": FPS,
        "vcam": vcam_info,
        "checks": checks,
    }
    (out_dir / "selftest_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[crow-jutsu-cam] selftest {'PASSED' if report['ok'] else 'FAILED'} "
          f"({len(checks) - len(hard_failed)}/{len(checks)} checks) -> {out_dir / 'selftest_report.json'}")
    return 0 if report["ok"] else 1
