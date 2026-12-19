"""Crow Jutsu Cam — entry point and real-time loop.

Transition grammar (symmetric, stage-timed, no dimming or cross-fade):
  disappear:  A crimson/black duotone flash (0.15s)  ->  B solid black silhouette
              (0.20s)  ->  C chroma-keyed crow burst from the silhouette while the
              silhouette is hidden  ->  clean plate only.
  reappear:   D reverse crow burst converging  ->  solid black silhouette (0.20s)
              ->  crimson/black flash + shake (0.15s)  ->  live solid user.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .audio import SfxPlayer
from .camera_out import VirtualCamera
from .compositor import (
    apply_camera_shake,
    compose,
    overlay_premultiplied,
    red_flash_overlay,
    solid_silhouette,
)
from .config import Config, load_config
from .crow_video import burst_target, load_crow_burst_from_config
from .eyes import draw_eye_glow
from .renderer import create_renderer
from .tracker import Tracker

# ----------------------------------------------------------------- phases
PHASE_VISIBLE = "visible"
PHASE_OUT_FLASH = "out_flash"
PHASE_OUT_BLACK = "out_black"
PHASE_OUT_CROWS = "out_crows"
PHASE_INVISIBLE = "invisible"
PHASE_IN_CROWS = "in_crows"
PHASE_IN_BLACK = "in_black"
PHASE_IN_FLASH = "in_flash"

OUT_PHASES = (PHASE_OUT_FLASH, PHASE_OUT_BLACK, PHASE_OUT_CROWS)
IN_PHASES = (PHASE_IN_CROWS, PHASE_IN_BLACK, PHASE_IN_FLASH)
PERSON_HIDDEN = (PHASE_OUT_CROWS, PHASE_IN_CROWS, PHASE_INVISIBLE)
BLACK_STAGES = (PHASE_OUT_BLACK, PHASE_IN_BLACK)
FLASH_STAGES = (PHASE_OUT_FLASH, PHASE_IN_FLASH)
CROW_STAGES = (PHASE_OUT_CROWS, PHASE_IN_CROWS)


# ------------------------------------------------------------------- sources
class CameraSource:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.index = int(cfg.get("camera.index", 0))
        self.w = int(cfg.get("camera.width", 1280))
        self.h = int(cfg.get("camera.height", 720))
        self.fps = int(cfg.get("camera.fps", 30))
        self.mirror = bool(cfg.get("camera.mirror", True))
        backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
        self.cap = cv2.VideoCapture(self.index, backend)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(self.index)
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open camera index {self.index}")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.w)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.h)
        self.cap.set(cv2.CAP_PROP_FPS, self.fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        for _ in range(int(cfg.get("camera.warmup_frames", 6))):
            self.cap.read()
        self._fail_count = 0

    def read(self) -> tuple[bool, np.ndarray]:
        ok, frame = self.cap.read()
        if not ok:
            self._fail_count += 1
            if self._fail_count < 30:
                return True, np.zeros((self.h, self.w, 3), np.uint8)
            return False, np.zeros((self.h, self.w, 3), np.uint8)
        self._fail_count = 0
        if frame.shape[1] != self.w or frame.shape[0] != self.h:
            frame = cv2.resize(frame, (self.w, self.h), interpolation=cv2.INTER_AREA)
        if self.mirror:
            frame = cv2.flip(frame, 1)
        return True, frame

    def poll_events(self) -> list[str]:
        return []

    def close(self) -> None:
        if self.cap is not None:
            self.cap.release()


# ----------------------------------------------------------------------- HUD
def draw_status_bar(
    img: np.ndarray,
    line1: str,
    accent: tuple[int, int, int],
    info_right: str,
    bar_height: int = 62,
) -> None:
    h, w = img.shape[:2]
    y0 = h - bar_height
    strip = img[y0:h].astype(np.float32)
    tint = np.array([18, 17, 16], np.float32)  # BGR dark
    img[y0:h] = (strip * 0.16 + tint * 0.84).astype(np.uint8)
    cv2.line(img, (0, y0), (w, y0), accent, 2, cv2.LINE_AA)

    font = cv2.FONT_HERSHEY_DUPLEX
    cv2.putText(img, line1, (18, y0 + 27), font, 0.62, accent, 1, cv2.LINE_AA)
    controls = "b: capture background   |   i: toggle   |   d: debug   |   q: quit"
    cv2.putText(img, controls, (18, h - 13), font, 0.44, (188, 188, 188), 1, cv2.LINE_AA)
    if info_right:
        (tw, _th), _ = cv2.getTextSize(info_right, font, 0.42, 1)
        cv2.putText(img, info_right, (w - tw - 16, y0 + 27), font, 0.42, (175, 175, 175), 1, cv2.LINE_AA)


def draw_hold_meter(img: np.ndarray, progress: float, active: bool) -> None:
    if not active and progress <= 0.0:
        return
    h, w = img.shape[:2]
    bw, bh = 260, 9
    x0 = (w - bw) // 2
    y0 = 22
    cv2.rectangle(img, (x0 - 2, y0 - 2), (x0 + bw + 2, y0 + bh + 2), (24, 24, 26), -1)
    fill = int(bw * max(0.0, min(1.0, progress)))
    color = (80, 230, 150) if progress >= 1.0 else (80, 190, 240)
    cv2.rectangle(img, (x0, y0), (x0 + fill, y0 + bh), color, -1)
    label = "SEAL" if active else ""
    if label:
        cv2.putText(img, label, (x0 - 58, y0 + bh + 1), cv2.FONT_HERSHEY_DUPLEX, 0.45, color, 1, cv2.LINE_AA)


HAND_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
    (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18),
    (18, 19), (19, 20), (0, 17),
)


def draw_hand_debug(img: np.ndarray, hand_points: list[np.ndarray]) -> None:
    for pts in hand_points:
        if pts is None or len(pts) < 21:
            continue
        drawer = cv2.FILLED
        for a, b in HAND_EDGES:
            cv2.line(img, tuple(pts[a].astype(int)), tuple(pts[b].astype(int)), (60, 220, 255), 2, cv2.LINE_AA)
        for p in pts:
            cv2.circle(img, tuple(p.astype(int)), 4, (0, 255, 180), drawer, cv2.LINE_AA)


def draw_eye_debug(img: np.ndarray, eyes: list[Any]) -> None:
    """Draw the 16-point FaceLandmarker eyelid contour + iris centre per eye."""
    for idx, eye in enumerate(eyes):
        if isinstance(eye, dict):
            poly = np.asarray(eye["polygon"], np.float32).reshape(-1, 2)
            cx, cy = eye["center"]
            r = float(eye["radius"])
        else:
            cx, cy, r = (float(v) for v in eye)
            ang = np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False)
            poly = np.stack([cx + np.cos(ang) * r * 1.7, cy + np.sin(ang) * r * 0.72], axis=1)
        if poly.shape[0] < 3:
            continue
        pts = np.round(poly).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(img, [pts], True, (60, 255, 120), 1, cv2.LINE_AA)
        for p in poly:
            cv2.circle(img, (int(round(float(p[0]))), int(round(float(p[1])))), 2, (0, 120, 255), -1, cv2.LINE_AA)
        cv2.circle(img, (int(round(cx)), int(round(cy))), max(2, int(round(r))), (255, 255, 0), 1, cv2.LINE_AA)
        cv2.circle(img, (int(round(cx)), int(round(cy))), 2, (255, 255, 0), -1, cv2.LINE_AA)
        label = "R" if idx == 0 else ("L" if idx == 1 else str(idx))
        cv2.putText(img, label, (int(round(float(poly[:, 0].min()))) - 14, int(round(float(poly[:, 1].min()))) - 4),
                    cv2.FONT_HERSHEY_DUPLEX, 0.42, (60, 255, 120), 1, cv2.LINE_AA)


def draw_debug_overlay(img: np.ndarray, snap: Any, phase: str = "") -> None:
    """Full `d` debug overlay: silhouette outline, hand skeletons, seal status, eye contours."""
    h, w = img.shape[:2]
    mask = getattr(snap, "mask", None)
    if mask is not None:
        binary = (np.asarray(mask) > 0.5).astype(np.uint8)
        if int(binary.sum()) > 0:
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(img, contours, -1, (255, 190, 60), 1, cv2.LINE_AA)

    draw_hand_debug(img, list(getattr(snap, "hand_points", []) or []))
    draw_eye_debug(img, list(getattr(snap, "eyes", []) or []))

    # ---- seal proximity status panel (top-left)
    seal = bool(getattr(snap, "seal", False))
    score = float(getattr(snap, "seal_score", 0.0))
    hands = int(getattr(snap, "hands", 0))
    hold = float(getattr(snap, "hold_progress", 0.0))
    accent = (80, 235, 140) if seal else ((90, 200, 255) if hands >= 2 else (190, 190, 190))
    x0, y0, pw, ph = 16, 14, 392, 104
    overlay = img[y0:y0 + ph, x0:x0 + pw]
    img[y0:y0 + ph, x0:x0 + pw] = (overlay.astype(np.float32) * 0.28 + 14.0).astype(np.uint8)
    cv2.rectangle(img, (x0, y0), (x0 + pw, y0 + ph), accent, 1, cv2.LINE_AA)
    font = cv2.FONT_HERSHEY_DUPLEX
    title = "SEAL LOCKED" if seal else ("HANDS NEAR" if hands >= 2 else "NO SEAL")
    cv2.putText(img, f"debug  |  {title}", (x0 + 10, y0 + 24), font, 0.55, accent, 1, cv2.LINE_AA)
    cv2.putText(img, f"hands {hands}   score {score:0.2f}   hold {hold * 100:0.0f}%",
                (x0 + 10, y0 + 48), font, 0.44, (210, 210, 210), 1, cv2.LINE_AA)
    cv2.putText(img, f"eyes {len(getattr(snap, 'eyes', []) or [])}   phase {phase or '-'}",
                (x0 + 10, y0 + 70), font, 0.44, (210, 210, 210), 1, cv2.LINE_AA)
    # proximity bar: how close the hand geometry is to a locked seal
    bx0, by = x0 + 10, y0 + 82
    bw, bh = pw - 20, 8
    cv2.rectangle(img, (bx0, by), (bx0 + bw, by + bh), (46, 46, 48), -1)
    fill = int(bw * max(0.0, min(1.0, score)))
    cv2.rectangle(img, (bx0, by), (bx0 + fill, by + bh), accent, -1)


# ----------------------------------------------------------------------- app
class CrowJutsuApp:
    def __init__(
        self,
        cfg: Config,
        source: Any,
        *,
        enable_vcam: bool = True,
        enable_preview: bool = True,
        debug: bool = False,
        global_hotkeys: bool = False,
    ):
        self.cfg = cfg
        self.source = source
        self.enable_preview = enable_preview
        self.debug = debug
        self.use_global_hotkeys = bool(global_hotkeys or cfg.get("hotkeys.global", False))

        self.w = int(cfg.get("camera.width", 1280))
        self.h = int(cfg.get("camera.height", 720))
        self.fps = int(cfg.get("camera.fps", 30))
        self.window = str(cfg.get("preview.window", "Crow Jutsu Cam"))
        self.bar_h = int(cfg.get("preview.status_bar", 62))

        self.tracker = Tracker(cfg, self.w, self.h)
        self.renderer = create_renderer(cfg, self.w, self.h)
        self.vcam = VirtualCamera(cfg, self.w, self.h, self.fps, enabled=enable_vcam)
        self.sfx = SfxPlayer(cfg)
        self.crow = load_crow_burst_from_config(cfg)

        self.particle_counts = dict(cfg.get("transition.particles", {}) or {})
        self.fallback_counts = dict(cfg.get("transition.fallback_particles", {}) or {})
        self.crow_scale = float(cfg.get("transition.crow_scale", 1.85))
        self.crow_offset_y = float(cfg.get("transition.crow_offset_y", 0.0))
        self.flash_seconds = max(0.02, float(cfg.get("transition.flash_seconds", 0.15)))
        self.black_seconds = max(0.02, float(cfg.get("transition.black_seconds", 0.20)))
        self.crow_seconds = max(0.05, float(cfg.get("transition.crow_seconds", 0.95)))
        self.shake_px = float(cfg.get("transition.shake_px", 9.0)) * (self.h / 720.0)
        self.shake_deg = float(cfg.get("transition.shake_deg", 0.35))
        self.shake_seconds = max(0.05, float(cfg.get("transition.shake_seconds", 0.55)))
        self.min_person_ratio = float(cfg.get("inference.min_person_ratio", 0.004))

        self.plate: np.ndarray | None = None
        if hasattr(source, "plate"):
            try:
                self.plate = source.plate()
            except Exception:
                self.plate = None
        self.tracker.set_plate(self.plate)

        self.phase = PHASE_VISIBLE
        self.phase_t = 0.0
        self.eye_flash = 0.0
        self.trauma = 0.0
        self.clock = 0.0
        self.sharingan = bool(cfg.get("sharingan.enabled", True))
        self.charge_glow = bool(cfg.get("sharingan.charge_glow", True))
        self.glow_seconds = max(0.05, float(cfg.get("sharingan.glow_seconds", 0.9)))
        self._key_down: dict[int, bool] = {}
        self._empty_streak: deque[np.ndarray] = deque(maxlen=14)
        self._plate_notice_until = 0.0
        self._notice = ""
        self._preview_ready = False

    # --------------------------------------------------------------- helpers
    def _notice_text(self, text: str, seconds: float = 2.5) -> None:
        self._notice = text
        self._plate_notice_until = time.perf_counter() + seconds

    def _state_line(self) -> tuple[str, tuple[int, int, int]]:
        if self.phase == PHASE_VISIBLE:
            if self.plate is None:
                return "READY: press 'b' to capture a clean background", (80, 210, 255)
            return "READY: join hands at chest (or 'i') to disappear", (120, 235, 150)
        if self.phase in OUT_PHASES:
            return "DISAPPEARING...", (140, 180, 255)
        if self.phase == PHASE_INVISIBLE:
            return "INVISIBLE: join hands at chest (or 'i') to reappear", (255, 210, 100)
        return "REAPPEARING...", (140, 220, 255)

    # ------------------------------------------------------------- plate ops
    def capture_plate_countdown(self, seconds: float, capture_frames: int) -> None:
        """Show a countdown, collect frames, store the temporal median as plate."""
        seconds = max(0.0, float(seconds))
        start = time.perf_counter()
        collected: deque[np.ndarray] = deque(maxlen=max(8, int(capture_frames) * 2))
        while True:
            ok, raw = self.source.read()
            if not ok:
                break
            frame = self._prepare(raw)
            self.tracker.submit(frame)
            collected.append(frame.copy())
            remaining = seconds - (time.perf_counter() - start)
            if self.enable_preview:
                preview = frame.copy()
                if remaining > 0:
                    txt = f"CAPTURING BACKGROUND IN {remaining:0.1f}s - step out of frame"
                    color = (80, 210, 255)
                    big = f"{int(np.ceil(remaining))}"
                    cv2.putText(preview, big, (self.w // 2 - 40, self.h // 2), cv2.FONT_HERSHEY_DUPLEX, 3.2, color, 6, cv2.LINE_AA)
                else:
                    txt = "CAPTURING..."
                    color = (120, 235, 150)
                draw_status_bar(preview, txt, color, "hold still - 'b' now - 'q' abort", self.bar_h)
                self._show(preview)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    self._notice_text("background capture cancelled")
                    return
                if key in (ord("b"), 32):
                    seconds = min(seconds, time.perf_counter() - start)
            if remaining <= 0:
                break
            time.sleep(0.002)

        if len(collected) >= 4:
            take = list(collected)[-max(8, capture_frames):]
            stack = np.stack(take, axis=0)
            plate = np.median(stack, axis=0).astype(np.uint8)
            self.plate = plate
            self.tracker.set_plate(plate)
            self._empty_streak.clear()
            self._notice_text("clean background captured")
        self._drain_source_events()

    def _drain_source_events(self) -> None:
        if hasattr(self.source, "poll_events"):
            try:
                self.source.poll_events()
            except Exception:
                pass

    def _prepare(self, raw: np.ndarray) -> np.ndarray:
        frame = raw
        if frame.shape[1] != self.w or frame.shape[0] != self.h:
            frame = cv2.resize(frame, (self.w, self.h), interpolation=cv2.INTER_AREA)
        return frame

    # --------------------------------------------------------------- display
    def _show(self, image: np.ndarray) -> None:
        if not self.enable_preview:
            return
        if not self._preview_ready:
            cv2.namedWindow(self.window, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
            cw = min(self.w, 1600)
            ch = int(cw * self.h / self.w)
            cv2.resizeWindow(self.window, cw, ch)
            self._preview_ready = True
        cv2.imshow(self.window, image)

    def _window_alive(self) -> bool:
        if not self._preview_ready:
            return True
        try:
            return cv2.getWindowProperty(self.window, cv2.WND_PROP_VISIBLE) >= 1
        except Exception:
            return True

    def _poll_global_keys(self) -> int:
        """Headless mode: read i/b/d/q via Win32 GetAsyncKeyState (edge-triggered)."""
        if sys.platform != "win32":
            return 255
        try:
            import ctypes

            user32 = ctypes.windll.user32
            vks = {ord("i"): 0x49, ord("b"): 0x42, ord("d"): 0x44, ord("q"): 0x51, 27: 0x1B}
            pressed = 255
            for ch, vk in vks.items():
                down = bool(user32.GetAsyncKeyState(vk) & 0x8000)
                was = self._key_down.get(vk, False)
                self._key_down[vk] = down
                if down and not was and pressed == 255:
                    pressed = ch
            return pressed
        except Exception:
            return 255

    # ------------------------------------------------------------ transition
    def toggle(self, mask: np.ndarray | None = None) -> None:
        """Switch VISIBLE <-> INVISIBLE, starting the matching 4-stage sequence."""
        snap_mask = self.tracker.snapshot().mask if mask is None else mask
        if self.phase in (PHASE_VISIBLE,) or self.phase in OUT_PHASES:
            self._begin_disappear(snap_mask)
        else:
            self._begin_reappear(snap_mask)

    def _begin_disappear(self, mask: np.ndarray) -> None:
        self._enter(PHASE_OUT_FLASH)
        self.trauma = 1.0
        self.eye_flash = 1.0
        self.sfx.play("disappear")
        if self.crow is None:
            # No clip on disk: fall back to the procedural burst immediately.
            self.renderer.particles.burst(mask, self.fallback_counts)

    def _begin_reappear(self, mask: np.ndarray) -> None:
        self._enter(PHASE_IN_CROWS)
        self.eye_flash = 1.0
        self.sfx.play("appear")
        counts = self.fallback_counts if self.crow is None else self.particle_counts
        self.renderer.particles.converge(mask, counts)

    def _enter(self, phase: str) -> None:
        self.phase = phase
        self.phase_t = 0.0

    def _advance(self, dt: float, mask: np.ndarray | None = None) -> None:
        self.clock += dt
        self.phase_t += dt
        p = self.phase
        if p == PHASE_OUT_FLASH and self.phase_t >= self.flash_seconds:
            self._enter(PHASE_OUT_BLACK)
        elif p == PHASE_OUT_BLACK and self.phase_t >= self.black_seconds:
            self._enter(PHASE_OUT_CROWS)
            if self.crow is not None and mask is not None:
                self.renderer.particles.burst(mask, self.particle_counts)
        elif p == PHASE_OUT_CROWS and self.phase_t >= self.crow_seconds:
            self._enter(PHASE_INVISIBLE)
        elif p == PHASE_IN_CROWS and self.phase_t >= self.crow_seconds:
            self._enter(PHASE_IN_BLACK)
        elif p == PHASE_IN_BLACK and self.phase_t >= self.black_seconds:
            self._enter(PHASE_IN_FLASH)
            self.trauma = 1.0
        elif p == PHASE_IN_FLASH and self.phase_t >= self.flash_seconds:
            self._enter(PHASE_VISIBLE)

        self.eye_flash = max(0.0, self.eye_flash - dt / self.glow_seconds)
        self.trauma = max(0.0, self.trauma - dt / self.shake_seconds)

    def _flash_strength(self) -> float:
        if self.phase not in FLASH_STAGES:
            return 0.0
        return float(np.clip(1.0 - self.phase_t / self.flash_seconds, 0.0, 1.0))

    def _crow_progress(self) -> float:
        p = float(np.clip(self.phase_t / self.crow_seconds, 0.0, 1.0))
        return (1.0 - p) if self.phase == PHASE_IN_CROWS else p

    def compose_frame(self, frame: np.ndarray, snap: Any) -> np.ndarray:
        """Build the transition frame for the current phase (no HUD, no vcam)."""
        mask = snap.mask
        phase = self.phase

        if phase == PHASE_VISIBLE:
            # Fast path: byte-exact live frame, zero plate bleed-through.
            out = frame.copy()
        elif phase in BLACK_STAGES:
            base = self.plate if self.plate is not None else frame
            out = solid_silhouette(base, mask)
        elif phase in PERSON_HIDDEN:
            base = self.plate if self.plate is not None else frame
            out = base.copy()
        else:  # flash stages: live silhouette underneath the duotone flash
            out = compose(frame, self.plate, mask)

        # Sharingan eye glow rides on the visible person only (never on the
        # solid-black silhouette or while the silhouette is hidden).
        if self.sharingan and snap.eyes and phase in (PHASE_VISIBLE, *FLASH_STAGES):
            charge = float(snap.hold_progress) * 0.95 if self.charge_glow else 0.0
            if phase != PHASE_VISIBLE:
                charge = 0.0
            intensity = max(charge, self.eye_flash)
            if intensity > 0.004:
                out = draw_eye_glow(out, snap.eyes, intensity, self.clock * 2.2)

        flash = self._flash_strength()
        if flash > 0.004:
            out = red_flash_overlay(out, flash)

        if self.crow is not None and phase in CROW_STAGES:
            center, size = burst_target(mask, self.w, self.h, self.crow, self.crow_scale, self.crow_offset_y)
            out = self.crow.draw(out, self._crow_progress(), center, size)

        ov_rgb, ov_a = self.renderer.render()
        out = overlay_premultiplied(out, ov_rgb, ov_a)

        if self.trauma > 0.004:
            out = apply_camera_shake(out, self.clock, self.trauma, self.shake_px, self.shake_deg)
        return out

    # ------------------------------------------------------------------ loop
    def run(
        self,
        *,
        max_seconds: float | None = None,
        writer: cv2.VideoWriter | None = None,
    ) -> int:
        self.tracker.start()
        t_loop_start = time.perf_counter()
        prev = t_loop_start
        next_deadline = t_loop_start
        frames_written = 0
        synthetic = bool(getattr(self.source, "synthetic", False))
        sim_time = 0.0

        try:
            while True:
                ok, raw = self.source.read()
                if not ok:
                    break
                frame = self._prepare(raw)
                self.tracker.submit(frame)
                snap = self.tracker.snapshot()

                events = self.tracker.pop_events()
                if hasattr(self.source, "poll_events"):
                    events += self.source.poll_events()
                for ev in events:
                    if ev == "toggle":
                        self.toggle(snap.mask)

                key = 255
                if self.enable_preview:
                    key = cv2.waitKey(1) & 0xFF
                elif self.use_global_hotkeys:
                    key = self._poll_global_keys()

                if key == ord("i"):
                    self.toggle(snap.mask)
                elif key == ord("b"):
                    self.capture_plate_countdown(float(self.cfg.get("background.countdown", 3.0)),
                                                 int(self.cfg.get("background.capture_frames", 28)))
                elif key == ord("d"):
                    self.debug = not self.debug
                elif key in (ord("q"), 27):
                    break

                # Preview window minimized/hidden must NOT stop the 30 FPS pipeline.

                # Auto-capture a plate on the fly once the person is out of frame.
                if self.plate is None and snap.person_ratio < self.min_person_ratio:
                    self._empty_streak.append(frame.copy())
                    if len(self._empty_streak) >= 10:
                        self.plate = np.median(np.stack(list(self._empty_streak), axis=0), axis=0).astype(np.uint8)
                        self.tracker.set_plate(self.plate)
                        self._notice_text("clean background captured automatically")
                elif self.plate is None:
                    self._empty_streak.clear()

                now = time.perf_counter()
                if synthetic:
                    # Synthetic demo: step simulated time at exactly 1/fps so
                    # output timing is independent of render speed.
                    dt = 1.0 / self.fps
                    sim_time += dt
                else:
                    dt = min(0.1, max(0.001, now - prev))
                prev = now
                self._advance(dt, snap.mask)
                self.renderer.update(dt)

                out = self.compose_frame(frame, snap)

                # Virtual camera gets the clean composite (no HUD).
                self.vcam.send(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))

                if writer is not None:
                    writer.write(out)
                    frames_written += 1

                if self.enable_preview:
                    preview = out
                    if self.debug:
                        preview = out.copy()
                        draw_debug_overlay(preview, snap, self.phase)
                    line1, accent = self._state_line()
                    vcam_tag = "vcam: ON" if self.vcam.active else "vcam: off"
                    plate_tag = "plate: yes" if self.plate is not None else "plate: NO"
                    info = f"{plate_tag}  |  {vcam_tag}  |  {snap.infer_fps:0.0f} fps"
                    draw_hold_meter(preview, snap.hold_progress, snap.seal)
                    notice = self._notice if time.perf_counter() < self._plate_notice_until else ""
                    if notice:
                        (tw, _), _ = cv2.getTextSize(notice, cv2.FONT_HERSHEY_DUPLEX, 0.55, 1)
                        cv2.putText(preview, notice, ((self.w - tw) // 2, 64), cv2.FONT_HERSHEY_DUPLEX, 0.55, (120, 235, 150), 1, cv2.LINE_AA)
                    draw_status_bar(preview, line1, accent, info, self.bar_h)
                    self._show(preview)

                elapsed = sim_time if synthetic else (now - t_loop_start)
                if max_seconds is not None and elapsed >= max_seconds:
                    break

                # Pace real-camera loops to the target FPS even when preview is
                # minimized or fully headless; synthetic demo runs unthrottled.
                if not synthetic:
                    next_deadline += 1.0 / self.fps
                    now_p = time.perf_counter()
                    if next_deadline < now_p - 0.25:
                        next_deadline = now_p + 1.0 / self.fps
                    wait = next_deadline - now_p
                    if wait > 0:
                        time.sleep(min(wait, 0.1))
        finally:
            self.close()
        return frames_written

    def close(self) -> None:
        try:
            self.tracker.close()
        except Exception:
            pass
        try:
            self.renderer.close()
        except Exception:
            pass
        try:
            self.vcam.close()
        except Exception:
            pass
        try:
            self.sfx.close()
        except Exception:
            pass
        try:
            self.source.close()
        except Exception:
            pass
        if self.enable_preview:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass


# ----------------------------------------------------------------------- CLI
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Crow Jutsu Cam — Itachi-style crow vanish virtual camera")
    p.add_argument("--config", default=None, help="path to config.json")
    p.add_argument("--camera", type=int, default=None, help="override camera index")
    p.add_argument("--no-vcam", action="store_true", help="disable OBS Virtual Camera output")
    p.add_argument("--no-preview", action="store_true", help="headless: no preview window (vcam stays on, 30 FPS paced)")
    p.add_argument("--hotkeys", action="store_true", help="global i/b/d/q hotkeys in headless mode (Windows)")
    p.add_argument("--no-render", action="store_true", help="force the software particle renderer")
    p.add_argument("--no-countdown", action="store_true", help="skip the startup background countdown")
    p.add_argument("--demo", action="store_true", help="use the synthetic scene instead of a webcam")
    p.add_argument("--render", default=None, help="write composited output to this video path")
    p.add_argument("--seconds", type=float, default=None, help="stop after N seconds")
    p.add_argument("--debug", action="store_true", help="start with the debug overlay (d) on")
    p.add_argument("--selftest", action="store_true", help="run headless unit/integration checks and exit")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    if args.camera is not None:
        cfg["camera"]["index"] = args.camera
    if args.no_render:
        cfg["renderer"]["enabled"] = False

    if args.selftest:
        from .selftest import run_selftest

        return run_selftest(cfg, args)

    use_demo = bool(args.demo)
    source: Any
    if use_demo:
        from .demo import DemoSource

        source = DemoSource(int(cfg.get("camera.width", 1280)), int(cfg.get("camera.height", 720)),
                            int(cfg.get("camera.fps", 30)))
    else:
        try:
            source = CameraSource(cfg)
        except RuntimeError as exc:
            print(f"[crow-jutsu-cam] {exc}. Connect a webcam, pick another index with "
                  f"--camera N, or run the synthetic scene with --demo.", file=sys.stderr)
            return 1

    preview = not args.no_preview
    # pyvirtualcam keeps streaming in headless (--no-preview) runs unless --no-vcam.
    vcam_enabled = not args.no_vcam

    app = CrowJutsuApp(cfg, source, enable_vcam=vcam_enabled, enable_preview=preview,
                       debug=args.debug, global_hotkeys=args.hotkeys)

    writer = None
    if args.render:
        out_path = Path(args.render)
        if not out_path.is_absolute():
            out_path = cfg.project_root / out_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_path), fourcc, float(cfg.get("camera.fps", 30)), (app.w, app.h))
        if not writer.isOpened():
            print(f"[crow-jutsu-cam] cannot open video writer for {out_path}", file=sys.stderr)
            writer = None

    crow_tag = f"{app.crow.n_frames}f/{app.crow.width}x{app.crow.height}" if app.crow is not None else "off"
    print(f"[crow-jutsu-cam] tracker={app.tracker._backend} renderer={app.renderer.backend} "
          f"crow_video={crow_tag} vcam={app.vcam.status} audio={app.sfx.status}")

    try:
        if not use_demo and not args.no_countdown and bool(cfg.get("background.capture_on_start", True)):
            app.tracker.start()
            app.capture_plate_countdown(float(cfg.get("background.countdown", 3.0)),
                                        int(cfg.get("background.capture_frames", 28)))
            # run() starts the tracker again; start() is idempotent.
        seconds = args.seconds
        if use_demo and seconds is None and args.render:
            seconds = 12.0
        written = app.run(max_seconds=seconds, writer=writer)
        if writer is not None:
            writer.release()
            print(f"[crow-jutsu-cam] wrote {written} frames -> {args.render}")
    finally:
        if writer is not None:
            writer.release()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
