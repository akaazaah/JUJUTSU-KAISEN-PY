"""Synthetic scene for selftests / demo mode (no webcam required).

Draws a beige room with a shelf of colorful objects and a hooded person, with
hands that periodically come together in a prayer seal. Used by --selftest and
--demo to verify the full pipeline deterministically.
"""
from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np


class DemoScene:
    def __init__(self, width: int, height: int, fps: int = 30, seed: int = 5):
        self.w = int(width)
        self.h = int(height)
        self.fps = int(fps)
        self.rng = np.random.default_rng(seed)
        self._plate = self._make_room()
        self._t = 0.0
        # Seal windows (start, end) in seconds; toggle fires `hold` after start.
        self.seal_windows = [(1.0, 1.75), (5.0, 5.75), (9.0, 9.75)]
        self.hold = 0.25
        self._fired = [False] * len(self.seal_windows)
        self._events: list[str] = []

    # ------------------------------------------------------------------ room
    def _make_room(self) -> np.ndarray:
        w, h = self.w, self.h
        top = np.array([198, 210, 222], np.float32)  # warm beige (BGR)
        bot = np.array([150, 168, 186], np.float32)
        ramp = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
        img = (top * (1 - ramp) + bot * ramp).astype(np.uint8)
        img = np.ascontiguousarray(np.broadcast_to(img, (h, w, 3)).copy())

        # ceiling wedge
        cv2.fillPoly(img, [np.array([[0, 0], [w, 0], [w, int(h * 0.14)], [0, int(h * 0.28)]])], (232, 236, 240))
        cv2.line(img, (0, int(h * 0.28)), (w, int(h * 0.14)), (205, 212, 220), 4)

        # desk
        cv2.rectangle(img, (0, int(h * 0.87)), (w, h), (64, 84, 104), -1)
        cv2.rectangle(img, (0, int(h * 0.87)), (w, int(h * 0.885)), (110, 128, 146), -1)

        # shelf unit on the right with colorful props
        sx0, sy0, sx1, sy1 = int(w * 0.80), int(h * 0.07), int(w * 0.99), int(h * 0.82)
        cv2.rectangle(img, (sx0, sy0), (sx1, sy1), (142, 158, 170), -1)
        cv2.rectangle(img, (sx0, sy0), (sx1, sy1), (80, 96, 110), 4)
        palette = [(60, 90, 220), (60, 190, 235), (215, 110, 50), (90, 175, 70), (200, 80, 190), (50, 50, 55)]
        for r in range(4):
            y = int(sy0 + (r + 1) * (sy1 - sy0) / 4.0)
            cv2.rectangle(img, (sx0, y - 4), (sx1, y + 2), (70, 84, 96), -1)
            for c in range(3):
                color = palette[(r * 3 + c + 1) % len(palette)]
                x0 = sx0 + int((c + 0.12) * (sx1 - sx0) / 3)
                x1 = sx0 + int((c + 0.85) * (sx1 - sx0) / 3)
                yb = y - 6
                yt = y - int((sy1 - sy0) / 4.0 * (0.45 + 0.3 * ((r + c) % 3) / 2))
                cv2.rectangle(img, (x0, yt), (x1, yb), color, -1)
                cv2.rectangle(img, (x0, yt), (x1, yb), (30, 34, 40), 2)

        # framed poster left of the shelf
        px0, py0, px1, py1 = int(w * 0.60), int(h * 0.12), int(w * 0.73), int(h * 0.42)
        cv2.rectangle(img, (px0, py0), (px1, py1), (248, 246, 240), -1)
        cv2.rectangle(img, (px0 + 14, py0 + 14), (px1 - 14, py1 - 14), (52, 72, 150), -1)
        cv2.rectangle(img, (px0 + 14, int((py0 + py1) / 2)), (px1 - 14, py1 - 14), (60, 110, 210), -1)
        cv2.circle(img, (int((px0 + px1) / 2), int((py0 + py1) / 2) - 20), 26, (230, 200, 120), -1)

        # subtle camera grain so the plate reads as sensor output
        noise = self.rng.normal(0, 2.0, img.shape).astype(np.float32)
        return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    def plate(self) -> np.ndarray:
        return self._plate.copy()

    # ---------------------------------------------------------------- person
    def seal_amount(self, t: float) -> float:
        for start, end in self.seal_windows:
            if start <= t <= end:
                ramp = min(1.0, (t - start) / 0.25, (end - t) / 0.25)
                return max(0.0, ramp)
        return 0.0

    def _draw_person(self, frame: np.ndarray, t: float) -> np.ndarray:
        h, w = self.h, self.w
        s = h / 720.0
        mask = np.zeros((h, w), np.uint8)
        sway = int(round(6 * math.sin(t * 1.3)))
        cx = w // 2 + sway

        def ellipse(center, axes, angle=0.0, color=(255, 255, 255), mcolor=255, thickness=-1, img_on=True):
            cxy = (int(round(center[0])), int(round(center[1])))
            ax = (max(1, int(round(axes[0]))), max(1, int(round(axes[1]))))
            deg = int(round(angle))
            if img_on:
                cv2.ellipse(frame, cxy, ax, deg, 0, 360, tuple(int(c) for c in color), int(thickness), cv2.LINE_AA)
            cv2.ellipse(mask, cxy, ax, deg, 0, 360, int(mcolor), int(thickness), cv2.LINE_AA)

        # torso / hoodie
        torso = np.array([
            [cx - 205 * s, h + 4], [cx - 160 * s, 482 * s], [cx - 92 * s, 452 * s],
            [cx + 92 * s, 452 * s], [cx + 160 * s, 482 * s], [cx + 205 * s, h + 4],
        ], np.int32)
        cv2.fillPoly(frame, [torso], (34, 32, 38))
        cv2.fillPoly(mask, [torso], 255)
        # hood shadow around head
        ellipse((cx, 338 * s), (132 * s, 128 * s), 0, (30, 28, 34), 255)
        # neck
        ellipse((cx, 408 * s), (40 * s, 42 * s), 0, (150, 172, 206), 255)
        # head
        ellipse((cx, 300 * s), (86 * s, 104 * s), 0, (152, 176, 212), 255)
        # hair
        ellipse((cx, 258 * s), (90 * s, 74 * s), 0, (34, 32, 36), 255)
        cv2.rectangle(frame, (cx - 86, int(250 * s)), (cx - 74, int(322 * s)), (34, 32, 36), -1)
        cv2.rectangle(frame, (cx + 74, int(250 * s)), (cx + 86, int(322 * s)), (34, 32, 36), -1)
        cv2.rectangle(mask, (cx - 86, int(250 * s)), (cx - 74, int(322 * s)), 255, -1)
        cv2.rectangle(mask, (cx + 74, int(250 * s)), (cx + 86, int(322 * s)), 255, -1)
        # face: eyes, brows, nose, mouth
        for dx in (-34, 34):
            ellipse((cx + dx * s, 300 * s), (17 * s, 8 * s), 0, (238, 240, 240), 255)
            ellipse((cx + dx * s - 2 * s, 300 * s), (7 * s, 7 * s), 0, (40, 38, 42), 255)
            cv2.line(frame, (int(cx + (dx - 20) * s), int(282 * s)), (int(cx + (dx + 20) * s), int(278 * s)), (30, 30, 34), max(2, int(4 * s)), cv2.LINE_AA)
            cv2.line(mask, (int(cx + (dx - 20) * s), int(282 * s)), (int(cx + (dx + 20) * s), int(278 * s)), 255, max(2, int(4 * s)), cv2.LINE_AA)
        cv2.ellipse(frame, (int(cx), int(round(338 * s))), (int(round(10 * s)), int(round(6 * s))), 0, 20, 160, (120, 140, 176), max(2, int(3 * s)), cv2.LINE_AA)
        cv2.ellipse(frame, (int(cx), int(round(372 * s))), (int(round(25 * s)), int(round(8 * s))), 0, 0, 180, (90, 90, 120), max(2, int(4 * s)), cv2.LINE_AA)
        # beard
        ellipse((cx, 356 * s), (60 * s, 36 * s), 0, (44, 40, 44), 255)
        # re-draw mouth over beard
        cv2.ellipse(frame, (int(cx), int(round(368 * s))), (int(round(24 * s)), int(round(7 * s))), 0, 0, 180, (120, 130, 170), max(2, int(3 * s)), cv2.LINE_AA)

        # hands: move together at chest as seal_amount rises
        seal = self.seal_amount(t)
        left = (cx - 150 * s + 150 * s * seal, 610 * s - 96 * s * seal)
        right = (cx + 150 * s - 150 * s * seal, 610 * s - 96 * s * seal)
        tilt = int(10 * seal)
        ellipse((left[0] + 6 * s, left[1]), (30 * s, 74 * s), tilt, (160, 184, 216), 255)
        ellipse((right[0] - 6 * s, right[1]), (30 * s, 74 * s), -tilt, (160, 184, 216), 255)
        # sleeve cuffs
        ellipse((left[0] - 16 * s, left[1] + 74 * s), (36 * s, 30 * s), 0, (34, 32, 38), 255)
        ellipse((right[0] + 16 * s, right[1] + 74 * s), (36 * s, 30 * s), 0, (34, 32, 38), 255)

        # feather the mask like the segmenter output
        m = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (0, 0), 3.0 * s)
        return m

    def frame(self, t: float) -> np.ndarray:
        frame = self._plate.copy()
        self._draw_person(frame, t)
        return frame


class DemoSource:
    """Frame source mirroring the camera interface (read / close / poll_events)."""

    synthetic = True

    def __init__(self, width: int, height: int, fps: int = 30):
        self.scene = DemoScene(width, height, fps)
        self.w = width
        self.h = height
        self.fps = fps
        self.t = 0.0
        self._events: list[str] = []
        self._fired = [False] * len(self.scene.seal_windows)
        self.loop = True
        self.duration: float | None = None

    def plate(self) -> np.ndarray:
        return self.scene.plate()

    def read(self) -> tuple[bool, np.ndarray]:
        if self.duration is not None and self.t >= self.duration:
            return False, np.zeros((self.h, self.w, 3), np.uint8)
        for i, (start, _end) in enumerate(self.scene.seal_windows):
            if not self._fired[i] and self.t >= start + self.scene.hold:
                self._fired[i] = True
                self._events.append("toggle")
        if self.loop and all(self._fired) and self.t > self.scene.seal_windows[-1][1] + 2.5:
            self.t = 0.0
            self._fired = [False] * len(self.scene.seal_windows)
        frame = self.scene.frame(self.t)
        self.t += 1.0 / self.fps
        return True, frame

    def poll_events(self) -> list[str]:
        events, self._events = self._events, []
        return events

    def close(self) -> None:
        pass
