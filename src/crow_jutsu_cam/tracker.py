"""MediaPipe Tasks person segmentation + hand-seal trigger.

Runs segmentation (Selfie Segmenter) and hand landmarks (Hand Landmarker) on a
background worker thread so the capture/composite loop never blocks on
inference. MediaPipe 1.x ships only the Tasks API, so both models are loaded
from assets/models/*.task|.tflite (auto-downloaded if missing).
"""
from __future__ import annotations

import threading
import time
import urllib.request
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

MODEL_URLS = {
    "hand_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
        "hand_landmarker/float16/1/hand_landmarker.task"
    ),
    "selfie_segmenter.tflite": (
        "https://storage.googleapis.com/mediapipe-models/image_segmenter/"
        "selfie_segmenter/float16/latest/selfie_segmenter.tflite"
    ),
    "face_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
        "face_landmarker/float16/1/face_landmarker.task"
    ),
}

# Landmark indices (MediaPipe Hands, 21 points per hand)
WRIST = 0
INDEX_MCP, INDEX_PIP, INDEX_TIP = 5, 6, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP = 9, 10, 12
RING_MCP, RING_PIP, RING_TIP = 13, 14, 16
PINKY_MCP, PINKY_TIP = 17, 20
PALM_IDS = (0, 5, 9, 13, 17)
TIP_IDS = (INDEX_TIP, MIDDLE_TIP, RING_TIP)
PIP_IDS = (INDEX_PIP, MIDDLE_PIP, RING_PIP)


def ensure_model(models_dir: Path, filename: str) -> Path:
    """Return path to a model file, downloading it once if absent."""
    path = models_dir / filename
    if path.exists() and path.stat().st_size > 1024:
        return path
    url = MODEL_URLS.get(filename)
    if url is None:
        raise FileNotFoundError(f"no download URL registered for {filename}")
    models_dir.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    try:
        with urllib.request.urlopen(url, timeout=60) as resp, tmp.open("wb") as fh:
            while True:
                chunk = resp.read(1 << 16)
                if not chunk:
                    break
                fh.write(chunk)
        tmp.replace(path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    return path


@dataclass
class TrackerSnapshot:
    mask: np.ndarray
    seal: bool = False
    seal_score: float = 0.0
    hands: int = 0
    hold_progress: float = 0.0
    person_ratio: float = 0.0
    infer_fps: float = 0.0
    backend: str = "none"
    last_error: str | None = None
    hand_points: list[np.ndarray] = field(default_factory=list)
    eyes: list[tuple[float, float, float]] = field(default_factory=list)


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(1e-6, edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


class SealDetector:
    """Geometry test for a two-handed prayer / jutsu seal in front of the chest.

    Works on landmark sequences with normalised .x/.y (0..1). All distances are
    expressed in multiples of the hand span (wrist -> middle MCP) so the test is
    invariant to how close the person stands to the camera.
    """

    def __init__(self, cfg: dict[str, Any]):
        self.max_palm_gap = float(cfg.get("max_palm_gap", 3.4))
        self.max_tip_gap = float(cfg.get("max_tip_gap", 2.6))
        self.max_height_gap = float(cfg.get("max_height_gap", 1.8))
        band = cfg.get("chest_band", [0.14, 0.94])
        center = cfg.get("center_band", [0.10, 0.90])
        self.y_min, self.y_max = float(band[0]), float(band[1])
        self.x_min, self.x_max = float(center[0]), float(center[1])

    @staticmethod
    def _metrics(landmarks: Any, width: int, height: int) -> dict[str, Any] | None:
        try:
            pts = np.array([[float(lm.x) * width, float(lm.y) * height] for lm in landmarks], np.float32)
        except Exception:
            return None
        if pts.shape != (21, 2):
            return None
        palm = pts[list(PALM_IDS)].mean(axis=0)
        span = float(np.linalg.norm(pts[WRIST] - pts[MIDDLE_MCP]))
        if span < 1e-3:
            return None
        tips = pts[list(TIP_IDS)]
        pips = pts[list(PIP_IDS)]
        # Fingers point up with tilt tolerance: the tip sits above its PIP
        # joint and the finger's upward component dominates its sideways drift
        # (allows up to ~65 deg of hand tilt without failing the seal).
        vec = tips - pips
        norms = np.maximum(np.linalg.norm(vec, axis=1), 1e-4)
        dy = pips[:, 1] - tips[:, 1]
        up = (dy > 0.35 * norms) & (dy > 0.02 * span)
        fingers_up = bool(int(up.sum()) >= 2)
        return {
            "pts": pts,
            "palm": palm,
            "span": span,
            "tips": tips,
            "fingers_up": fingers_up,
        }

    def evaluate(self, hands: list[Any], width: int, height: int) -> tuple[bool, float, list[np.ndarray]]:
        """hands: list of 21-landmark sequences. Returns (is_seal, score, drawn_pts)."""
        metrics = []
        for landmarks in hands[:2]:
            m = self._metrics(landmarks, width, height)
            if m is not None and m["span"] >= 0.012 * width:
                metrics.append(m)
        drawn = [m["pts"] for m in metrics]
        if len(metrics) < 2:
            return False, 0.0, drawn

        a, b = metrics[0], metrics[1]
        scale = max(a["span"], b["span"])
        palm_gap = float(np.linalg.norm(a["palm"] - b["palm"]))
        tip_gap = float(np.mean(np.linalg.norm(a["tips"] - b["tips"], axis=1)))
        height_gap = float(abs(a["palm"][1] - b["palm"][1]))

        both_up = a["fingers_up"] and b["fingers_up"]
        in_chest = all(
            self.y_min * height <= m["palm"][1] <= self.y_max * height
            and self.x_min * width <= m["palm"][0] <= self.x_max * width
            for m in metrics
        )

        # Continuous score for HUD feedback (1 = locked seal).
        s_palm = float(np.clip(1.0 - palm_gap / (self.max_palm_gap * scale), 0.0, 1.0))
        s_tip = float(np.clip(1.0 - tip_gap / (self.max_tip_gap * scale), 0.0, 1.0))
        s_height = float(np.clip(1.0 - height_gap / (self.max_height_gap * scale), 0.0, 1.0))
        score = 0.45 * s_palm + 0.35 * s_tip + 0.10 * s_height + 0.10 * (1.0 if both_up else 0.0)

        seal = (
            both_up
            and in_chest
            and palm_gap <= self.max_palm_gap * scale
            and tip_gap <= self.max_tip_gap * scale
            and height_gap <= self.max_height_gap * scale
        )
        return bool(seal), float(max(score, 0.98) if seal else min(score, 0.95)), drawn


class Tracker:
    """Background inference worker holding the latest mask + seal state."""

    def __init__(self, cfg: Any, width: int, height: int):
        self.cfg = cfg
        self.width = int(width)
        self.height = int(height)
        self.infer_w = int(cfg.get("inference.width", 640))
        self.infer_h = max(2, int(round(self.infer_w * self.height / self.width / 2)) * 2)
        self.mask_smoothing = float(cfg.get("inference.mask_smoothing", 0.68))
        self.mask_threshold = float(cfg.get("inference.mask_threshold", 0.48))
        self.mask_softness = float(cfg.get("inference.mask_softness", 0.12))
        self.feather_blur = float(cfg.get("inference.feather_blur", 3.0))
        self.hand_every_n = max(1, int(cfg.get("inference.hand_every_n", 1)))
        self.min_person_ratio = float(cfg.get("inference.min_person_ratio", 0.004))

        # Seal timing (from hand_seal config)
        hs = cfg.get("hand_seal", {})
        self.hold_seconds = float(hs.get("hold_seconds", 0.25))
        self.cooldown_seconds = float(hs.get("cooldown_seconds", 0.8))
        self.release_seconds = float(hs.get("release_seconds", 0.18))
        self.seal_detector = SealDetector(hs)
        self.seal_min_conf = float(hs.get("min_confidence", 0.25))

        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._plate: np.ndarray | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

        self._mask_pub = np.zeros((self.height, self.width), np.float32)
        self._mask_ema: np.ndarray | None = None
        self._snap = TrackerSnapshot(mask=self._mask_pub)
        self._events: deque[str] = deque()
        self._last_ts_ms = 0
        self._frame_counter = 0
        self._fps_ema = 0.0
        self._frame_time = 0.0

        # Seal state machine
        self._seal_since: float | None = None
        self._not_seal_since: float | None = None
        self._last_fire = -1e9
        self._fired = False

        self._segmenter = None
        self._landmarker = None
        self._eyes = None
        self._backend = "none"
        self._last_error: str | None = None
        self._init_models()

    # ------------------------------------------------------------------ models
    def _init_models(self) -> None:
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        models_dir = self.cfg.path("paths.models_dir", "assets/models")
        seg_name = str(self.cfg.get("paths.segment_model", "selfie_segmenter.tflite"))
        hand_name = str(self.cfg.get("paths.hand_model", "hand_landmarker.task"))

        backends = []
        try:
            seg_path = ensure_model(models_dir, seg_name)
            self._segmenter = vision.ImageSegmenter.create_from_options(
                vision.ImageSegmenterOptions(
                    base_options=mp_python.BaseOptions(model_asset_path=str(seg_path)),
                    running_mode=vision.RunningMode.VIDEO,
                    output_confidence_masks=True,
                    output_category_mask=False,
                )
            )
            backends.append("selfie_segmenter")
        except Exception as exc:  # pragma: no cover - depends on host models
            self._segmenter = None
            self._last_error = f"segmenter: {exc!r}"

        try:
            hand_path = ensure_model(models_dir, hand_name)
            self._landmarker = vision.HandLandmarker.create_from_options(
                vision.HandLandmarkerOptions(
                    base_options=mp_python.BaseOptions(model_asset_path=str(hand_path)),
                    running_mode=vision.RunningMode.VIDEO,
                    num_hands=2,
                    min_hand_detection_confidence=max(0.15, self.seal_min_conf),
                    min_hand_presence_confidence=max(0.15, self.seal_min_conf),
                    min_tracking_confidence=0.3,
                )
            )
            backends.append("hand_landmarker")
        except Exception as exc:  # pragma: no cover
            self._landmarker = None
            self._last_error = f"landmarker: {exc!r}"

        try:
            from .eyes import EyeDetector

            self._eyes = EyeDetector(self.cfg)
            backends.append("face_landmarker")
        except Exception as exc:  # pragma: no cover - model optional
            self._eyes = None
            self._last_error = f"eyes: {exc!r}"

        self._backend = "+".join(backends) if backends else "fallback-diff"

    # ------------------------------------------------------------------ public
    def set_plate(self, plate: np.ndarray | None) -> None:
        with self._lock:
            self._plate = None if plate is None else plate.copy()

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="crow-tracker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None

    def submit(self, frame_bgr: np.ndarray) -> None:
        with self._lock:
            self._frame = frame_bgr

    def snapshot(self) -> TrackerSnapshot:
        with self._lock:
            snap = self._snap
            snap.mask = self._mask_pub
            return snap

    def pop_events(self) -> list[str]:
        with self._lock:
            events = list(self._events)
            self._events.clear()
        return events

    # --------------------------------------------------------------- sync path
    def process_sync(self, frame_bgr: np.ndarray, now: float | None = None) -> TrackerSnapshot:
        """Synchronous inference for selftests and deterministic pipelines."""
        now = time.monotonic() if now is None else now
        self._process_frame(frame_bgr, now)
        return self.snapshot()

    # ---------------------------------------------------------------- workers
    def _loop(self) -> None:
        while not self._stop.is_set():
            with self._lock:
                frame = self._frame
                self._frame = None
            if frame is None:
                time.sleep(0.002)
                continue
            t0 = time.perf_counter()
            try:
                self._process_frame(frame, time.monotonic())
                dt = time.perf_counter() - t0
                self._frame_time = dt
                inst = 1.0 / max(dt, 1e-3)
                self._fps_ema = inst if self._fps_ema == 0.0 else 0.9 * self._fps_ema + 0.1 * inst
            except Exception as exc:  # pragma: no cover - runtime safety net
                self._last_error = repr(exc)
                time.sleep(0.05)

    def _process_frame(self, frame_bgr: np.ndarray, now: float) -> None:
        import mediapipe as mp

        if frame_bgr.shape[1] != self.width or frame_bgr.shape[0] != self.height:
            frame_bgr = cv2.resize(frame_bgr, (self.width, self.height), interpolation=cv2.INTER_AREA)

        small = cv2.resize(frame_bgr, (self.infer_w, self.infer_h), interpolation=cv2.INTER_AREA)
        rgb = np.ascontiguousarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        self._frame_counter += 1
        ts_ms = int(now * 1000.0)
        if ts_ms <= self._last_ts_ms:
            ts_ms = self._last_ts_ms + 1
        self._last_ts_ms = ts_ms

        # ---- segmentation
        mask = None
        if self._segmenter is not None:
            result = self._segmenter.segment_for_video(mp_image, ts_ms)
            if result.confidence_masks:
                raw = result.confidence_masks[0].numpy_view()
                mask = np.asarray(raw, np.float32).reshape(self.infer_h, self.infer_w)
        if mask is None:
            mask = self._fallback_mask(frame_bgr, small)

        mask = self._clean_and_smooth(mask, small)

        # ---- hands
        hands_found: list[Any] = []
        hand_points: list[np.ndarray] = []
        seal_now = False
        seal_score = 0.0
        if self._landmarker is not None and (self._frame_counter % self.hand_every_n == 0):
            hand_result = self._landmarker.detect_for_video(mp_image, ts_ms)
            hands_found = list(hand_result.hand_landmarks or [])
            if hands_found:
                ok, score, hand_points = self.seal_detector.evaluate(hands_found, self.width, self.height)
                # Geometry + low detector thresholds decide; handedness scores
                # are deliberately not gated (they mislabel mirrored/close hands).
                seal_now = bool(ok)
                seal_score = float(score)

        # ---- eyes (Sharingan glow targets)
        eyes: list[tuple[float, float, float]] = []
        if self._eyes is not None:
            try:
                eyes = self._eyes.detect(rgb, ts_ms, self.width, self.height)
            except Exception:
                eyes = []

        # ---- seal state machine (hold -> fire -> release/cooldown)
        hold_progress = 0.0
        if seal_now:
            self._not_seal_since = None
            if self._seal_since is None:
                self._seal_since = now
            held = now - self._seal_since
            hold_progress = float(np.clip(held / max(1e-3, self.hold_seconds), 0.0, 1.0))
            if (
                not self._fired
                and held >= self.hold_seconds
                and (now - self._last_fire) >= self.cooldown_seconds
            ):
                self._fired = True
                self._last_fire = now
                with self._lock:
                    self._events.append("toggle")
        else:
            self._seal_since = None
            hold_progress = 0.0
            if self._not_seal_since is None:
                self._not_seal_since = now
            if (now - self._not_seal_since) >= self.release_seconds:
                self._fired = False

        ratio = float(np.mean(self._mask_ema > 0.5)) if self._mask_ema is not None else 0.0

        with self._lock:
            snap = self._snap
            snap.mask = self._mask_pub
            snap.seal = seal_now
            snap.seal_score = seal_score
            snap.hands = len(hands_found)
            snap.hold_progress = hold_progress
            snap.person_ratio = ratio
            snap.infer_fps = self._fps_ema
            snap.backend = self._backend
            snap.last_error = self._last_error
            snap.hand_points = hand_points
            snap.eyes = eyes

    # ------------------------------------------------------------ mask helpers
    def _clean_and_smooth(self, mask: np.ndarray, small_bgr: np.ndarray | None = None) -> np.ndarray:
        thr = self.mask_threshold
        soft = max(1e-3, self.mask_softness)
        m = np.clip((mask - thr) / soft, 0.0, 1.0)

        # Plate gate: the segmenter occasionally hallucinates a phantom person
        # on an empty room. Where the live frame matches the captured clean
        # plate there cannot be a person, so zero the mask there.
        if small_bgr is not None:
            with self._lock:
                plate = self._plate
            if plate is not None and plate.shape[:2] == (self.height, self.width):
                small_plate = cv2.resize(plate, (self.infer_w, self.infer_h), interpolation=cv2.INTER_AREA)
                diff = cv2.cvtColor(cv2.absdiff(small_bgr, small_plate), cv2.COLOR_BGR2GRAY)
                gate = np.clip((diff.astype(np.float32) - 8.0) / 14.0, 0.0, 1.0)
                m *= gate

        m8 = (m * 255.0).astype(np.uint8)

        # Crisp S-curve so the silhouette edge is near-binary (no ghosting),
        # then close holes, drop speckle and dilate 1px to cover the rim.
        m = m * m * (3.0 - 2.0 * m)
        m8 = (m * 255.0).astype(np.uint8)
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        k_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        m8 = cv2.morphologyEx(m8, cv2.MORPH_CLOSE, k_close)
        m8 = cv2.morphologyEx(m8, cv2.MORPH_OPEN, k_open)
        m8 = cv2.dilate(m8, k_dilate, iterations=1)
        # Re-tighten the interior to full opacity after the S-curve.
        m8 = np.where(m8 > 96, 255, m8).astype(np.uint8)

        up = cv2.resize(m8, (self.width, self.height), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        if self.feather_blur > 0:
            up = cv2.GaussianBlur(up, (0, 0), self.feather_blur)

        if self._mask_ema is None:
            self._mask_ema = up
        else:
            a = self.mask_smoothing
            self._mask_ema = a * up + (1.0 - a) * self._mask_ema
            # Snap tiny residual haze to zero so invisible mode stays spotless.
            self._mask_ema[self._mask_ema < 0.02] = 0.0
        self._mask_pub = self._mask_ema.astype(np.float32)
        return mask

    def _fallback_mask(self, frame_bgr: np.ndarray, small_bgr: np.ndarray) -> np.ndarray:
        with self._lock:
            plate = self._plate
        if plate is None:
            return np.zeros((self.infer_h, self.infer_w), np.float32)
        small_plate = cv2.resize(plate, (self.infer_w, self.infer_h), interpolation=cv2.INTER_AREA)
        diff = cv2.absdiff(small_bgr, small_plate)
        gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
        m = (gray > 28).astype(np.float32)
        m = cv2.morphologyEx((m * 255).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        return (m.astype(np.float32) / 255.0)

    def close(self) -> None:
        self.stop()
        for obj in (self._segmenter, self._landmarker, self._eyes):
            try:
                if obj is not None:
                    obj.close()
            except Exception:
                pass
