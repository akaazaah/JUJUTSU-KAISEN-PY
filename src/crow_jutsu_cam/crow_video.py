"""Chroma-keyed crow dispersion video -> cached alpha sprite sequence.

The source clip (assets/crow_dispersion_clean.mp4) is a 1280x720 green-screen
crow/smoke dispersion with sound FX. At load time every frame of the active
burst segment is decoded, keyed against the green plate with a colour-distance
matte plus green-spill suppression, and cropped to the union bounding box of
the burst. At runtime the sequence is sampled by normalised progress (0..1
forward for disappear, 1..0 for reappear) and alpha-composited over the clean
plate, centred on the segmented user's torso.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

# Excess-green thresholds (G - max(R,B)). The plate sits at ~+138, crow bodies
# and smoke sit at ~0..+10, so the ramp in between is a clean matte.
DEFAULT_KEY_LO = 34.0
DEFAULT_KEY_HI = 106.0


def chroma_key(bgr: np.ndarray, lo: float = DEFAULT_KEY_LO, hi: float = DEFAULT_KEY_HI) -> tuple[np.ndarray, np.ndarray]:
    """Return (despilled BGR uint8, alpha uint8) for one green-screen frame."""
    f = bgr.astype(np.float32)
    b, g, r = f[..., 0], f[..., 1], f[..., 2]
    excess = g - np.maximum(b, r)
    alpha = np.clip((hi - excess) / max(1e-3, hi - lo), 0.0, 1.0)
    alpha = alpha * alpha * (3.0 - 2.0 * alpha)

    # Green spill suppression: clamp the green channel to the red/blue envelope
    # so semi-transparent edges never carry a lime fringe onto the composite.
    envelope = (r + b) * 0.5
    out = f.copy()
    out[..., 1] = np.minimum(g, envelope * 1.06 + 2.0)
    # Clear residual green in near-transparent pixels so resize filtering does
    # not bleed plate colour into the sprite edge.
    out = np.where(alpha[..., None] < 0.02, 0.0, out)
    return np.clip(out, 0.0, 255.0).astype(np.uint8), (alpha * 255.0).astype(np.uint8)


def _smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / max(1e-6, e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


class CrowBurstSequence:
    """Keyed burst frames cropped to the union alpha bounding box."""

    def __init__(
        self,
        frames: list[np.ndarray],
        alphas: list[np.ndarray],
        *,
        source_fps: float,
        source_path: str,
        segment: tuple[int, int],
    ):
        self.frames = frames
        self.alphas = alphas
        self.source_fps = float(source_fps)
        self.source_path = source_path
        self.segment = segment
        self.height, self.width = frames[0].shape[:2]

    @property
    def n_frames(self) -> int:
        return len(self.frames)

    @property
    def duration(self) -> float:
        return self.n_frames / max(1.0, self.source_fps)

    def frame_index(self, progress: float) -> int:
        p = float(np.clip(progress, 0.0, 1.0))
        return int(round(p * (self.n_frames - 1)))

    def sample(self, progress: float) -> tuple[np.ndarray, np.ndarray]:
        i = self.frame_index(progress)
        return self.frames[i], self.alphas[i]

    def draw(
        self,
        base: np.ndarray,
        progress: float,
        center: tuple[float, float],
        size: tuple[int, int],
    ) -> np.ndarray:
        """Alpha-blend the burst frame at `progress` over `base` (in place, returned)."""
        spr, spr_a = self.sample(progress)
        tw = max(2, int(round(size[0])))
        th = max(2, int(round(size[1])))
        if (tw, th) != (spr.shape[1], spr.shape[0]):
            spr = cv2.resize(spr, (tw, th), interpolation=cv2.INTER_LINEAR)
            spr_a = cv2.resize(spr_a, (tw, th), interpolation=cv2.INTER_LINEAR)

        bh, bw = base.shape[:2]
        x0 = int(round(center[0] - tw * 0.5))
        y0 = int(round(center[1] - th * 0.5))
        x1, y1 = x0 + tw, y0 + th
        sx0, sy0 = max(0, -x0), max(0, -y0)
        sx1, sy1 = tw - max(0, x1 - bw), th - max(0, y1 - bh)
        dx0, dy0 = max(0, x0), max(0, y0)
        dx1, dy1 = min(bw, x1), min(bh, y1)
        if dx1 <= dx0 or dy1 <= dy0 or sx1 <= sx0 or sy1 <= sy0:
            return base

        spr = spr[sy0:sy1, sx0:sx1]
        a = spr_a[sy0:sy1, sx0:sx1].astype(np.float32) * (1.0 / 255.0)
        if float(a.max()) <= 0.002:
            return base
        a3 = a[..., None]
        roi = base[dy0:dy1, dx0:dx1].astype(np.float32)
        base[dy0:dy1, dx0:dx1] = np.clip(
            roi * (1.0 - a3) + spr.astype(np.float32) * a3, 0.0, 255.0
        ).astype(np.uint8)
        return base


def _active_segment(frames: list[np.ndarray], min_non_green: float = 0.04) -> tuple[int, int]:
    """Locate the burst inside the clip: first..last frame with non-green content."""
    fracs = []
    for f in frames:
        b, g, r = f[..., 0].astype(np.float32), f[..., 1].astype(np.float32), f[..., 2].astype(np.float32)
        excess = g - np.maximum(b, r)
        fracs.append(float(np.mean(excess < 70.0)))
    active = [i for i, v in enumerate(fracs) if v > min_non_green]
    if not active:
        return 0, len(frames) - 1
    lo = max(0, active[0] - 1)
    hi = min(len(frames) - 1, active[-1] + 1)
    return lo, hi


def load_crow_burst(
    path: Path | str,
    *,
    key_lo: float = DEFAULT_KEY_LO,
    key_hi: float = DEFAULT_KEY_HI,
    segment: tuple[int, int] | None = None,
) -> CrowBurstSequence | None:
    """Decode + key the burst segment. Returns None if the clip is unusable."""
    p = Path(path)
    if not p.exists():
        return None
    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        return None
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    raw: list[np.ndarray] = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            raw.append(frame)
    finally:
        cap.release()
    if not raw:
        return None
    if fps <= 0.0:
        fps = 12.0

    seg = segment if segment is not None else _active_segment(raw)
    lo, hi = max(0, int(seg[0])), min(len(raw) - 1, int(seg[1]))
    if hi <= lo:
        lo, hi = 0, len(raw) - 1

    # The source clip's smoke runs off the frame borders, so a raw crop leaves
    # hard rectangular cut-offs. Feather the last few percent of the frame edge
    # to zero so the burst dissolves into the plate instead.
    h, w = raw[0].shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    edge_x = np.clip(np.minimum(xx, w - 1 - xx) / max(1.0, 0.07 * w), 0.0, 1.0)
    edge_y = np.clip(np.minimum(yy, h - 1 - yy) / max(1.0, 0.07 * h), 0.0, 1.0)
    window = np.minimum(edge_x, edge_y)
    window = (window * window * (3.0 - 2.0 * window)).astype(np.float32)

    keyed: list[tuple[np.ndarray, np.ndarray]] = []
    union = None
    for i in range(lo, hi + 1):
        rgb, a = chroma_key(raw[i], key_lo, key_hi)
        ys, xs = np.nonzero(a > 14)
        if len(xs) > 32:
            box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
            if union is None:
                union = list(box)
            else:
                union[0] = min(union[0], box[0])
                union[1] = min(union[1], box[1])
                union[2] = max(union[2], box[2])
                union[3] = max(union[3], box[3])
        a = (a.astype(np.float32) * window).astype(np.uint8)
        keyed.append((rgb, a))

    if union is None:
        union = [0, 0, w, h]
    pad = int(round(0.015 * max(union[2] - union[0], union[3] - union[1])))
    x0 = max(0, union[0] - pad)
    y0 = max(1, union[1] - pad)
    x1 = min(w, union[2] + pad)
    y1 = min(h, union[3] + pad)

    frames = [np.ascontiguousarray(rgb[y0:y1, x0:x1]) for rgb, _ in keyed]
    alphas = [np.ascontiguousarray(a[y0:y1, x0:x1]) for _, a in keyed]
    return CrowBurstSequence(
        frames,
        alphas,
        source_fps=fps,
        source_path=str(p),
        segment=(lo, hi),
    )


def load_crow_burst_from_config(cfg: Any) -> CrowBurstSequence | None:
    """Config-driven loader; returns None when the clip is missing or disabled."""
    if not bool(cfg.get("transition.crow_video", True)):
        return None
    try:
        rel = str(cfg.get("paths.crow_video", "assets/crow_dispersion_clean.mp4"))
        path = cfg.path("paths.crow_video", rel)
    except Exception:
        return None
    s = cfg.get("transition.crow_segment", None)
    segment = (int(s[0]), int(s[1])) if isinstance(s, (list, tuple)) and len(s) == 2 else None
    try:
        return load_crow_burst(
            path,
            key_lo=float(cfg.get("transition.crow_key_lo", DEFAULT_KEY_LO)),
            key_hi=float(cfg.get("transition.crow_key_hi", DEFAULT_KEY_HI)),
            segment=segment,
        )
    except Exception:
        return None


def burst_target(
    mask: np.ndarray | None,
    width: int,
    height: int,
    seq: CrowBurstSequence,
    scale: float = 1.8,
    offset_y: float = 0.0,
) -> tuple[tuple[float, float], tuple[int, int]]:
    """Centre + pixel size for the burst from the user's silhouette bounding box.

    The burst is anchored on the torso (46% down the silhouette bbox) and sized
    relative to the silhouette width, keeping the clip's aspect ratio.
    """
    if mask is not None:
        m = mask > 0.5
    else:
        m = None
    if m is not None and bool(np.any(m)):
        ys, xs = np.nonzero(m)
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        bw, bh = float(x1 - x0), float(y1 - y0)
        cx = (x0 + x1) * 0.5
        cy = y0 + bh * 0.46
    else:
        bw = float(width) * 0.42
        bh = float(height) * 0.75
        cx = width * 0.5
        cy = height * 0.55
    cy += offset_y * bh
    target_w = max(64.0, bw * float(scale))
    target_h = max(2.0, target_w * seq.height / max(1, seq.width))
    return (float(cx), float(cy)), (int(round(target_w)), int(round(target_h)))
