"""Person composite, solid-black silhouette stage, crimson duotone flash, shake.

Stage primitives for the crow-jutsu transition (all OpenCV uint8 fast paths):
  compose()            live person over the clean plate at a given alpha
  solid_silhouette()   silhouette filled 100% pure black (0,0,0) on the plate
  red_flash_overlay()  crimson (255,0,0) / pure-black duotone flash
  overlay_premultiplied() premultiplied overlay layer (crow burst / feathers)
  apply_camera_shake() damped trauma camera shake
"""
from __future__ import annotations

import math

import cv2
import numpy as np


def _alpha3(alpha_u8: np.ndarray) -> np.ndarray:
    return cv2.merge([alpha_u8, alpha_u8, alpha_u8])


def compose(
    live_bgr: np.ndarray,
    base_bgr: np.ndarray | None,
    alpha: np.ndarray,
    solid: bool = False,
) -> np.ndarray:
    """Composite live person over the clean plate (uint8).

    solid=True is the VISIBLE fast path: returns the untouched live frame so
    there is zero clean-plate bleed-through / ghosting at silhouette edges.
    """
    if solid:
        return live_bgr.copy()
    base = live_bgr if base_bgr is None else base_bgr
    au8 = np.clip(alpha * 255.0, 0.0, 255.0).astype(np.uint8)
    a3 = _alpha3(au8)
    inv3 = cv2.bitwise_not(a3)
    return cv2.add(
        cv2.multiply(base, inv3, scale=1.0 / 255.0),
        cv2.multiply(live_bgr, a3, scale=1.0 / 255.0),
    )


def _fill_pinholes(binary: np.ndarray, max_area: int) -> np.ndarray:
    """Fill enclosed background holes smaller than max_area (segmenter pinholes)."""
    inv = (binary == 0).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    if n <= 2:
        return binary
    border = set(labels[0, :].tolist()) | set(labels[-1, :].tolist()) \
        | set(labels[:, 0].tolist()) | set(labels[:, -1].tolist())
    out = binary.copy()
    for i in range(1, n):
        if i in border:
            continue
        if int(stats[i, cv2.CC_STAT_AREA]) <= max_area:
            out[labels == i] = 1
    return out


def solid_silhouette(
    base_bgr: np.ndarray,
    mask: np.ndarray,
    feather: float = 0.9,
) -> np.ndarray:
    """Fill the segmented silhouette with pure black (0,0,0) over the clean plate.

    The mask is thresholded at 0.5, interior pinholes are closed so the stage is
    a solid shape, and only the outer rim is anti-aliased. Interior pixels are
    exactly (0,0,0); everything outside the silhouette is the untouched plate.
    """
    if mask is None:
        return base_bgr.copy()
    m = mask.astype(np.float32, copy=False)
    binary = (m > 0.5).astype(np.uint8)
    h, w = binary.shape[:2]
    binary = _fill_pinholes(binary, max_area=int(0.02 * h * w))
    alpha = binary.astype(np.float32)
    if feather > 0.0:
        alpha = np.clip(cv2.GaussianBlur(alpha, (0, 0), feather), 0.0, 1.0)
    # rint (not truncation) so a 0.9999999 blurred interior still maps to 255,
    # keeping every interior pixel exactly (0,0,0) after the multiply.
    keep = (255.0 - np.rint(alpha * 255.0)).clip(0.0, 255.0).astype(np.uint8)
    return cv2.multiply(base_bgr, _alpha3(keep), scale=1.0 / 255.0)


def overlay_premultiplied(
    bgr: np.ndarray,
    premult_bgr_u8: np.ndarray,
    alpha_u8: np.ndarray,
) -> np.ndarray:
    """Composite a premultiplied layer over a BGR frame."""
    if alpha_u8 is None or int(alpha_u8.max()) == 0:
        return bgr
    inv3 = cv2.bitwise_not(_alpha3(alpha_u8))
    return cv2.add(cv2.multiply(bgr, inv3, scale=1.0 / 255.0), premult_bgr_u8)


def red_flash_overlay(
    bgr: np.ndarray,
    strength: float,
) -> np.ndarray:
    """Tsukuyomi flash: crimson (255,0,0) / pure-black duotone.

    Shadows crush to exact black, highlights burn to exact crimson, midtones
    ramp between the two. strength=1 gives the full two-tone flash; strength=0
    returns the frame untouched.
    """
    s = float(np.clip(strength, 0.0, 1.0))
    if s <= 0.004:
        return bgr
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    red_w = np.clip((g - 0.22) / 0.28, 0.0, 1.0)
    red_w = red_w * red_w * (3.0 - 2.0 * red_w)
    # BGR order: pure crimson = (0, 0, 255), pure black = (0, 0, 0)
    tint = np.empty_like(bgr, np.float32)
    tint[..., 0] = 0.0
    tint[..., 1] = 0.0
    tint[..., 2] = 255.0 * red_w
    out = bgr.astype(np.float32) * (1.0 - s) + tint * s
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def apply_camera_shake(
    bgr: np.ndarray,
    time_s: float,
    trauma: float,
    amplitude_px: float = 9.0,
    rotation_deg: float = 0.35,
) -> np.ndarray:
    """Damped trauma-based camera shake: layered sines for translation + roll.

    trauma is 0..1; actual displacement scales with trauma^2 (standard trauma
    curve) so it snaps in at full strength and eases out smoothly.
    """
    tr = float(np.clip(trauma, 0.0, 1.0))
    if tr <= 0.004:
        return bgr
    t = tr * tr
    dx = t * amplitude_px * (
        math.sin(time_s * 61.0) + 0.5 * math.sin(time_s * 97.0 + 1.7) + 0.25 * math.sin(time_s * 143.0 + 0.3)
    ) / 1.75
    dy = t * amplitude_px * (
        math.sin(time_s * 57.0 + 0.9) + 0.5 * math.sin(time_s * 89.0 + 2.4) + 0.25 * math.sin(time_s * 131.0 + 1.1)
    ) / 1.75
    ang = t * rotation_deg * (
        math.sin(time_s * 47.0 + 0.5) + 0.4 * math.sin(time_s * 83.0 + 2.0)
    ) / 1.4
    h, w = bgr.shape[:2]
    mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), ang, 1.0)
    mat[0, 2] += dx
    mat[1, 2] += dy
    return cv2.warpAffine(
        bgr,
        mat,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
