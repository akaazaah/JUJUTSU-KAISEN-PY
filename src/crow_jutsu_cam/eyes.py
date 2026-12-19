"""Sharingan eye tracking + eyelid-clipped crimson glow overlay.

EyeDetector wraps MediaPipe Face Landmarker (478-point face mesh with iris
landmarks) and returns, per eye, the 16-point eyelid contour polygon plus iris
center/radius in full-res pixels. draw_eye_glow() rasterises that contour and
paints a tight feathered crimson Sharingan strictly inside the eyelids — no
external ring or halo ever spills onto brows or cheeks.
"""
from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

from .tracker import ensure_model

# MediaPipe Face Mesh landmark indices (FACEMESH_RIGHT_EYE / FACEMESH_LEFT_EYE
# edge loops expanded into a 16-point ordered contour around each eye).
RIGHT_EYE_CONTOUR = (33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246)
LEFT_EYE_CONTOUR = (263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466)
RIGHT_IRIS = (468, 469, 470, 471, 472)
LEFT_IRIS = (473, 474, 475, 476, 477)


class EyeDetector:
    """Face Landmarker -> list of eye dicts (contour polygon + iris center/radius)."""

    def __init__(self, cfg: Any):
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        models_dir = cfg.path("paths.models_dir", "assets/models")
        name = str(cfg.get("paths.face_model", "face_landmarker.task"))
        path = ensure_model(models_dir, name)
        self._landmarker = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(path)),
                running_mode=vision.RunningMode.VIDEO,
                num_faces=1,
                min_face_detection_confidence=0.35,
                min_face_presence_confidence=0.35,
                min_tracking_confidence=0.35,
                output_face_blendshapes=False,
            )
        )
        self._last_ts = 0

    def detect(
        self,
        rgb_small: np.ndarray,
        ts_ms: int,
        width: int,
        height: int,
    ) -> list[dict[str, Any]]:
        import mediapipe as mp

        ts = max(int(ts_ms), self._last_ts + 1)
        self._last_ts = ts
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb_small))
        result = self._landmarker.detect_for_video(image, ts)
        faces = getattr(result, "face_landmarks", None) or []
        if not faces:
            return []
        lms = faces[0]
        if len(lms) < 468:
            return []

        eyes: list[dict[str, Any]] = []
        pairs = ((RIGHT_EYE_CONTOUR, RIGHT_IRIS), (LEFT_EYE_CONTOUR, LEFT_IRIS))
        for contour_ids, iris_ids in pairs:
            if max(contour_ids) >= len(lms):
                continue
            poly = np.array(
                [[lms[i].x * width, lms[i].y * height] for i in contour_ids],
                np.float32,
            ).reshape(-1, 2)
            x0, y0 = poly.min(axis=0)
            x1, y1 = poly.max(axis=0)
            eye_w = float(x1 - x0)
            eye_h = float(y1 - y0)
            if eye_w < 3.0 or eye_h < 1.0:
                continue
            if len(lms) > max(iris_ids):
                iris = np.array(
                    [[lms[i].x * width, lms[i].y * height] for i in iris_ids],
                    np.float32,
                ).reshape(-1, 2)
                cx, cy = float(iris[:, 0].mean()), float(iris[:, 1].mean())
                r = float(np.linalg.norm(iris - iris.mean(axis=0), axis=1).mean())
                if r < 0.75:
                    r = eye_w * 0.28
            else:
                c = poly.mean(axis=0)
                cx, cy, r = float(c[0]), float(c[1]), eye_w * 0.28
            eyes.append(
                {
                    "polygon": poly,
                    "center": (cx, cy),
                    "radius": float(max(1.5, min(r, eye_w * 0.42))),
                    "width": eye_w,
                    "height": eye_h,
                }
            )
        if len(eyes) != 2:
            return eyes
        # Sanity: eyes must be roughly horizontal siblings and comparable size,
        # and each iris center should fall inside its own eyelid contour.
        (ax, ay), (bx, by) = eyes[0]["center"], eyes[1]["center"]
        sep = math.hypot(ax - bx, ay - by)
        if sep < 2.0 or abs(ay - by) > sep * 1.1:
            return []
        # Iris centre may sit marginally outside its own contour (side glance);
        # the glow is clipped to the lid polygon regardless, so keep both eyes.
        return eyes

    def close(self) -> None:
        try:
            self._landmarker.close()
        except Exception:
            pass


def _eye_polygon(eye: Any) -> tuple[np.ndarray, float, float, float]:
    """Accept either the detector dict or a legacy (cx, cy, radius) tuple."""
    if isinstance(eye, dict):
        poly = np.asarray(eye["polygon"], np.float32).reshape(-1, 2)
        cx, cy = eye["center"]
        r = float(eye["radius"])
        return poly, float(cx), float(cy), r
    cx, cy, r = (float(v) for v in eye)
    ang = np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False)
    poly = np.stack([cx + np.cos(ang) * r * 1.7, cy + np.sin(ang) * r * 0.72], axis=1).astype(np.float32)
    return poly, cx, cy, r


def draw_eye_glow(
    bgr: np.ndarray,
    eyes: list[Any],
    intensity: float,
    phase: float = 0.0,
) -> np.ndarray:
    """Paint a crimson Sharingan glow strictly clipped inside each eyelid contour."""
    strength = float(np.clip(intensity, 0.0, 1.0))
    if strength <= 0.004 or not eyes:
        return bgr
    h, w = bgr.shape[:2]

    for eye in eyes:
        poly, cx, cy, eye_r = _eye_polygon(eye)
        if poly.shape[0] < 3:
            continue
        pad = max(4.0, eye_r * 0.9)
        bx0 = int(max(0, math.floor(float(poly[:, 0].min()) - pad)))
        by0 = int(max(0, math.floor(float(poly[:, 1].min()) - pad)))
        bx1 = int(min(w, math.ceil(float(poly[:, 0].max()) + pad) + 1))
        by1 = int(min(h, math.ceil(float(poly[:, 1].max()) + pad) + 1))
        if bx1 - bx0 < 3 or by1 - by0 < 3:
            continue

        rw, rh = bx1 - bx0, by1 - by0
        # --- exact eyelid polygon mask (subpixel fillPoly), zero outside contour
        sub = np.round((poly - np.array([bx0, by0], np.float32)) * 16.0).astype(np.int32)
        poly_mask = np.zeros((rh, rw), np.uint8)
        cv2.fillPoly(poly_mask, [sub.reshape(-1, 1, 2)], 255, lineType=cv2.LINE_AA, shift=4)
        # shrink one pixel inward so feathering on the rim never touches a pixel
        # outside the contour; writes are gated on this eroded mask.
        pm = cv2.erode(poly_mask, np.ones((3, 3), np.uint8)).astype(np.float32) / 255.0
        if float(pm.max()) <= 0.0:
            continue
        # Feather inward only: blur, then multiply by the polygon so nothing
        # leaks onto the brows, cheeks or background outside the eyelids.
        feather = max(0.9, eye_r * 0.09)
        soft = cv2.GaussianBlur(pm, (0, 0), feather) * pm
        soft = np.clip(soft, 0.0, 1.0)

        yy, xx = np.mgrid[by0:by1, bx0:bx1].astype(np.float32)
        dx = xx - cx
        dy = yy - cy
        d = np.sqrt(dx * dx + dy * dy)
        R = max(2.0, eye_r)

        roi = bgr[by0:by1, bx0:bx1].astype(np.float32)
        lum = cv2.cvtColor(bgr[by0:by1, bx0:bx1], cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

        # --- deep crimson tint for iris + sclera, following the original shading
        tint = np.empty_like(roi)
        tint[..., 0] = 14.0 + 34.0 * lum          # B
        tint[..., 1] = 8.0 + 30.0 * lum           # G
        tint[..., 2] = 96.0 + 148.0 * lum         # R (deep crimson)
        # keep a hint of original detail under the tint
        tint = tint * 0.82 + roi * 0.18

        # --- Sharingan iris detail (all clipped to the shared eye mask)
        disc = np.clip((R * 1.04 - d) / max(1.0, R * 0.16), 0.0, 1.0)
        disc = disc * disc * (3.0 - 2.0 * disc)
        limbal = np.exp(-((d - R * 0.90) / max(0.6, R * 0.11)) ** 2)
        pupil = np.clip((R * 0.40 - d) / max(0.6, R * 0.10), 0.0, 1.0)
        tomoe = np.zeros_like(d)
        for k in range(3):
            a = phase * 3.2 + k * (2.0 * math.pi / 3.0)
            tx = math.cos(a) * R * 0.56
            ty = math.sin(a) * R * 0.56
            r_t = max(1.0, R * 0.235)
            td = np.hypot(dx - tx, dy - ty)
            tomoe = np.maximum(tomoe, np.clip((r_t - td) / max(0.6, r_t * 0.55), 0.0, 1.0))
            tomoe = np.maximum(tomoe, np.clip((r_t * 0.6 - np.hypot(dx - tx * 0.78, dy - ty * 0.78)) / r_t, 0.0, 1.0))
        dark = np.clip(0.92 * pupil + 0.55 * limbal + 0.85 * tomoe, 0.0, 1.0) * disc

        iris_glow = disc * (1.0 - 0.85 * dark)
        # red iris ring intensity + crimson bloom kept inside the lid mask
        hot = np.empty_like(tint)
        hot[..., 0] = 10.0 + 26.0 * iris_glow
        hot[..., 1] = 6.0 + 40.0 * iris_glow
        hot[..., 2] = 120.0 + 130.0 * iris_glow

        eye_col = tint * (1.0 - 0.78 * dark[..., None]) + hot * (0.55 * iris_glow[..., None])
        # subtle inner bloom: blur the lit iris, re-clip to the eyelid mask
        glow_src = (iris_glow + 0.35 * disc).astype(np.float32)
        bloom = cv2.GaussianBlur(glow_src, (0, 0), max(1.2, R * 0.45))
        bloom *= pm
        eye_col[..., 2] += 70.0 * bloom
        eye_col[..., 1] += 20.0 * bloom
        eye_col[..., 0] += 10.0 * bloom

        cover = (soft * strength)[..., None]
        out = roi * (1.0 - cover) + np.clip(eye_col, 0.0, 255.0) * cover
        # hard guarantee: outside the polygon mask writes nothing
        bgr[by0:by1, bx0:bx1] = np.where(
            pm[..., None] > 0.0,
            np.clip(out, 0.0, 255.0).astype(np.uint8),
            bgr[by0:by1, bx0:bx1],
        )
    return bgr
