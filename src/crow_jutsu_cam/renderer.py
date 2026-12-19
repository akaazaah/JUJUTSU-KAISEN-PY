"""Crow + ink-smoke particle renderer.

Backend: ModernGL (OpenGL 3.3, instanced sprites into an RGBA FBO) with a
pure-OpenCV software fallback when no GL context can be created. The particle
simulation is plain numpy; the backend only draws the current instance buffer.

Sprite kinds (also the draw order):
  0 smoke puff (soft dark ink cloud)
  1 ink droplet / streak
  2 detailed crow feather (curved vane, barbs, shaft, splits)
  3 crow silhouette (6-frame wing-beat atlas, depth-scaled + motion-blurred)
"""
from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .crow_mesh import load_or_build_crow_mesh

KIND_SMOKE, KIND_INK, KIND_FEATHER, KIND_CROW = 0, 1, 2, 3
KIND_NAMES = {0: "smoke", 1: "ink", 2: "feather", 3: "crow"}


# --------------------------------------------------------------------- textures
def _fbm(size: int, octaves: int, rng: np.random.Generator) -> np.ndarray:
    total = np.zeros((size, size), np.float32)
    norm = 0.0
    amp = 1.0
    for octave in range(octaves):
        res = max(4, int(size / (2 ** (octaves - 1 - octave))))
        grid = rng.random((res, res)).astype(np.float32)
        total += cv2.resize(grid, (size, size), interpolation=cv2.INTER_CUBIC) * amp
        norm += amp
        amp *= 0.55
    total /= norm
    return np.clip(total, 0.0, 1.0)


def _rgba(alpha: np.ndarray) -> Image.Image:
    a = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)
    white = np.full_like(a, 255)
    return Image.fromarray(np.dstack([white, white, white, a]), "RGBA")


def _radial(size: int) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    c = (size - 1) * 0.5
    r = np.sqrt((xx - c) ** 2 + (yy - c) ** 2) / (size * 0.5)
    return np.clip(1.0 - r, 0.0, 1.0)


def make_smoke_texture(size: int = 256, seed: int = 3) -> Image.Image:
    """Soft dark ink-smoke plume with billowing lobes and tendrils."""
    rng = np.random.default_rng(seed)
    fbm = _fbm(size, 6, rng)
    wisp = _fbm(size, 3, rng)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    c = (size - 1) * 0.5
    ang = np.arctan2(yy - c, xx - c)
    r = np.sqrt((xx - c) ** 2 + (yy - c) ** 2) / (size * 0.5)
    lobes = 0.5 + 0.5 * np.sin(ang * 3.0 + (wisp - 0.5) * 6.0)
    fall = np.clip(1.0 - r * (0.80 + 0.24 * lobes), 0.0, 1.0)
    a = np.clip(fall * 1.55 + (fbm - 0.5) * 1.20 + (wisp - 0.5) * 0.50 - 0.36, 0.0, 1.0)
    a = a * a * (3.0 - 2.0 * a)
    a *= np.clip(fall * 3.2, 0.0, 1.0)
    a = cv2.GaussianBlur(a, (0, 0), size * 0.010)
    return _rgba(a)


def make_ink_texture(size: int = 96, seed: int = 9) -> Image.Image:
    """Dense black ink blob / splash droplet."""
    rng = np.random.default_rng(seed)
    fbm = _fbm(size, 4, rng)
    fall = _radial(size)
    a = np.clip((fall ** 0.65 * 1.45 + (fbm - 0.5) * 1.05 - 0.50) * 5.0, 0.0, 1.0)
    a = a * a * (3.0 - 2.0 * a)
    a = cv2.GaussianBlur(a, (0, 0), size * 0.008)
    return _rgba(a)


def make_feather_texture(size: int = 128, ss: int = 4) -> Image.Image:
    """Detailed curved crow feather: asymmetric curved vane, barb texture, shaft, splits.

    All drawing coordinates are in [0, size] space and scaled once by `ss` at
    raster time (double-scaling the barbs was pushing them off-canvas).
    """
    S = size * ss
    img = Image.new("L", (S, S), 0)
    draw = ImageDraw.Draw(img)
    cx = size * 0.5
    top = size * 0.07
    bot = size * 0.88
    curve = size * 0.075

    def center(t: float) -> tuple[float, float]:
        return (cx + math.sin(math.pi * t) * curve, top + t * (bot - top))

    n = 72
    left_pts: list[tuple[float, float]] = []
    right_pts: list[tuple[float, float]] = []
    for i in range(n + 1):
        t = i / n
        px, py = center(t)
        # teardrop profile: thin quill, broad mid-vane, rounded tip
        prof = (math.sin(math.pi * min(1.0, 0.04 + t * 0.98)) ** 0.62) * (0.45 + 0.55 * min(1.0, t * 1.9)) * (1.0 - 0.25 * t)
        left_pts.append((px - prof * size * 0.115, py))
        right_pts.append((px + prof * size * 0.165, py))

    def sc(pts: list[tuple[float, float]]) -> list[tuple[float, float]]:
        return [(x * ss, y * ss) for x, y in pts]

    # bare quill stem below the vane
    qx, qy = center(0.0)
    draw.line(
        [((qx) * ss, (qy - size * 0.05) * ss), ((qx) * ss, (qy + size * 0.06) * ss)],
        fill=255, width=max(2, int(size * 0.022 * ss)),
    )
    draw.polygon(sc(left_pts) + sc(right_pts[::-1]), fill=255)

    # barb rows: soft translucent slits leaning toward the tip on both vanes
    for side, pts in ((-1, left_pts), (1, right_pts)):
        for k in range(6, n - 4, 3):
            t = k / n
            px, py = center(t)
            ex, ey = pts[k]
            sx = px + (ex - px) * 0.10
            sy = py + size * 0.008
            tx = px + (ex - px) * 0.97
            ty = ey + size * 0.010
            draw.line([(sx * ss, sy * ss), (tx * ss, ty * ss)], fill=118, width=max(1, int(size * 0.009 * ss)))

    # dark shaft (rachis) down the middle
    shaft = [center(i / 24) for i in range(25)]
    draw.line(sc(shaft), fill=70, width=max(1, int(size * 0.014 * ss)))

    # ragged vane splits cut from the outer edge toward the shaft
    for side, pts in ((-1, left_pts), (1, right_pts)):
        for t_cut, depth in ((0.28, 0.55), (0.50, 0.62), (0.72, 0.50)):
            k = int(t_cut * n)
            ex, ey = pts[k]
            px, py = center(t_cut)
            nx = px + (ex - px) * (1.0 - depth)
            ny = py + (ey - py) * (1.0 - depth) + size * 0.012
            dx = max(1.5, abs(ex - px) * 0.14)
            dy = size * 0.032
            draw.polygon(
                [((ex - dx) * ss, (ey - dy) * ss), ((ex + dx) * ss, (ey + dy) * ss), (nx * ss, ny * ss)],
                fill=0,
            )

    img = img.filter(ImageFilter.GaussianBlur(ss * 0.5)).resize((size, size), Image.LANCZOS)
    return _rgba(np.asarray(img, np.float32) / 255.0)


# Six-frame wing-beat cycle (degrees; positive = wings raised above the body).
CROW_WING_ANGLES = (64.0, 32.0, 0.0, -34.0, -62.0, -20.0)


def _draw_crow_frame(angle_deg: float, size: int = 256, ss: int = 4) -> Image.Image:
    """One wing-beat phase of a crow seen from behind/above, flying 'up'."""
    S = size * ss
    img = Image.new("L", (S, S), 0)
    draw = ImageDraw.Draw(img)

    def sc(pts: list[tuple[float, float]]) -> list[tuple[float, float]]:
        return [(x * ss, y * ss) for x, y in pts]

    def poly(pts: list[tuple[float, float]], fill: int = 255) -> None:
        draw.polygon(sc(pts), fill=fill)

    def ell(x0: float, y0: float, x1: float, y1: float, fill: int = 255) -> None:
        draw.ellipse([x0 * ss, y0 * ss, x1 * ss, y1 * ss], fill=fill)

    cx = 128.0
    # --- fanned tail (rectrices with gaps)
    poly([(cx - 15, 174), (cx - 38, 230), (cx - 29, 246), (cx - 12, 224), (cx, 252),
          (cx + 12, 224), (cx + 29, 246), (cx + 38, 230), (cx + 15, 174)])
    poly([(cx - 25, 204), (cx - 12, 205), (cx - 20, 242), (cx - 29, 240)], fill=0)
    poly([(cx + 25, 204), (cx + 12, 205), (cx + 20, 242), (cx + 29, 240)], fill=0)

    # --- wings (drawn before the body so the torso covers the roots)
    shoulder_y = 104.0
    length = 108.0
    chord = 60.0
    th = math.radians(angle_deg)
    for side in (-1, 1):
        sx = cx + side * 11.0
        ux, uy = side * math.cos(th), -math.sin(th)
        # chord perpendicular to the wing axis, pointing toward the trailing edge
        vx, vy = -uy, ux
        if vy < 0:
            vx, vy = -vx, -vy
        # raised wings are foreshortened when seen from behind/above
        span = length * (0.76 + 0.24 * abs(math.cos(th)))
        lead: list[tuple[float, float]] = []
        trail: list[tuple[float, float]] = []
        samples = 12
        for i in range(samples + 1):
            t = i / samples
            bx = sx + ux * span * t
            by = shoulder_y + uy * span * t
            w = chord * (0.20 + 0.80 * (math.sin(math.pi * min(1.0, t * 1.03)) ** 0.75)) * (1.0 - 0.44 * t)
            lead.append((bx - vx * w * 0.34, by - vy * w * 0.34))
            trail.append((bx + vx * w * 0.66, by + vy * w * 0.66))
        # wing arm
        poly(lead + trail[::-1])
        # spread primary feathers splayed from the outer trailing edge
        fingers = 5
        for k in range(fingers):
            t0 = 0.52 + 0.095 * k
            bx = sx + ux * span * t0
            by = shoulder_y + uy * span * t0
            w = chord * (0.20 + 0.80 * (math.sin(math.pi * min(1.0, t0 * 1.03)) ** 0.75)) * (1.0 - 0.44 * t0)
            # finger tip points outward along the span and backward along the chord
            tipx = bx + ux * span * (0.30 - 0.045 * k) + vx * w * (0.34 + 0.06 * k)
            tipy = by + uy * span * (0.30 - 0.045 * k) + vy * w * (0.34 + 0.06 * k)
            b0x = bx - ux * 7.0 + vx * w * 0.12
            b0y = by - uy * 7.0 + vy * w * 0.12
            b1x = bx + ux * 8.0 + vx * w * 0.46
            b1y = by + uy * 8.0 + vy * w * 0.46
            poly([(b0x, b0y), (b1x, b1y), (tipx, tipy)])
        # small alula / leading-edge tuft near the wrist
        wx = sx + ux * span * 0.42
        wy = shoulder_y + uy * span * 0.42
        poly([(wx, wy), (wx + ux * 20.0 - vx * 10.0, wy + uy * 20.0 - vy * 10.0),
              (wx + ux * 10.0 + vx * 6.0, wy + uy * 10.0 + vy * 6.0)])

    # --- torso, shoulders, neck, head, hooked beak
    ell(cx - 23, 90, cx + 23, 132)          # wing coverts
    ell(cx - 18, 86, cx + 18, 200)          # body
    ell(cx - 13, 62, cx + 13, 106)          # neck
    ell(cx - 11, 42, cx + 11, 76)           # head
    poly([(cx - 6, 54), (cx, 19), (cx + 6, 54)])           # beak
    poly([(cx - 4, 30), (cx + 4, 32), (cx + 3, 20)])       # hooked tip
    poly([(cx - 9, 48), (cx - 17, 54), (cx - 9, 58)])      # nape feathers
    poly([(cx + 9, 48), (cx + 17, 54), (cx + 9, 58)])
    ell(cx - 15, 172, cx + 15, 202)         # tail root

    img = img.filter(ImageFilter.GaussianBlur(ss * 0.6)).resize((size, size), Image.LANCZOS)
    return _rgba(np.asarray(img, np.float32) / 255.0)


def make_crow_atlas(size: int = 256) -> Image.Image:
    """Horizontal atlas of CROW_FRAMES wing-beat phases."""
    n = len(CROW_WING_ANGLES)
    atlas = Image.new("RGBA", (size * n, size), (255, 255, 255, 0))
    for i, angle in enumerate(CROW_WING_ANGLES):
        atlas.paste(_draw_crow_frame(angle, size), (i * size, 0))
    return atlas


# ------------------------------------------------------------------ particles
def _norm(v: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    n = np.linalg.norm(v, axis=1, keepdims=True)
    return v / np.maximum(n, eps)


def _smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / max(1e-6, e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def sample_mask_points(mask: np.ndarray, n: int, rng: np.random.Generator, width: int, height: int) -> np.ndarray:
    """Weighted random pixel samples inside the silhouette (falls back to center)."""
    if mask is None:
        return np.stack([np.full(n, width * 0.5), np.full(n, height * 0.5)], axis=1).astype(np.float32)
    m = np.clip(mask, 0.0, 1.0)
    ys, xs = np.nonzero(m > 0.35)
    if len(xs) < 20:
        cy, cx = height * 0.55, width * 0.5
        pts = np.stack([cx + rng.normal(0, width * 0.09, n), cy + rng.normal(0, height * 0.14, n)], 1)
        return pts.astype(np.float32)
    weights = m[ys, xs].astype(np.float64)
    weights /= weights.sum()
    pick = rng.choice(len(xs), size=n, p=weights)
    return np.stack([xs[pick], ys[pick]], axis=1).astype(np.float32)


def mask_centroid(mask: np.ndarray, width: int, height: int) -> np.ndarray:
    if mask is None:
        return np.array([width * 0.5, height * 0.55], np.float32)
    total = float(mask.sum())
    if total < 1e-3:
        return np.array([width * 0.5, height * 0.55], np.float32)
    ys, xs = np.nonzero(mask > 0.05)
    w = mask[ys, xs]
    return np.array([float((xs * w).sum() / total), float((ys * w).sum() / total)], np.float32)


class ParticleSystem:
    def __init__(self, capacity: int, width: int, height: int, seed: int = 7):
        self.cap = int(capacity)
        self.w = int(width)
        self.h = int(height)
        self.rng = np.random.default_rng(seed)
        n = self.cap
        self.pos = np.zeros((n, 2), np.float32)
        self.vel = np.zeros((n, 2), np.float32)
        self.tgt = np.zeros((n, 2), np.float32)
        self.size = np.zeros(n, np.float32)
        self.rot = np.zeros(n, np.float32)
        self.rotv = np.zeros(n, np.float32)
        self.age = np.full(n, 1e9, np.float32)
        self.life = np.ones(n, np.float32)
        self.kind = np.zeros(n, np.float32)
        self.stretch = np.ones(n, np.float32)
        self.shade = np.zeros(n, np.float32)
        self.alpha = np.zeros(n, np.float32)
        self.phase = np.zeros(n, np.float32)
        self.flap = np.zeros(n, np.float32)
        self.mode = np.zeros(n, np.float32)
        self.drag = np.zeros(n, np.float32)
        self.swirl = np.zeros(n, np.float32)
        self.speed = np.zeros(n, np.float32)
        self.depth = np.zeros(n, np.float32)   # signed depth-scale rate (crows)
        self.cursor = 0

    # ------------------------------------------------------------- allocation
    def _alloc(self, count: int) -> np.ndarray:
        count = min(count, self.cap)
        idx = (self.cursor + np.arange(count)) % self.cap
        self.cursor = (self.cursor + count) % self.cap
        return idx

    def _set_common(
        self,
        sl: np.ndarray,
        *,
        pos: np.ndarray,
        vel: np.ndarray,
        life: tuple[float, float],
        size: tuple[float, float],
        stretch: tuple[float, float],
        shade: tuple[float, float],
        alpha: tuple[float, float],
        kind: int,
        drag: float,
        swirl: tuple[float, float],
        rotv: tuple[float, float],
        mode: float,
        flap: tuple[float, float] = (0.0, 0.0),
        tgt: np.ndarray | None = None,
        speed: np.ndarray | None = None,
        rot: np.ndarray | None = None,
        depth_rng: tuple[float, float] = (0.0, 0.0),
    ) -> None:
        rng = self.rng
        n = len(sl)
        self.pos[sl] = pos
        self.vel[sl] = vel
        self.tgt[sl] = pos if tgt is None else tgt
        self.life[sl] = rng.uniform(life[0], life[1], n)
        self.age[sl] = 0.0
        self.size[sl] = rng.uniform(size[0], size[1], n)
        self.stretch[sl] = rng.uniform(stretch[0], stretch[1], n)
        self.shade[sl] = rng.uniform(shade[0], shade[1], n)
        self.alpha[sl] = rng.uniform(alpha[0], alpha[1], n)
        self.kind[sl] = float(kind)
        self.drag[sl] = drag
        self.swirl[sl] = rng.uniform(swirl[0], swirl[1], n)
        self.rotv[sl] = rng.uniform(rotv[0], rotv[1], n)
        self.mode[sl] = float(mode)
        self.flap[sl] = rng.uniform(flap[0], flap[1], n)
        self.phase[sl] = rng.random(n)
        self.rot[sl] = rng.uniform(-math.pi, math.pi, n) if rot is None else rot
        if speed is None:
            self.speed[sl] = np.linalg.norm(vel, axis=1)
        else:
            self.speed[sl] = speed
        if depth_rng[0] != 0.0 or depth_rng[1] != 0.0:
            self.depth[sl] = rng.uniform(depth_rng[0], depth_rng[1], n)
        else:
            self.depth[sl] = 0.0

    # --------------------------------------------------------------- emission
    def burst(self, mask: np.ndarray, counts: dict[str, int], power: float = 1.0) -> None:
        """VISIBLE -> INVISIBLE: ink burst outward from the silhouette."""
        scale = self.h / 720.0
        diag = math.hypot(self.w, self.h)
        rng = self.rng
        centroid = mask_centroid(mask, self.w, self.h)

        smoke_n = int(counts.get("smoke", 0))
        ink_n = int(counts.get("ink", 0))
        feather_n = int(counts.get("feathers", 0))
        crow_n = int(counts.get("crows", 0))

        # --- smoke
        if smoke_n:
            sl = self._alloc(smoke_n)
            n = len(sl)
            pts = sample_mask_points(mask, n, rng, self.w, self.h)
            pos = pts + rng.normal(0, 16 * scale, (n, 2)).astype(np.float32)
            jitter = rng.normal(0, 0.85, (n, 2)).astype(np.float32)
            dirn = _norm((pos - centroid) / max(1.0, self.h * 0.30) + jitter)
            speed = rng.uniform(95, 430, n) * scale * power
            self._set_common(
                sl, pos=pos, vel=dirn * speed[:, None], life=(0.85, 1.9),
                size=(84 * scale, 280 * scale), stretch=(1.0, 1.38), shade=(0.0, 0.12),
                alpha=(0.34, 0.72), kind=KIND_SMOKE, drag=1.5, swirl=(-190, 190),
                rotv=(-1.5, 1.5), mode=0.0,
            )

        # --- ink droplets
        if ink_n:
            sl = self._alloc(ink_n)
            n = len(sl)
            pts = sample_mask_points(mask, n, rng, self.w, self.h)
            jitter = rng.normal(0, 0.75, (n, 2)).astype(np.float32)
            dirn = _norm((pts - centroid) / max(1.0, self.h * 0.30) + jitter)
            speed = rng.uniform(360, 1100, n) * scale * power
            rot = np.arctan2(dirn[:, 1], dirn[:, 0]) - math.pi * 0.5
            self._set_common(
                sl, pos=pts, vel=dirn * speed[:, None], life=(0.45, 1.15),
                size=(16 * scale, 46 * scale), stretch=(1.8, 4.2), shade=(0.0, 0.03),
                alpha=(0.78, 1.0), kind=KIND_INK, drag=2.3, swirl=(-110, 110),
                rotv=(-4.5, 4.5), mode=0.0, rot=rot,
            )

        # --- feathers
        if feather_n:
            sl = self._alloc(feather_n)
            n = len(sl)
            pts = sample_mask_points(mask, n, rng, self.w, self.h)
            jitter = rng.normal(0, 0.95, (n, 2)).astype(np.float32)
            dirn = _norm((pts - centroid) / max(1.0, self.h * 0.28) + jitter)
            # rotate direction by a random tangent kick for swirl
            tang = np.stack([-dirn[:, 1], dirn[:, 0]], axis=1)
            kick = rng.normal(0, 0.55, n).astype(np.float32)
            dirn = _norm(dirn + tang * kick[:, None])
            speed = rng.uniform(220, 820, n) * scale * power
            self._set_common(
                sl, pos=pts, vel=dirn * speed[:, None], life=(1.35, 2.8),
                size=(22 * scale, 56 * scale), stretch=(1.25, 2.1), shade=(0.0, 0.05),
                alpha=(0.82, 1.0), kind=KIND_FEATHER, drag=0.8, swirl=(-200, 200),
                rotv=(-11.0, 11.0), mode=0.0,
            )

        # --- crows (big, depth-scaled: some fly at the camera, some away)
        if crow_n:
            sl = self._alloc(crow_n)
            n = len(sl)
            pts = sample_mask_points(mask, n, rng, self.w, self.h)
            jitter = rng.normal(0, 0.7, (n, 2)).astype(np.float32)
            dirn = _norm((pts - centroid) / max(1.0, self.h * 0.30) + jitter)
            speed = rng.uniform(300, 820, n) * scale * power
            vel = dirn * speed[:, None]
            rot = np.arctan2(vel[:, 1], vel[:, 0]) - math.pi * 0.5
            self._set_common(
                sl, pos=pts, vel=vel, life=(1.7, 3.1),
                size=(92 * scale, 236 * scale), stretch=(1.0, 1.45), shade=(0.0, 0.02),
                alpha=(0.90, 1.0), kind=KIND_CROW, drag=0.45, swirl=(-260, 260),
                rotv=(-1.3, 1.3), mode=0.0, flap=(10.0, 17.0), rot=rot,
                depth_rng=(-0.55, 1.15),
            )

    def converge(self, mask: np.ndarray, counts: dict[str, int], power: float = 1.0) -> None:
        """INVISIBLE -> VISIBLE: smoke, feathers and crows swirl in from off-screen."""
        scale = self.h / 720.0
        diag = math.hypot(self.w, self.h)
        rng = self.rng
        centroid = mask_centroid(mask, self.w, self.h)
        total = sum(int(counts.get(k, 0)) for k in ("smoke", "ink", "feathers", "crows"))
        if total <= 0:
            return

        def spawn_pack(kind: int, n: int, *, dist_rng, speed_rng, life_rng, size_rng, stretch_rng, alpha_rng, drag, swirl, rotv_rng, flap=(0.0, 0.0), depth_rng=(0.0, 0.0)):
            if n <= 0:
                return
            sl = self._alloc(n)
            n = len(sl)
            tgt = sample_mask_points(mask, n, rng, self.w, self.h)
            away = _norm((tgt - centroid) / max(1.0, self.h * 0.30) + rng.normal(0, 0.85, (n, 2)).astype(np.float32))
            dist = rng.uniform(dist_rng[0], dist_rng[1], n).astype(np.float32) * diag
            pos = tgt + away * dist[:, None]
            speed = rng.uniform(speed_rng[0], speed_rng[1], n).astype(np.float32) * scale * power
            life = np.clip(dist / np.maximum(speed, 1.0), life_rng[0], life_rng[1]) * rng.uniform(0.9, 1.2, n)
            if kind == KIND_CROW:
                rot = np.arctan2(tgt[:, 1] - pos[:, 1], tgt[:, 0] - pos[:, 0]) - math.pi * 0.5
            elif kind == KIND_INK:
                rot = np.arctan2(tgt[:, 1] - pos[:, 1], tgt[:, 0] - pos[:, 0]) - math.pi * 0.5
            else:
                rot = None
            self._set_common(
                sl, pos=pos, vel=_norm(tgt - pos) * speed[:, None], life=(1.0, 3.2),
                size=size_rng, stretch=stretch_rng, shade=(0.0, 0.08), alpha=alpha_rng,
                kind=kind, drag=drag, swirl=swirl, rotv=rotv_rng, mode=1.0,
                flap=flap, tgt=tgt, speed=speed, rot=rot, depth_rng=depth_rng,
            )
            self.life[sl] = life

        spawn_pack(KIND_SMOKE, int(counts.get("smoke", 0)),
                   dist_rng=(0.4, 1.0), speed_rng=(300, 720), life_rng=(0.75, 1.5),
                   size_rng=(84 * scale, 280 * scale), stretch_rng=(1.0, 1.38),
                   alpha_rng=(0.30, 0.65), drag=1.75, swirl=(-130, 130), rotv_rng=(-1.2, 1.2))
        spawn_pack(KIND_INK, int(counts.get("ink", 0)),
                   dist_rng=(0.4, 0.95), speed_rng=(650, 1350), life_rng=(0.5, 1.15),
                   size_rng=(14 * scale, 38 * scale), stretch_rng=(1.8, 3.8),
                   alpha_rng=(0.75, 1.0), drag=2.1, swirl=(-90, 90), rotv_rng=(-3.2, 3.2))
        spawn_pack(KIND_FEATHER, int(counts.get("feathers", 0)),
                   dist_rng=(0.5, 1.15), speed_rng=(420, 1020), life_rng=(0.9, 1.9),
                   size_rng=(22 * scale, 56 * scale), stretch_rng=(1.25, 2.1),
                   alpha_rng=(0.82, 1.0), drag=0.68, swirl=(-230, 230), rotv_rng=(-9.5, 9.5))
        spawn_pack(KIND_CROW, int(counts.get("crows", 0)),
                   dist_rng=(0.55, 1.15), speed_rng=(480, 1050), life_rng=(1.1, 2.2),
                   size_rng=(92 * scale, 248 * scale), stretch_rng=(1.0, 1.45),
                   alpha_rng=(0.90, 1.0), drag=0.42, swirl=(-270, 270), rotv_rng=(-1.1, 1.1),
                   flap=(10.0, 17.0), depth_rng=(0.18, 1.0))

    # ----------------------------------------------------------------- update
    def update(self, dt: float) -> None:
        dt = float(min(max(dt, 0.0), 0.05))
        if dt <= 0.0:
            return
        alive = self.age < self.life
        if not np.any(alive):
            return
        scale = self.h / 720.0
        self.age[alive] += dt

        # --- outward mode
        m0 = alive & (self.mode < 0.5)
        if np.any(m0):
            vel = self.vel[m0]
            kind = self.kind[m0]
            dirn = _norm(vel)
            perp = np.stack([-dirn[:, 1], dirn[:, 0]], axis=1)
            acc = perp * self.swirl[m0][:, None]
            buoy = np.where(kind == KIND_SMOKE, 60.0 * scale, np.where(kind == KIND_FEATHER, 26.0 * scale, 0.0))
            acc[:, 1] -= buoy
            vel = vel + acc * dt
            vel *= np.exp(-self.drag[m0] * dt)[:, None]
            self.vel[m0] = vel
            self.pos[m0] += vel * dt
            self.rot[m0] += self.rotv[m0] * dt
            self.phase[m0] += self.flap[m0] * dt

            # crows face their velocity
            cm = kind == KIND_CROW
            if np.any(cm):
                sub = np.nonzero(m0)[0][cm]
                v = self.vel[sub]
                target = np.arctan2(v[:, 1], v[:, 0]) - math.pi * 0.5
                delta = (target - self.rot[sub] + math.pi) % (2 * math.pi) - math.pi
                self.rot[sub] += delta * min(1.0, 7.0 * dt)

        # --- converge mode
        m1 = alive & (self.mode > 0.5)
        if np.any(m1):
            pos = self.pos[m1]
            tgt = self.tgt[m1]
            to = tgt - pos
            dist = np.linalg.norm(to, axis=1, keepdims=True)
            dirn = to / np.maximum(dist, 1e-4)
            speed = self.speed[m1]
            # ease the arrival: particles slow as they reach the silhouette
            ease = np.clip(dist / (self.h * 0.22), 0.18, 1.0)
            desired = dirn * (speed[:, None] * ease)
            vel = self.vel[m1]
            k = min(1.0, 6.5 * dt)
            vel = vel + (desired - vel) * k
            perp = np.stack([-dirn[:, 1], dirn[:, 0]], axis=1)
            swirl = self.swirl[m1] * np.clip(dist[:, 0] / (self.h * 0.35), 0.15, 1.0)
            vel = vel + perp * swirl[:, None] * dt
            self.vel[m1] = vel
            self.pos[m1] = pos + vel * dt
            self.rot[m1] += self.rotv[m1] * dt
            self.phase[m1] += self.flap[m1] * dt
            cm = self.kind[m1] == KIND_CROW
            if np.any(cm):
                sub = np.nonzero(m1)[0][cm]
                v = self.vel[sub]
                target = np.arctan2(v[:, 1], v[:, 0]) - math.pi * 0.5
                delta = (target - self.rot[sub] + math.pi) % (2 * math.pi) - math.pi
                self.rot[sub] += delta * min(1.0, 8.0 * dt)

    # ------------------------------------------------------------- instances
    def instances(self) -> np.ndarray:
        """Return (N, 9) float32: x, y, size, rot, alpha, kind, stretch, shade, frame.

        Crows get depth scaling over their lifetime (flying toward/away from
        the camera) and speed-driven motion-blur stretch along their heading.
        """
        alive = self.age < self.life
        if not np.any(alive):
            return np.zeros((0, 9), np.float32)
        t = np.clip(self.age / np.maximum(self.life, 1e-3), 0.0, 1.0)
        fade = _smoothstep(0.0, 0.08, t) * (1.0 - _smoothstep(0.64, 1.0, t))
        alpha = self.alpha * fade * alive
        vis = alpha > 0.004
        if not np.any(vis):
            return np.zeros((0, 9), np.float32)
        idx = np.nonzero(vis)[0]
        # Draw order: smoke behind -> ink -> feathers -> crows in front.
        order = np.lexsort((idx, self.kind[idx]))
        idx = idx[order]
        n = len(idx)
        t = t[idx]
        kind = self.kind[idx]

        size = self.size[idx].copy()
        stretch = self.stretch[idx].copy()
        alpha = alpha[idx].copy()

        speed_n = np.clip(self.speed[idx] / max(1.0, self.h * 2.6), 0.0, 1.0)
        crow = kind == KIND_CROW
        if np.any(crow):
            d = self.depth[idx][crow]
            converging = self.mode[idx][crow] > 0.5
            # outward: grow/shrink from t=0; converging: start depth-shifted and settle
            factor = np.where(converging, 1.0 + d * (1.0 - t[crow]), 1.0 + d * t[crow])
            size[crow] *= np.clip(factor, 0.38, 2.3)
            blur = speed_n[crow]
            stretch[crow] *= 1.0 + 0.85 * blur
            alpha[crow] *= 1.0 - 0.20 * blur
        feather = kind == KIND_FEATHER
        if np.any(feather):
            stretch[feather] *= 1.0 + 0.22 * speed_n[feather]

        out = np.empty((n, 9), np.float32)
        out[:, 0:2] = self.pos[idx]
        out[:, 2] = size
        out[:, 3] = self.rot[idx]
        out[:, 4] = alpha
        out[:, 5] = kind
        out[:, 6] = stretch
        out[:, 7] = self.shade[idx]
        n_frames = len(CROW_WING_ANGLES)
        out[:, 8] = np.floor(self.phase[idx] * n_frames) % n_frames
        return out

    # --------------------------------------------------------- 3D crow buffer
    def crow_instances(self, focal: float, samples: int = 3) -> np.ndarray:
        """Return (N, 10) float32 3D crow instances for the mesh shader.

        Columns: x, y, z(depth px, + away), size, yaw, pitch, bank, flap, alpha, shade.
        Fast crows are emitted `samples` times offset along their velocity for
        directional motion blur; depth drives perspective scaling (near = big).
        """
        alive = (self.age < self.life) & (self.kind == KIND_CROW)
        if not np.any(alive):
            return np.zeros((0, 10), np.float32)
        idx = np.nonzero(alive)[0]
        t = np.clip(self.age[idx] / np.maximum(self.life[idx], 1e-3), 0.0, 1.0)
        fade = _smoothstep(0.0, 0.07, t) * (1.0 - _smoothstep(0.70, 1.0, t))
        alpha = self.alpha[idx] * fade
        keep = alpha > 0.004
        idx = idx[keep]
        t, alpha = t[keep], alpha[keep]
        if len(idx) == 0:
            return np.zeros((0, 10), np.float32)

        vel = self.vel[idx]
        speed = np.linalg.norm(vel, axis=1)
        speed_n = np.clip(speed / max(1.0, self.h * 2.2), 0.0, 1.0)
        conv = self.mode[idx] > 0.5
        d = self.depth[idx]
        factor = np.where(conv, 1.0 + d * (1.0 - t), 1.0 + d * t)
        factor = np.clip(factor, 0.34, 2.35)
        # perspective scale f/(f+z) == factor  ->  z = f * (1/factor - 1)
        z = focal * (1.0 / factor - 1.0)
        size = self.size[idx]
        yaw = self.rot[idx]
        pitch = 0.18 + 0.22 * np.sin(self.age[idx] * 1.9 + self.phase[idx] * 0.9)
        bank = 0.42 * np.sin(self.age[idx] * 1.35 + self.phase[idx] * 0.6) + 0.10 * np.sign(self.swirl[idx])
        flap = np.sin(self.phase[idx])
        shade = self.shade[idx]
        dirn = vel / np.maximum(speed[:, None], 1e-4)
        blur = speed_n * size * 0.22

        n_s = max(1, int(samples))
        offs = np.linspace(-1.0, 1.0, n_s) if n_s > 1 else np.zeros(1, np.float32)
        a_each = 1.0 - np.power(np.clip(1.0 - alpha, 0.0, 1.0), 1.0 / n_s)
        chunks = []
        for o in offs:
            c = np.empty((len(idx), 10), np.float32)
            c[:, 0] = self.pos[idx, 0] + dirn[:, 0] * blur * o
            c[:, 1] = self.pos[idx, 1] + dirn[:, 1] * blur * o
            c[:, 2] = z
            c[:, 3] = size
            c[:, 4] = yaw
            c[:, 5] = pitch
            c[:, 6] = bank
            c[:, 7] = flap
            c[:, 8] = a_each
            c[:, 9] = shade
            chunks.append(c)
        out = np.concatenate(chunks, axis=0)
        order = np.argsort(-out[:, 2], kind="stable")  # far -> near
        return out[order]

    def clear(self) -> None:
        self.age[:] = 1e9


# ------------------------------------------------------------------ GL backend
VERT_SRC = """#version 330
uniform vec2 u_res;
in vec2 in_quad;
in float in_x;
in float in_y;
in float in_size;
in float in_rot;
in float in_alpha;
in float in_kind;
in float in_stretch;
in float in_shade;
in float in_frame;

out vec2 v_uv;
out float v_alpha;
out float v_kind;
out float v_shade;
out float v_frame;

void main() {
    float c = cos(in_rot);
    float s = sin(in_rot);
    vec2 local = in_quad * in_size * vec2(1.0, in_stretch);
    vec2 rotated = vec2(local.x * c - local.y * s, local.x * s + local.y * c);
    vec2 p = vec2(in_x, in_y) + rotated;
    gl_Position = vec4(p.x / u_res.x * 2.0 - 1.0, 1.0 - p.y / u_res.y * 2.0, 0.0, 1.0);
    v_uv = vec2(in_quad.x + 0.5, 1.0 - (in_quad.y + 0.5));
    v_alpha = in_alpha;
    v_kind = in_kind;
    v_shade = in_shade;
    v_frame = in_frame;
}
"""

FRAG_SRC = """#version 330
uniform sampler2D u_smoke;
uniform sampler2D u_ink;
uniform sampler2D u_feather;
uniform sampler2D u_crow;

in vec2 v_uv;
in float v_alpha;
in float v_kind;
in float v_shade;
in float v_frame;

out vec4 frag;

void main() {
    float a;
    if (v_kind < 0.5) {
        a = texture(u_smoke, v_uv).a;
    } else if (v_kind < 1.5) {
        a = texture(u_ink, v_uv).a;
    } else if (v_kind < 2.5) {
        a = texture(u_feather, v_uv).a;
    } else {
        vec2 uv = vec2((v_uv.x + v_frame) / 6.0, v_uv.y);
        a = texture(u_crow, uv).a;
    }
    a *= v_alpha;
    if (a <= 0.003) discard;
    frag = vec4(vec3(v_shade) * a, a);
}
"""


CROW_VERT_SRC = """#version 330
uniform vec2 u_res;
uniform float u_focal;
in vec3 in_pos;
in float in_side;
in float in_wing;
in float in_x;
in float in_y;
in float in_z;
in float in_size;
in float in_yaw;
in float in_pitch;
in float in_bank;
in float in_flap;
in float in_alpha;
in float in_shade;

out float v_alpha;
out float v_shade;
out vec3 v_npos;

void main() {
    vec3 p = in_pos;
    // articulated wing flap: rotate wing verts around the shoulder (y axis)
    if (abs(in_side) > 0.5) {
        float ang = -in_side * (in_flap * 1.08 - 0.10) * (0.28 + 0.72 * in_wing);
        float sx = in_side * 0.14;
        vec3 r = p - vec3(sx, 0.12, 0.0);
        float c = cos(ang), s = sin(ang);
        p = vec3(sx + r.x * c + r.z * s, p.y, -r.x * s + r.z * c);
        // screen-plane flap sweep: raised wings sweep toward the head (+y),
        // downstroke sweeps back toward the tail, so the beat reads from any angle
        p.y += in_wing * in_flap * 0.52;
        p.x *= 1.0 - 0.12 * abs(in_flap) * in_wing;
    }
    // bank around the body axis (model y)
    float cb = cos(in_bank), sb = sin(in_bank);
    p = vec3(p.x * cb + p.z * sb, p.y, -p.x * sb + p.z * cb);
    // model y-up -> screen y-down
    p.y = -p.y;
    // pitch about screen x
    float cp = cos(in_pitch), sp = sin(in_pitch);
    p = vec3(p.x, p.y * cp - p.z * sp, p.y * sp + p.z * cp);
    // yaw in the screen plane (align mesh +y with flight heading)
    float cy = cos(in_yaw), sy = sin(in_yaw);
    p = vec3(p.x * cy - p.y * sy, p.x * sy + p.y * cy, p.z);
    p *= in_size * 0.42;
    // perspective projection: crow depth in_z (+ away from camera)
    float persp = u_focal / max(0.25, u_focal + in_z);
    vec2 scr = vec2(in_x, in_y) + p.xy * persp;
    gl_Position = vec4(scr.x / u_res.x * 2.0 - 1.0, 1.0 - scr.y / u_res.y * 2.0, 0.0, 1.0);
    v_alpha = in_alpha;
    v_shade = in_shade;
    v_npos = p;
}
"""

CROW_FRAG_SRC = """#version 330
in float v_alpha;
in float v_shade;
in vec3 v_npos;
out vec4 frag;

void main() {
    vec3 n = normalize(cross(dFdx(v_npos), dFdy(v_npos)));
    float facing = abs(n.z);
    float light = 0.010 + 0.050 * facing + 0.012 * clamp(n.y * 0.5 + 0.5, 0.0, 1.0);
    float c = v_shade + light;
    float a = v_alpha;
    if (a <= 0.003) discard;
    frag = vec4(vec3(c) * a, a);
}
"""


class GLRenderer:
    backend = "moderngl"

    def __init__(self, width: int, height: int, particles: ParticleSystem, crow_model_path: str | None = None):
        self.width = int(width)
        self.height = int(height)
        self.particles = particles
        self.last_error: str | None = None

        import pygame
        import moderngl

        if not pygame.display.get_init():
            pygame.display.init()
        try:
            pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MAJOR_VERSION, 3)
            pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MINOR_VERSION, 3)
            pygame.display.gl_set_attribute(pygame.GL_CONTEXT_PROFILE_MASK, pygame.GL_CONTEXT_PROFILE_CORE)
        except Exception:
            pass
        self._surface = pygame.display.set_mode((64, 64), pygame.OPENGL | pygame.HIDDEN)
        self._moderngl = moderngl
        self.ctx = moderngl.create_context()
        ctx = self.ctx

        self.prog = ctx.program(vertex_shader=VERT_SRC, fragment_shader=FRAG_SRC)
        self.prog["u_res"].value = (float(self.width), float(self.height))

        quad = np.array([-0.5, -0.5, 0.5, -0.5, -0.5, 0.5, 0.5, 0.5], dtype="f4")
        self.quad_buf = ctx.buffer(quad.tobytes())
        self.inst_buf = ctx.buffer(reserve=self.particles.cap * 9 * 4, dynamic=True)
        self.vao = ctx.vertex_array(
            self.prog,
            [
                (self.quad_buf, "2f", "in_quad"),
                (
                    self.inst_buf,
                    "f f f f f f f f f/i",
                    "in_x", "in_y", "in_size", "in_rot", "in_alpha",
                    "in_kind", "in_stretch", "in_shade", "in_frame",
                ),
            ],
        )

        # ---- 3D crow mesh pipeline (articulated wings, per-instance 3D transform)
        self.crow_prog = ctx.program(vertex_shader=CROW_VERT_SRC, fragment_shader=CROW_FRAG_SRC)
        self.focal = float(self.height * 1.35)
        self.crow_prog["u_res"].value = (float(self.width), float(self.height))
        self.crow_prog["u_focal"].value = self.focal
        mesh = load_or_build_crow_mesh(crow_model_path)
        inter = np.empty((mesh.n_verts, 5), np.float32)
        inter[:, 0:3] = mesh.vertices
        inter[:, 3] = mesh.sides
        inter[:, 4] = mesh.wings
        self.crow_vbo = ctx.buffer(np.ascontiguousarray(inter).tobytes())
        self.crow_ibo = ctx.buffer(np.ascontiguousarray(mesh.faces.reshape(-1), dtype="i4").tobytes())
        self.crow_samples = 3
        self.crow_cap = max(512, self.particles.cap * self.crow_samples)
        self.crow_inst_buf = ctx.buffer(reserve=self.crow_cap * 10 * 4, dynamic=True)
        self.crow_vao = ctx.vertex_array(
            self.crow_prog,
            [
                (self.crow_vbo, "3f 1f 1f", "in_pos", "in_side", "in_wing"),
                (
                    self.crow_inst_buf,
                    "f f f f f f f f f f/i",
                    "in_x", "in_y", "in_z", "in_size", "in_yaw", "in_pitch",
                    "in_bank", "in_flap", "in_alpha", "in_shade",
                ),
            ],
            index_buffer=self.crow_ibo,
        )

        self.tex_smoke = ctx.texture((256, 256), 4, make_smoke_texture().tobytes())
        self.tex_ink = ctx.texture((96, 96), 4, make_ink_texture().tobytes())
        self.tex_feather = ctx.texture((128, 128), 4, make_feather_texture().tobytes())
        crow_atlas = make_crow_atlas()
        self.tex_crow = ctx.texture(crow_atlas.size, 4, crow_atlas.tobytes())
        for tex in (self.tex_smoke, self.tex_ink, self.tex_feather, self.tex_crow):
            tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            tex.repeat_x = False
            tex.repeat_y = False
        for tex in (self.tex_smoke, self.tex_ink, self.tex_feather):
            tex.build_mipmaps()
            tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        self.prog["u_smoke"].value = 0
        self.prog["u_ink"].value = 1
        self.prog["u_feather"].value = 2
        self.prog["u_crow"].value = 3

        self.fbo_tex = ctx.texture((self.width, self.height), 4)
        self.fbo_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.fbo = ctx.framebuffer(color_attachments=[self.fbo_tex])
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = (moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA)

    def update(self, dt: float) -> None:
        self.particles.update(dt)

    def render(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (premultiplied RGB uint8, alpha uint8) for the particle layer."""
        ctx = self.ctx
        self.fbo.use()
        ctx.viewport = (0, 0, self.width, self.height)
        ctx.clear(0.0, 0.0, 0.0, 0.0)
        inst = self.particles.instances()
        sprite = inst[inst[:, 5] < 2.5] if len(inst) else inst  # smoke/ink/feather only
        n = len(sprite)
        if n:
            self.inst_buf.write(np.ascontiguousarray(sprite, dtype="f4").tobytes())
            self.tex_smoke.use(0)
            self.tex_ink.use(1)
            self.tex_feather.use(2)
            self.tex_crow.use(3)
            self.vao.render(self._moderngl.TRIANGLE_STRIP, instances=n)

        crows = self.particles.crow_instances(self.focal, self.crow_samples)
        nc = min(len(crows), self.crow_cap)
        if nc:
            self.crow_inst_buf.write(np.ascontiguousarray(crows[:nc], dtype="f4").tobytes())
            self.crow_vao.render(self._moderngl.TRIANGLES, instances=nc)

        raw = self.fbo.read(components=4, dtype="f1")
        arr = np.frombuffer(raw, np.uint8).reshape(self.height, self.width, 4)[::-1]
        rgb = np.ascontiguousarray(arr[..., :3])  # premultiplied by alpha
        a = np.ascontiguousarray(arr[..., 3])
        return rgb, a

    def close(self) -> None:
        try:
            for obj in (self.vao, self.inst_buf, self.quad_buf, self.fbo, self.fbo_tex,
                        self.tex_smoke, self.tex_ink, self.tex_feather, self.tex_crow, self.prog,
                        self.crow_vao, self.crow_vbo, self.crow_ibo, self.crow_inst_buf, self.crow_prog):
                try:
                    obj.release()
                except Exception:
                    pass
            self.ctx.release()
        except Exception:
            pass


# ----------------------------------------------------------- software backend
class SoftwareRenderer:
    """OpenCV fallback: rotated ellipses/polygons, half-res, no GL required."""

    backend = "software"
    last_error: str | None = None

    def __init__(self, width: int, height: int, particles: ParticleSystem):
        self.width = width
        self.height = height
        self.particles = particles
        self.sf = 2
        self.sw = max(2, width // self.sf)
        self.sh = max(2, height // self.sf)
        self._cov = np.zeros((self.sh, self.sw), np.float32)
        self._shade = np.zeros((self.sh, self.sw), np.float32)

    def update(self, dt: float) -> None:
        self.particles.update(dt)

    def render(self) -> tuple[np.ndarray, np.ndarray]:
        self._cov[:] = 0.0
        self._shade[:] = 0.0
        inst = self.particles.instances()
        inv = 1.0 / self.sf
        for row in inst:
            x, y, size, rot, alpha, kind, stretch, shade = row[:8]
            cx, cy = x * inv, y * inv
            axes = (max(1, int(size * 0.5 * inv)), max(1, int(size * 0.5 * stretch * inv)))
            if kind == KIND_FEATHER or kind == KIND_CROW or kind == KIND_INK:
                axes = (max(1, int(axes[0] * (0.5 if kind != KIND_INK else 0.8))), max(1, int(axes[1] * 0.45)))
            deg = math.degrees(rot)
            tmp = np.zeros_like(self._cov)
            cv2.ellipse(tmp, (int(cx), int(cy)), axes, int(round(deg)), 0, 360, float(alpha), -1)
            if kind == KIND_SMOKE:
                sigma = max(1.0, size * 0.06 * inv)
                tmp = cv2.GaussianBlur(tmp, (0, 0), sigma)
            self._shade = np.where(tmp > self._cov, shade, self._shade)
            self._cov = np.maximum(self._cov, tmp)
        cov = cv2.resize(self._cov, (self.width, self.height), interpolation=cv2.INTER_LINEAR)
        shade = cv2.resize(self._shade, (self.width, self.height), interpolation=cv2.INTER_LINEAR)
        cov = np.clip(cov, 0.0, 1.0)
        rgb = np.clip((shade * cov * 255.0), 0, 255).astype(np.uint8)
        rgb = np.ascontiguousarray(np.repeat(rgb[..., None], 3, axis=2))
        alpha_u8 = np.clip(cov * 255.0, 0, 255).astype(np.uint8)
        return rgb, alpha_u8

    def close(self) -> None:
        pass


def create_renderer(cfg: Any, width: int, height: int) -> Any:
    """Build a renderer + particle system. Falls back to software on GL failure."""
    counts = cfg.get("transition.particles", {}) or {}
    per_burst = sum(int(counts.get(k, 0)) for k in ("smoke", "feathers", "crows", "ink"))
    capacity = max(int(cfg.get("renderer.capacity", 2600)), per_burst * 2 + 200)
    particles = ParticleSystem(capacity, width, height, seed=int(cfg.get("renderer.seed", 7)))
    if bool(cfg.get("renderer.enabled", True)):
        try:
            models_dir = cfg.path("paths.models_dir", "assets/models")
            crow_path = models_dir / str(cfg.get("paths.crow_model", "crow.obj"))
            return GLRenderer(width, height, particles, crow_model_path=str(crow_path))
        except Exception as exc:  # pragma: no cover - host GL dependent
            import sys

            print(f"[crow-jutsu-cam] OpenGL renderer unavailable ({exc!r}); using software fallback", file=sys.stderr)
            renderer = SoftwareRenderer(width, height, particles)
            renderer.last_error = repr(exc)
            return renderer
    return SoftwareRenderer(width, height, particles)
