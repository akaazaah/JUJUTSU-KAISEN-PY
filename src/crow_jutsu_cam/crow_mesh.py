"""Procedural low-poly 3D crow mesh + pure-Python OBJ reader/writer.

The mesh is articulated via two per-vertex floats stored as extra OBJ vertex
columns: `side` (-1 left wing, +1 right wing, 0 body) and `wing` (0 at shoulder,
1 at wing tip). The ModernGL vertex shader rotates wing vertices around the
shoulder to animate the flap. Geometry is generated once into
assets/models/crow.obj so the app runs fully offline.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np


class CrowMesh:
    def __init__(self, vertices: np.ndarray, sides: np.ndarray, wings: np.ndarray, faces: np.ndarray):
        self.vertices = np.ascontiguousarray(vertices, np.float32)   # (N, 3)
        self.sides = np.ascontiguousarray(sides, np.float32)         # (N,)
        self.wings = np.ascontiguousarray(wings, np.float32)         # (N,)
        self.faces = np.ascontiguousarray(faces, np.int32)           # (M, 3)

    @property
    def n_verts(self) -> int:
        return int(self.vertices.shape[0])

    @property
    def n_faces(self) -> int:
        return int(self.faces.shape[0])


def build_crow_mesh(segments: int = 12) -> CrowMesh:
    """Low-poly crow: body, head, hooked beak, fanned tail, curved wings + primaries."""
    verts: list[tuple[float, float, float]] = []
    sides: list[float] = []
    wings: list[float] = []
    faces: list[tuple[int, int, int]] = []

    def add_v(x: float, y: float, z: float, side: float = 0.0, wing: float = 0.0) -> int:
        verts.append((float(x), float(y), float(z)))
        sides.append(float(side))
        wings.append(float(wing))
        return len(verts) - 1

    def add_tri(a: int, b: int, c: int) -> None:
        faces.append((a, b, c))

    def add_quad(a: int, b: int, c: int, d: int) -> None:
        add_tri(a, b, c)
        add_tri(a, c, d)

    # ------------------------------------------------------------------ body
    # (y, rx, rz) rings from tail root through head
    profile = [
        (-0.62, 0.050, 0.042),
        (-0.49, 0.108, 0.080),
        (-0.32, 0.160, 0.120),
        (-0.12, 0.182, 0.140),
        (0.08, 0.176, 0.136),
        (0.26, 0.148, 0.118),
        (0.42, 0.118, 0.098),
        (0.55, 0.108, 0.092),
        (0.66, 0.102, 0.088),
        (0.76, 0.116, 0.104),
        (0.86, 0.104, 0.096),
        (0.92, 0.074, 0.068),
    ]
    rings: list[list[int]] = []
    for y, rx, rz in profile:
        ring = []
        for k in range(segments):
            a = 2.0 * math.pi * k / segments
            ring.append(add_v(rx * math.cos(a), y, rz * math.sin(a)))
        rings.append(ring)
    for i in range(len(rings) - 1):
        r0, r1 = rings[i], rings[i + 1]
        for k in range(segments):
            k2 = (k + 1) % segments
            add_quad(r0[k], r0[k2], r1[k2], r1[k])
    # tail cap + head cap
    tail_c = add_v(0.0, -0.66, 0.0)
    head_c = add_v(0.0, 0.95, 0.0)
    for k in range(segments):
        k2 = (k + 1) % segments
        add_tri(tail_c, rings[0][k2], rings[0][k])
        add_tri(head_c, rings[-1][k], rings[-1][k2])

    # ------------------------------------------------------------------ beak
    beak_base = []
    for k in range(6):
        a = 2.0 * math.pi * k / 6
        beak_base.append(add_v(0.055 * math.cos(a), 0.90, 0.036 * math.sin(a)))
    beak_tip = add_v(0.0, 1.16, -0.022)
    beak_hook = add_v(0.0, 1.09, -0.075)
    for k in range(6):
        k2 = (k + 1) % 6
        add_tri(beak_base[k], beak_base[k2], beak_tip)
        add_tri(beak_base[k2], beak_hook, beak_tip)

    # ------------------------------------------------------------------ tail fan
    hip = add_v(0.0, -0.54, 0.0)
    n_rectrices = 7
    spread = math.radians(58.0)
    for i in range(n_rectrices):
        a = -spread + 2.0 * spread * i / (n_rectrices - 1)
        w = math.radians(6.4)
        length = 0.66 - 0.10 * abs(i - (n_rectrices - 1) / 2.0) / ((n_rectrices - 1) / 2.0)
        # direction: mostly backward (-y), fanned in x
        def tail_pt(radius: float, ang: float) -> tuple[float, float]:
            return (math.sin(ang) * radius, -0.50 - math.cos(ang) * radius)
        x0, y0 = tail_pt(0.05, a - w)
        x1, y1 = tail_pt(0.05, a + w)
        x2, y2 = tail_pt(length, a + w * 0.62)
        x3, y3 = tail_pt(length + 0.03, a)
        x4, y4 = tail_pt(length, a - w * 0.62)
        v0 = add_v(x0, y0, -0.006)
        v1 = add_v(x1, y1, -0.006)
        v2 = add_v(x2, y2, 0.004)
        v3 = add_v(x3, y3, 0.006)
        v4 = add_v(x4, y4, 0.004)
        add_tri(hip, v0, v1)
        add_quad(v0, v4, v3, v1)
        add_tri(v1, v3, v2)
        add_tri(v4, v2, v3)

    # ------------------------------------------------------------------ wings
    ns = 10
    nc = 4  # chord vertices
    span = 1.04
    shoulder_x = 0.14
    for side in (-1.0, 1.0):
        grid: list[list[int]] = []
        for i in range(ns + 1):
            s = i / ns
            x = side * (shoulder_x + span * s)
            yc = 0.12 - 0.20 * s
            half = 0.275 * (0.52 + 0.48 * math.sin(math.pi * min(1.0, 0.16 + 0.92 * s))) * (1.0 - 0.18 * s)
            row = []
            for j in range(nc):
                c = j / (nc - 1)  # 0 leading edge -> 1 trailing edge
                y = yc + half - 2.05 * half * c
                z = 0.012 * math.sin(math.pi * c) * (1.0 - 0.5 * s)
                row.append(add_v(x, y, z, side=side, wing=s))
            grid.append(row)
        for i in range(ns):
            for j in range(nc - 1):
                a = grid[i][j]
                b = grid[i + 1][j]
                c = grid[i + 1][j + 1]
                d = grid[i][j + 1]
                if side > 0:
                    add_quad(a, b, c, d)
                else:
                    add_quad(d, c, b, a)
        # primary feathers splayed from the outer trailing edge
        for k in range(5):
            s0 = 0.62 + 0.078 * k
            x = side * (shoulder_x + span * s0)
            yc = 0.12 - 0.20 * s0
            half = 0.275 * (0.52 + 0.48 * math.sin(math.pi * min(1.0, 0.16 + 0.92 * s0))) * (1.0 - 0.18 * s0)
            y_trail = yc - half * 1.02
            length = 0.34 - 0.030 * k
            tip_x = side * (shoulder_x + span * (min(1.0, s0 + 0.16)))
            tip_y = y_trail - length
            w = 0.028
            b0 = add_v(x, y_trail + 0.01, 0.004, side=side, wing=min(1.0, s0 + 0.12))
            b1 = add_v(x + side * w, y_trail - 0.02, 0.004, side=side, wing=min(1.0, s0 + 0.12))
            b2 = add_v(tip_x + side * w * 0.45, tip_y, 0.004, side=side, wing=1.0)
            b3 = add_v(tip_x - side * w * 0.45, tip_y - 0.015, 0.004, side=side, wing=1.0)
            b4 = add_v(x - side * w, y_trail - 0.04, 0.004, side=side, wing=min(1.0, s0 + 0.12))
            if side > 0:
                add_quad(b0, b1, b2, b3)
                add_tri(b0, b3, b4)
            else:
                add_quad(b1, b0, b3, b2)
                add_tri(b0, b4, b3)
        # small alula on the leading edge near the wrist
        s_a = 0.38
        xa = side * (shoulder_x + span * s_a)
        ya = 0.12 - 0.20 * s_a + 0.15
        a0 = add_v(xa, ya, 0.02, side=side, wing=s_a)
        a1 = add_v(xa + side * 0.12, ya + 0.07, 0.02, side=side, wing=s_a + 0.12)
        a2 = add_v(xa + side * 0.15, ya - 0.02, 0.02, side=side, wing=s_a + 0.12)
        if side > 0:
            add_tri(a0, a1, a2)
        else:
            add_tri(a0, a2, a1)

    return CrowMesh(
        np.array(verts, np.float32),
        np.array(sides, np.float32),
        np.array(wings, np.float32),
        np.array(faces, np.int32),
    )


def save_crow_obj(mesh: CrowMesh, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# crow-jutsu-cam articulated low-poly crow",
             "# columns: v x y z side wing  (side: 0 body, +/-1 wing; wing: 0..1)"]
    for (x, y, z), side, wing in zip(mesh.vertices, mesh.sides, mesh.wings):
        lines.append(f"v {x:.5f} {y:.5f} {z:.5f} {side:.1f} {wing:.4f}")
    for a, b, c in mesh.faces:
        lines.append(f"f {int(a) + 1} {int(b) + 1} {int(c) + 1}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def load_crow_obj(path: str | Path) -> CrowMesh:
    verts: list[list[float]] = []
    sides: list[float] = []
    wings: list[float] = []
    faces: list[tuple[int, int, int]] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if parts[0] == "v" and len(parts) >= 4:
                verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
                sides.append(float(parts[4]) if len(parts) > 4 else 0.0)
                wings.append(float(parts[5]) if len(parts) > 5 else 0.0)
            elif parts[0] == "f" and len(parts) >= 4:
                idx = []
                for token in parts[1:]:
                    idx.append(int(token.split("/")[0]) - 1)
                for k in range(1, len(idx) - 1):
                    faces.append((idx[0], idx[k], idx[k + 1]))
    if len(verts) < 3 or not faces:
        raise ValueError(f"crow mesh empty or malformed: {path}")
    return CrowMesh(
        np.array(verts, np.float32),
        np.array(sides, np.float32),
        np.array(wings, np.float32),
        np.array(faces, np.int32),
    )


def load_or_build_crow_mesh(path: str | Path | None = None) -> CrowMesh:
    if path is not None:
        try:
            p = Path(path)
            if p.exists() and p.stat().st_size > 200:
                return load_crow_obj(p)
        except Exception:
            pass
    return build_crow_mesh()


if __name__ == "__main__":  # pragma: no cover - asset generation helper
    root = Path(__file__).resolve().parents[2]
    mesh = build_crow_mesh()
    out = save_crow_obj(mesh, root / "assets" / "models" / "crow.obj")
    print(f"wrote {out} verts={mesh.n_verts} faces={mesh.n_faces}")
