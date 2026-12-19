"""Configuration loader for crow-jutsu-cam.

Config is a plain JSON file with dotted-key access. Every key has a default, so
a partial config.json (or none at all) still boots the app.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.json"

DEFAULTS: dict[str, Any] = {
    "camera": {
        "index": 0,
        "width": 1280,
        "height": 720,
        "fps": 30,
        "mirror": True,
        "warmup_frames": 6,
    },
    "inference": {
        "width": 640,
        "mask_smoothing": 0.68,
        "mask_threshold": 0.48,
        "mask_softness": 0.12,
        "feather_blur": 3.0,
        "hand_every_n": 1,
        "min_person_ratio": 0.004,
    },
    "background": {
        "capture_on_start": True,
        "countdown": 3.0,
        "capture_frames": 28,
        "median_window": 45,
    },
    "hand_seal": {
        "hold_seconds": 0.25,
        "cooldown_seconds": 0.8,
        "release_seconds": 0.18,
        "max_palm_gap": 3.4,
        "max_tip_gap": 2.6,
        "max_height_gap": 1.8,
        "min_confidence": 0.25,
        "chest_band": [0.14, 0.94],
        "center_band": [0.10, 0.90],
    },
    "transition": {
        "flash_seconds": 0.15,
        "black_seconds": 0.20,
        "crow_seconds": 0.95,
        "crow_video": True,
        "crow_scale": 1.85,
        "crow_offset_y": 0.0,
        "crow_key_lo": 34.0,
        "crow_key_hi": 106.0,
        "crow_segment": None,
        "shake_px": 9.0,
        "shake_deg": 0.35,
        "shake_seconds": 0.55,
        "particles": {
            "smoke": 0,
            "feathers": 60,
            "crows": 0,
            "ink": 0,
        },
        "fallback_particles": {
            "smoke": 70,
            "feathers": 160,
            "crows": 20,
            "ink": 120,
        },
    },
    "sharingan": {
        "enabled": True,
        "charge_glow": True,
        "glow_seconds": 0.9,
    },
    "hotkeys": {
        "global": False,
    },
    "renderer": {
        "enabled": True,
        "capacity": 2600,
        "seed": 7,
    },
    "virtual_camera": {
        "enabled": True,
        "device": None,
        "print_fps": False,
    },
    "preview": {
        "window": "Crow Jutsu Cam",
        "scale": 1.0,
        "show_landmarks": False,
        "status_bar": 62,
    },
    "audio": {
        "enabled": True,
        "disappear": "assets/sfx/crow_out.wav",
        "appear": "assets/sfx/crow_in.wav",
        "volume": 0.8,
    },
    "paths": {
        "models_dir": "assets/models",
        "hand_model": "hand_landmarker.task",
        "face_model": "face_landmarker.task",
        "crow_model": "crow.obj",
        "crow_video": "assets/crow_dispersion_clean.mp4",
        "segment_model": "selfie_segmenter.tflite",
        "output_dir": "outputs",
    },
}


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


class Config(dict):
    """dict with dotted-path lookup: cfg.get('camera.width', 1280)."""

    def get(self, path: str, default: Any = None) -> Any:
        node: Any = self
        for part in path.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def path(self, dotted: str, default: str | None = None) -> Path:
        """Resolve a config path relative to the project root."""
        raw = self.get(dotted, default)
        if raw is None:
            raise KeyError(f"missing path config: {dotted}")
        p = Path(str(raw)).expanduser()
        return p if p.is_absolute() else (PROJECT_ROOT / p)

    @property
    def project_root(self) -> Path:
        return PROJECT_ROOT


def load_config(path: str | Path | None = None) -> Config:
    candidate = Path(path) if path else DEFAULT_CONFIG_PATH
    data: dict[str, Any] = {}
    if candidate.exists():
        with candidate.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
    merged = _deep_merge(DEFAULTS, data if isinstance(data, dict) else {})
    return Config(merged)
