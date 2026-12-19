"""OBS Virtual Camera output via pyvirtualcam with preview-only fallback."""
from __future__ import annotations

from typing import Any

import numpy as np


def list_virtual_cameras() -> list[str]:
    """Best-effort enumeration of pyvirtualcam devices (never raises)."""
    try:
        import pyvirtualcam

        return list(pyvirtualcam.Camera.devices())
    except Exception:
        return []


class VirtualCamera:
    """RGB frame sink. `active` is False when the OBS driver is not installed."""

    def __init__(self, cfg: Any, width: int, height: int, fps: int, enabled: bool = True):
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.camera = None
        self.active = False
        self.status = "off"
        self.error: str | None = None

        if not enabled:
            self.status = "disabled"
            return
        try:
            import pyvirtualcam

            device = cfg.get("virtual_camera.device", None) or None
            kwargs: dict[str, Any] = {
                "width": self.width,
                "height": self.height,
                "fps": self.fps,
                "fmt": pyvirtualcam.PixelFormat.RGB,
                "print_fps": bool(cfg.get("virtual_camera.print_fps", False)),
            }
            if device:
                kwargs["device"] = device
            self.camera = pyvirtualcam.Camera(**kwargs)
            self.camera.sleep_between_frames = False
            self.active = True
            self.status = f"streaming -> {self.camera.device} {self.width}x{self.height}@{self.fps}"
        except Exception as exc:
            self.camera = None
            self.active = False
            self.error = f"{type(exc).__name__}: {exc}"
            self.status = "preview-only (OBS Virtual Camera driver not active)"

    def send(self, rgb: np.ndarray) -> None:
        """Send one RGB uint8 frame. Never raises."""
        if not self.active or self.camera is None:
            return
        try:
            if rgb.shape[0] != self.height or rgb.shape[1] != self.width or rgb.shape[2] != 3:
                return
            self.camera.send(np.ascontiguousarray(rgb, dtype=np.uint8))
        except Exception as exc:  # pragma: no cover - device hot-unplug
            self.active = False
            self.error = repr(exc)
            self.status = "preview-only (virtual camera stopped)"

    def close(self) -> None:
        if self.camera is not None:
            try:
                self.camera.close()
            except Exception:
                pass
            self.camera = None
        self.active = False
