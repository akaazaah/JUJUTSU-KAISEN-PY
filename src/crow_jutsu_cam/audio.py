"""Optional transition sound effects via pygame.mixer.

Looks for configured files, then auto-discovers assets/sfx/* (disappear/appear
names preferred, then any audio file). Missing audio is silently fine.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

AUDIO_EXTS = (".wav", ".ogg", ".mp3", ".flac")
PREFERRED = {
    "disappear": ("disappear", "vanish", "crow_out", "burst"),
    "appear": ("reappear", "appear", "crow_in", "reform"),
}


class SfxPlayer:
    def __init__(self, cfg: Any):
        self.enabled = bool(cfg.get("audio.enabled", True))
        self.volume = float(cfg.get("audio.volume", 0.8))
        self.sounds: dict[str, Any] = {}
        self.status = "audio off"
        self._mixer = None
        if not self.enabled:
            return
        try:
            import pygame

            if not pygame.mixer.get_init():
                pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=512)
            self._mixer = pygame.mixer
            self._load(cfg)
            self.status = "audio: " + (", ".join(sorted(self.sounds)) if self.sounds else "no sfx files")
        except Exception as exc:  # noqa: BLE001 - audio device may be absent
            self.status = f"audio unavailable ({type(exc).__name__})"

    def _candidate_files(self, cfg: Any) -> dict[str, Path]:
        found: dict[str, Path] = {}
        root = cfg.project_root
        configured = {
            "disappear": cfg.get("audio.disappear"),
            "appear": cfg.get("audio.appear"),
        }
        for key, raw in configured.items():
            if raw:
                p = Path(str(raw)).expanduser()
                if not p.is_absolute():
                    p = root / p
                if p.exists():
                    found[key] = p
        sfx_dir = root / "assets" / "sfx"
        if sfx_dir.is_dir():
            files = [p for p in sorted(sfx_dir.iterdir()) if p.suffix.lower() in AUDIO_EXTS]

            def pick(stems: tuple[str, ...]) -> Path | None:
                # Exact stem match first, then substring — otherwise "appear"
                # would match "disappear.wav" before "reappear.wav".
                for stem in stems:
                    for p in files:
                        if p.stem.lower() == stem:
                            return p
                for stem in stems:
                    for p in files:
                        if stem in p.stem.lower():
                            return p
                return None

            for key, stems in PREFERRED.items():
                if key in found:
                    continue
                match = pick(stems)
                if match is not None:
                    found[key] = match
            if files and not found:
                found["disappear"] = files[0]
                if len(files) > 1:
                    found["appear"] = files[1]
        return found

    def _load(self, cfg: Any) -> None:
        for key, path in self._candidate_files(cfg).items():
            try:
                snd = self._mixer.Sound(str(path))
                snd.set_volume(self.volume)
                self.sounds[key] = snd
            except Exception:
                continue

    def play(self, name: str) -> None:
        snd = self.sounds.get(name)
        if snd is None:
            return
        try:
            snd.play()
        except Exception:
            pass

    def close(self) -> None:
        try:
            if self._mixer is not None:
                self._mixer.stop()
        except Exception:
            pass
