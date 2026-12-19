Optional transition sound effects.

Bundled files:
  crow_out.wav    plays on VISIBLE -> INVISIBLE (forward crow dispersion burst)
  crow_in.wav     plays on INVISIBLE -> VISIBLE (reversed burst)
  disappear.wav   alternate disappear sound
  reappear.wav    alternate reappear sound

Drop replacement audio files here (.wav / .ogg / .mp3) and they are auto-detected
(exact stem first, then substring):
  disappear.*  ("disappear", "vanish", "crow_out", "burst")
  reappear.*   ("reappear", "appear", "crow_in", "reform")

Or set explicit paths in config.json:
  "audio": { "enabled": true, "disappear": "assets/sfx/crow_out.wav", "appear": "assets/sfx/crow_in.wav", "volume": 0.8 }

If the folder has no audio files the app runs silently (no error).
