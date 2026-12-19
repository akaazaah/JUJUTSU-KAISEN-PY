# Crow Jutsu Cam

Real-time desktop virtual camera that turns your webcam into the Itachi-style
"crow jutsu" vanish: a two-handed seal at chest height (or the `i` key) makes
you disappear in a crimson flash, solid black silhouette and a burst of crows,
and brings you back the exact same way in reverse. Works as a webcam source in
OBS / Zoom / Discord / Meet through **OBS Virtual Camera**.

## Quick start (viewers)

1. **Install OBS Studio** (https://obsproject.com) — the installer includes the
   *Virtual Camera* component. If OBS is already installed, run its installer
   again and make sure "Virtual Camera" is ticked. You can leave OBS closed;
   only its virtual-camera driver is needed.
2. **Install Python tooling** — [uv](https://docs.astral.sh/uv/) (recommended,
   `winget install astral-sh.uv`) or Python 3.12. The first run downloads the
   dependencies; no manual pip step is needed.
3. **Connect a camera** — use a built-in/dedicated webcam, or a phone camera
   such as **DroidCam / Iriun** (install the phone app and the Windows client,
   then start the virtual camera). Note the camera index: built-in webcam is
   usually `0`, DroidCam / a second camera is usually `1` or `2`.
4. **Unzip** this folder somewhere local (for example `C:\CrowJutsuCam`).
5. **Double-click `run.bat`**.
   - The first launch runs `uv sync` automatically and may take a minute.
   - If the default camera is not the one you want: open a terminal in this
     folder and run `run.bat --camera 1` (or `--camera 2`), or set
     `"camera": { "index": 1 }` in `config.json`.
   - No camera connected? `run.bat --demo` runs a synthetic scene so you can
     see the effect immediately.
6. **Capture the background** — the app shows a 3-second countdown at startup:
   step out of the frame or keep the room empty. At any later time press `b`
   (or `space` when prompted) to recapture the clean background plate.
7. **Disappear / reappear** — stand in frame and **join both hands in a prayer
   seal at chest height** for a quarter second, or simply press `i`.
   - Disappear: crimson/black flash -> solid black silhouette -> crow burst ->
     clean background.
   - Reappear: converging crows -> solid black silhouette -> crimson/black
     flash -> you are back.
8. **Use it in a call** — in Zoom / Discord / Meet / Teams pick the camera
   named **"OBS Virtual Camera"**. Keep the Crow Jutsu Cam preview window open
   (or run `run.bat --no-preview` to hide it while it keeps streaming).

| key | action |
| --- | --- |
| both hands, prayer seal at chest, hold ~0.25 s | disappear / reappear |
| `i` | keyboard toggle (fallback) |
| `b` | capture a new clean background plate (3 s countdown) |
| `d` | toggle the debug overlay (hand skeletons, seal proximity, eye contours, silhouette outline) |
| `q` / `esc` | quit |

Lighting tip: keep the camera still and the background reasonably lit; the
clean plate is the median of ~28 frames, so anything that moves (you) is
removed automatically.

## How the effect works

- **Segmentation** — MediaPipe Selfie Segmenter cuts you out against the clean
  room plate. The mask is pushed near-binary (S-curve + close/dilate/feather) so
  the silhouette is solid; while you are visible the compositor returns the raw
  live frame byte-for-byte (no plate bleed-through or ghosting).
- **Hand seal** — MediaPipe Hand Landmarker watches for two hands in a prayer
  seal at chest height (hold 0.25 s, cooldown 0.8 s, release latch, tilt
  tolerant to ~60 deg). Fingers pointing up, hands close together, palm and
  fingertip gaps checked in hand-span units.
- **Sharingan** — MediaPipe Face Landmarker gives each eye's 16-point eyelid
  contour plus iris landmarks. A tight, feathered crimson Sharingan is painted
  strictly inside the eyelids (deep crimson iris/sclera, dark pupil, limbal
  ring, rotating tomoe, inner bloom) while holding the seal and during the
  opening flash. No circular halo ever leaves the eye.
- **Exact 4-stage transition** (symmetric, no dimming or cross-fade):
  - **Stage A — flash (~0.15 s)**: the frame is remapped to a crimson
    `(255, 0, 0)` / pure-black `(0, 0, 0)` duotone, with damped camera shake.
  - **Stage B — solid silhouette (~0.20 s)**: your segmented silhouette is
    filled 100% pure black on the clean plate (exactly `(0, 0, 0)` inside).
  - **Stage C — crow burst**: the silhouette is hidden and the chroma-keyed
    crow dispersion clip plays forward from your torso, leaving the clean plate
    plus a few drifting feathers.
  - **Stage D — reverse**: the crow clip plays in reverse, converging back to
    the solid black silhouette, then the crimson flash and shake, then the
    live solid you.
- **Crow video** — `assets/crow_dispersion_clean.mp4` (green-screen clip with
  sound) is decoded once at startup: the active dispersion segment is detected
  automatically, keyed with an excess-green matte + spill suppression, feathered
  at the borders and cached as RGBA sprites. The burst is sized from your
  silhouette bounding box (`transition.crow_scale`) and anchored on the torso.
  If the clip is missing the app falls back to the procedural ModernGL particle
  renderer (ink smoke, feathers, 3D crows from `assets/models/crow.obj`).
- **Audio** — `assets/sfx/crow_out.wav` (forward burst) and `crow_in.wav`
  (reversed) are cut from the dispersion clip's own sound track and played via
  `pygame.mixer` on each transition.
- **Output** — RGB frames stream to OBS Virtual Camera via `pyvirtualcam`, with
  preview-only fallback when the driver is not installed. Real-camera loops are
  paced to 30 FPS and keep running when the preview is minimized or headless.

## Run

```bat
run.bat
run.bat --camera 1
run.bat --demo
```

or with uv directly:

```powershell
uv run main.py
```

## CLI flags

```
uv run main.py --selftest             # headless verification + outputs/selftest_*
uv run main.py --demo                 # synthetic room + person (no webcam needed)
uv run main.py --demo --render outputs/demo.mp4 --no-preview --seconds 12
uv run main.py --no-preview           # headless 30 FPS: feeds OBS vcam, no preview window
uv run main.py --no-preview --hotkeys # headless + global i/b/d/q keys (Windows)
uv run main.py --camera 1 --no-vcam   # different webcam, preview only
uv run main.py --no-render            # force the OpenCV particle fallback
uv run main.py --no-countdown         # skip the startup plate capture
```

## Config (`config.json`)

- `camera`: `index`, `width` / `height` / `fps` (default `1280x720@30`), `mirror`,
  `warmup_frames`.
- `inference`: inference width (640), `mask_smoothing`, `mask_threshold`,
  `mask_softness`, `feather_blur`, `hand_every_n`, `min_person_ratio`.
- `background`: `capture_on_start`, `countdown`, `capture_frames` (median stack
  size), `median_window`.
- `hand_seal`: `hold_seconds`, `cooldown_seconds`, `release_seconds`, gap
  thresholds (`max_palm_gap`, `max_tip_gap`, `max_height_gap` — hand-span units),
  `min_confidence`, `chest_band` / `center_band` (normalised frame coords).
- `transition`:
  - `flash_seconds` (0.15), `black_seconds` (0.20), `crow_seconds` (0.95) —
    duration of each stage.
  - `crow_video` (true), `crow_scale` (1.85 — burst width relative to the
    silhouette width), `crow_offset_y` (0.0 — vertical shift in silhouette
    heights), `crow_key_lo` (34) / `crow_key_hi` (106) — excess-green key
    thresholds, `crow_segment` (`null` = auto-detect, or `[first, last]` frame).
  - `shake_px`, `shake_deg`, `shake_seconds` — damped trauma camera shake.
  - `particles` — extras layered over the clip (`feathers`: 60 drifting
    feathers; the others default to 0). `fallback_particles` — counts used by
    the procedural fallback when the clip is unavailable.
- `sharingan`: `enabled`, `charge_glow`, `glow_seconds`.
- `hotkeys`: `global` (same as `--hotkeys`, headless `GetAsyncKeyState` polling).
- `renderer`: `enabled` (ModernGL on/off), `capacity`, `seed`.
- `virtual_camera`: `enabled`, optional `device` name, `print_fps`.
- `preview`: window title, `scale`, `show_landmarks`, `status_bar` height.
- `audio`: `enabled`, `disappear` / `appear` file paths, `volume`.
- `paths`: `models_dir`, `hand_model`, `face_model`, `crow_model`, `crow_video`,
  `segment_model`, `output_dir`.

## Audio

`assets/sfx/crow_out.wav` (disappear) and `assets/sfx/crow_in.wav` (reappear,
reversed) are cut from the crow clip's own audio track and set explicitly in
`config.json`. The older `disappear.wav` / `reappear.wav` are still included as
alternates. Matching is exact-stem first, then substring; swap files or point
`audio.disappear` / `audio.appear` at your own. If the folder has no audio
files the app runs silently.

## Layout

```
main.py                     launcher (uv run main.py / run.bat)
config.json                 tunables
run.bat                     Windows entrypoint (auto-syncs deps on first run)
src/crow_jutsu_cam/
  main.py                   capture loop, 8-phase transition state machine, HUD, CLI
  tracker.py                MediaPipe segmenter + hand landmarker + seal state machine
  crow_video.py             crow clip decode, active-segment detect, chroma key, cached sprites
  compositor.py             live compose, solid-black silhouette, crimson duotone flash, shake
  eyes.py                   Face Landmarker eye contours + eyelid-clipped Sharingan overlay
  crow_mesh.py              procedural articulated 3D crow mesh + pure-Python OBJ loader/writer
  renderer.py               ModernGL particle + 3D crow renderer, OpenCV fallback, textures
  camera_out.py             pyvirtualcam output with graceful fallback
  audio.py                  pygame.mixer SFX
  demo.py                   synthetic room/person source for --demo and tests
  selftest.py               headless verification suite
  config.py                 defaults + dotted-key loader
assets/crow_dispersion_clean.mp4   green-screen crow dispersion clip (video + sound)
assets/models/              hand_landmarker.task, face_landmarker.task, selfie_segmenter.tflite, crow.obj
assets/sfx/                 crow_out.wav, crow_in.wav (+ alternate disappear.wav / reappear.wav)
outputs/                    created at run time: selftest frames/report, demo.mp4
```

## Verification

`uv run main.py --selftest` runs headless (30 checks) and writes
`outputs/selftest_*.png` plus `outputs/selftest_report.json`:

- config, model files (`face_landmarker.task`, `crow.obj`), crow clip decode +
  active segment + chroma key / spill / empty-plate alpha.
- segmentation IoU against the synthetic scene, clean background, temporal
  smoothing, seal geometry (positive, negative, tilt 40 deg pass / 110 deg fail,
  single hand), Face Landmarker 16-point eye contours.
- ModernGL renderer burst / converge / clear, 3D crow instances, 6-frame atlas.
- compositor invariants: invisible frame equals the clean plate byte-for-byte,
  visible fast path is the raw live frame, silhouette interior is exactly
  `(0, 0, 0)`, crimson/black duotone flash only uses `(255,0,0)` and `(0,0,0)`.
- eyelid-clipped Sharingan render (zero pixels changed outside the contour),
  camera shake, SFX mapping (`crow_out.wav` / `crow_in.wav`), virtual-camera
  probe, HUD render, debug overlay (`d`) drawing hands / seal panel / eye
  contours.
- full disappear -> reappear timeline through the real state machine: stage
  order, per-stage durations, flash frame, solid-black frame, hidden-silhouette
  plate frame, reverse playback progress and live return.

`uv run main.py --demo --render outputs/demo.mp4 --no-preview --seconds 12`
renders a full synthetic disappear/reappear cycle through the real pipeline.

## Notes

- MediaPipe 1.4 ships only the Tasks API (`mp.tasks.python.vision`); the legacy
  `mp.solutions.selfie_segmentation` API is not present. Models are loaded via
  `ImageSegmenter`, `HandLandmarker` and `FaceLandmarker` from `assets/models/`.
- MediaPipe logs INFO lines to stderr; they are harmless.
- If the ModernGL context cannot be created on the host, the app logs one line
  and falls back to the OpenCV software particle renderer.
- If `selfie_segmenter.tflite` cannot be loaded, the tracker falls back to
  background-difference segmentation against the captured plate.
