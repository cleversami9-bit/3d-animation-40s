# ORBIT — a 40 second 3D animation, rendered from scratch

A 40 second, 1080p, 30 fps animation of a small glowing core and the bodies
circling it, rendered by a ray tracer written from scratch in Python with
numpy. No Blender, no OpenGL, no rendering library, no GPU: analytic
primitives, a pinhole camera, point lights with shadow rays, one reflection
bounce, distance fog, a cheap bloom pass and a filmic tonemap.

It follows the same from-scratch idea as
[python-ray-tracer](https://github.com/cleversami9-bit/python-ray-tracer), with
a camera path, an animated scene, and a real video at the end of it.

![preview](preview/orbit_preview.gif)

## The video

[**Watch it here**](https://github.com/cleversami9-bit/3d-animation-40s/releases/download/v1/orbit.mp4)

40.0 s · 1920x1080 · 30 fps · 1200 frames · H.264 (yuv420p) · 10.7 MB.

Stills at 1920x1080 with 4 samples per pixel: [4 s](stills/still_004.0s.png),
[17.5 s](stills/still_017.5s.png), [27 s](stills/still_027.0s.png),
[36 s](stills/still_036.0s.png).

## Honest numbers

Everything below was measured on the machine that produced the video: a single
core, 1 GB of RAM, no GPU.

| | |
| --- | --- |
| Frame resolution rendered | 640x360 |
| Samples per pixel (video) | 1 |
| Upscale | 3x to 1920x1080 in ffmpeg, lanczos |
| Frame time | 0.55 s |
| Total render time | 678 s (11 min 18 s) for 1200 frames |
| Encode time | 42 s (x264, crf 20, preset fast) |
| Stills | 1920x1080 at 4 spp, 19 s each |

A naive per-pixel numpy ray tracer cannot do 1200 frames of true 1080p in any
reasonable time on one core: at 1920x1080 this renderer needs about 5.5 s per
frame, which is 1 h 50 min for the animation. So the video is rendered at
640x360 and upscaled, and that is a visible trade: the picture is softer than a
true 1080p render, and fine detail is limited. The 4-sample stills in
`stills/` show what the same code produces at full resolution with
anti-aliasing.

The render is single-process. There is no BVH and no spatial acceleration
structure: every ray tests all 19 primitives, and the shadow pass only tests
the 17 primitives that cast shadows. Vectorising over the whole frame with
float32, and replacing `einsum` dot products with explicit three-term sums,
made it about 30% faster.

## How to reproduce it

Requirements: Python 3.9+, numpy, ffmpeg.

```bash
git clone https://github.com/cleversami9-bit/3d-animation-40s
cd 3d-animation-40s
pip install -r requirements.txt

./scripts/render_frames.sh 0 1200     # 1200 PNGs into frames/  (~11 min on 1 core)
./scripts/encode.sh                   # frames/ -> video/orbit.mp4 (1920x1080, 30 fps)
./scripts/render_stills.sh            # 1920x1080 stills at 4 spp into stills/
./scripts/make_gif.sh                 # 6 s preview loop into preview/
```

`render_frames.sh` takes a frame range, so the work can be split across
machines or sessions:

```bash
./scripts/render_frames.sh 0 300
./scripts/render_frames.sh 300 600
```

Render resolution is a knob: `WIDTH=960 HEIGHT=540 ./scripts/render_frames.sh 0 1200`
(about 4x slower, 1 h 15 min on one core).

Single stills at any moment and resolution:

```bash
python -m src.render --still 17.5 --width 1920 --height 1080 --spp 4 --png out.png
```

Tests:

```bash
python -m pytest -q     # 20 tests, 0.1 s
```

CI runs the tests, renders four tiny frames and encodes them to MP4 on every
push.

## What is in the scene

The animation is a pure function of time: `build_scene(t)` returns the
primitives and lights at second `t`, `camera_at(t)` returns the camera. Nothing
carries state between frames, so any frame can be rendered on its own and in
any order.

- 19 primitives: an emissive core and its shell, three large bodies (chrome,
  blue glass, coral) on tilted orbits, 11 small bodies in a counter-rotating
  ring, two thin emissive pillars, and a mirror floor.
- 4 point lights: a warm key, a cool back light, a magenta accent, and the core
  itself, which pulses twice over the 40 seconds.
- The camera orbits 185 degrees while dollying in and rising, then pulls back
  for the last few seconds. All moves are piecewise smoothstep keyframes.

## Renderer

| File | |
| --- | --- |
| `src/raytracer.py` | primitives, intersections, shading, bloom, tonemap |
| `src/scene.py` | the ORBIT scene and its timeline |
| `src/render.py` | CLI: frames, ranges, stills, raw stdout for piping |
| `src/png.py` | a small PNG writer, so the project needs only numpy |

Shading is Blinn-Phong with one shadow ray per light, a Fresnel-weighted
reflection bounce for reflective surfaces, exponential distance fog, a bloom
pass done by blurring the bright parts at 1/8 resolution, and an ACES-style
tonemap with a vignette.
