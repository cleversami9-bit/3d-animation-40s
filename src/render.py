"""Render frames of ORBIT.

Three modes:
  --stdout-raw   write raw rgb24 frames to stdout, to be piped into ffmpeg
  --out-dir DIR  write one PNG per frame into DIR
  --still SEC    render a single moment at any resolution into a PNG

Examples
  python -m src.render --start 0 --end 1199 --width 640 --height 360 --spp 2 \
      --stdout-raw | ffmpeg -f rawvideo -pix_fmt rgb24 -s 640x360 -r 30 -i - ...
  python -m src.render --still 12.5 --width 1920 --height 1080 --spp 4 \
      --png stills/still_12s.png
"""

from __future__ import annotations

import argparse
import os
import sys
import time

from .png import write_png
from .raytracer import render_frame
from .scene import FPS, FRAMES, build_scene, camera_at


def render_one(frame_index, width, height, spp):
    t = frame_index / FPS
    return render_frame(build_scene(t), camera_at(t), width, height, spp)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Render the ORBIT animation.")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=360)
    ap.add_argument("--spp", type=int, default=2, help="samples per pixel (square grid)")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=FRAMES - 1)
    ap.add_argument("--still", type=float, default=None, help="render one moment, in seconds")
    ap.add_argument("--png", default=None, help="output path for --still / --out-dir")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--stdout-raw", action="store_true")
    args = ap.parse_args(argv)

    if args.still is not None:
        frame = int(round(args.still * FPS))
        img = render_one(frame, args.width, args.height, args.spp)
        path = args.png or f"still_{args.still:05.2f}.png"
        write_png(path, img)
        print(f"wrote {path} ({args.width}x{args.height}, {args.spp} spp, t={args.still:.2f}s)")
        return 0

    frames = list(range(args.start, min(args.end, FRAMES - 1) + 1))
    if not frames:
        print("nothing to render", file=sys.stderr)
        return 2

    if args.out_dir:
        os.makedirs(args.out_dir, exist_ok=True)
    out = sys.stdout.buffer if args.stdout_raw else None
    t0 = time.time()
    for k, f in enumerate(frames):
        img = render_one(f, args.width, args.height, args.spp)
        if out is not None:
            out.write(img.tobytes())
            out.flush()
        else:
            d = args.out_dir or "."
            write_png(os.path.join(d, f"frame_{f:05d}.png"), img)
        if (k + 1) % 10 == 0 or k == len(frames) - 1:
            done = k + 1
            rate = done / max(time.time() - t0, 1e-6)
            left = (len(frames) - done) / rate
            print(f"frame {f:4d}  {done}/{len(frames)}  {rate:.2f} fps  "
                  f"eta {left/60:.1f} min", file=sys.stderr, flush=True)
    print(f"rendered {len(frames)} frames in {time.time()-t0:.1f}s "
          f"({args.width}x{args.height}, {args.spp} spp)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
