#!/usr/bin/env bash
# Six second preview loop from the finished MP4 (14 s to 20 s).
set -euo pipefail
cd "$(dirname "$0")/.."
ffmpeg -y -hide_banner -loglevel warning -ss 14 -t 6 -i video/orbit.mp4 \
    -vf "fps=12,scale=480:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=bayer" \
    preview/orbit_preview.gif
ls -lh preview/orbit_preview.gif
