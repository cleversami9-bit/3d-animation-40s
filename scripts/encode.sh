#!/usr/bin/env bash
# Encode frames/*.png into video/orbit.mp4 (H.264, yuv420p, 1080p, 30 fps).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p video
ffmpeg -y -hide_banner -loglevel warning \
    -framerate 30 -i frames/frame_%05d.png \
    -vf "scale=1920:1080:flags=lanczos" \
    -c:v libx264 -preset fast -crf 20 -pix_fmt yuv420p -movflags +faststart \
    video/orbit.mp4
ls -lh video/orbit.mp4
