#!/usr/bin/env bash
# Render frames [START, END) to frames/frame_XXXXX.png.
#   ./scripts/render_frames.sh 0 1200          # the whole 40 s piece
#   ./scripts/render_frames.sh 300 600         # just the middle
set -euo pipefail
cd "$(dirname "$0")/.."
START="${1:-0}"
END="${2:-1200}"
WIDTH="${WIDTH:-640}"
HEIGHT="${HEIGHT:-360}"
SPP="${SPP:-1}"
mkdir -p frames
python3 -m src.render --start "$START" --end "$((END - 1))" \
    --width "$WIDTH" --height "$HEIGHT" --spp "$SPP" --out-dir frames
