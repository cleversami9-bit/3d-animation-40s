#!/usr/bin/env bash
# High quality stills: 1920x1080, 4 samples per pixel.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p stills
for t in 4.0 17.5 27.0 36.0; do
    name=$(printf "still_%05.1fs.png" "$t")
    python3 -m src.render --still "$t" --width 1920 --height 1080 --spp 4 --png "stills/$name"
done
