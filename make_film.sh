#!/usr/bin/env bash
# Rebuild The Ace of Stars (v11) end to end: procedural sound (NumPy/SciPy) + 1080p24 GPU cel/z-buffer frames -> film.mp4
# usage: bash make_film.sh
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p master/frames
python3 film/sound.py film/events.json master/final_sound.wav
python3 film/render.py --t0 0 --t1 65 --step 1 --out master/frames --fmt raw --workers 8
python3 film/encode.py master/frames master/final_sound.wav film.mp4
# checks: 3D hand-card penetration audit (0-28 s), decode, duration, loudness / true peak
python3 film/zcheck.py 0 28
ffprobe -v error -show_entries format=duration:stream=codec_name,width,height,r_frame_rate,nb_frames -of compact film.mp4
ffmpeg -v error -xerror -i film.mp4 -map 0:v:0 -map 0:a:0 -f null - && echo "decode OK"
ffmpeg -nostats -i film.mp4 -map 0:a:0 -af ebur128=peak=true -f null - 2>&1 | grep -E "^\s+(I|Peak):"
