# The Ace of Stars — 2D Cel + 3D Depth-Buffered Op-Art Short Film (1080p24, Pure Code)

<img src="thumbnail.png" width="100%" alt="The Ace of Stars v11: the Conjurer chasing the Ace of Stars around a custom 3D looping giant-card staircase over an infinite checkerboard">

A `65.00 s` (`1920x1080`, `24 fps`, `1,560` frames) original 2D cel & impossible-architecture animated short film with frame-locked procedural orchestral/foley sound, written and rendered completely from scratch by **Claude Opus 5.5** (`xhigh` for the initial build + `max` for the 3D hand-rig and per-pixel depth-buffer overhaul on **NVIDIA RTX PRO 6000 Blackwell**, 96 GB VRAM).

**Zero 3D packages or video frameworks** (no Blender, Unreal, Unity, Three.js, Remotion, or After Effects). **Zero external models, rigs, sprites, textures, or audio samples.** `ffmpeg` is used only for H.264/AAC encoding.

**Watch:** [`ace_of_stars_v11_share.mp4`](ace_of_stars_v11_share.mp4) (`30.7 MiB`, 1080p24 H.264 + AAC; archival `244.5 MiB` master SHA-256 recorded in [`generation.json`](generation.json)) · **Proof & measurements:** [`proof/`](proof/) · **Contact sheets:** [`contact_sheet_part1.jpg`](contact_sheet_part1.jpg) · [`contact_sheet_part2.jpg`](contact_sheet_part2.jpg) · **Metadata:** [`generation.json`](generation.json)

## Gallery (v11 — 1920×1080 @ 24 fps, Custom PyTorch CUDA + PyCairo Cel Pipeline)

| | | |
|---|---|---|
| <img src="stills/01_card_waterfall_5.0s.png" width="280" alt="5.0s: 3D playing-card waterfall arching cleanly from palm to cupped fingers through the per-pixel depth buffer"> | <img src="stills/02_glowing_helix_11.2s.png" width="280" alt="11.2s: Luminous 3D card helix interleaving in front of and behind the Conjurer's glowing ringed hands"> | <img src="stills/03_wave_ribbon_13.0s.png" width="280" alt="13.0s: 52-card serpentine ribbon gripped by articulated 3D skeletal hands"> |
| <img src="stills/04_card_loop_33.0s.png" width="280" alt="33.0s: Custom 3D giant-card staircase looping upside-down over the infinite checkerboard"> | <img src="stills/05_optical_tunnel_37.5s.png" width="280" alt="37.5s: Concentric red-and-indigo optical card-back tunnel plunge"> | <img src="stills/06_penrose_stairs_45.5s.png" width="280" alt="45.5s: Impossible Penrose staircase trapping the Conjurer beneath the Ace of Stars"> |

Full 32-frame timeline: [`contact_sheet_part1.jpg`](contact_sheet_part1.jpg) (0–32.5 s) · [`contact_sheet_part2.jpg`](contact_sheet_part2.jpg) (32.5–65.0 s).

## Per-Pixel 3D Hand–Card Depth Buffer Overhaul (v10 → v11)

Direct side-by-side comparison ([`proof/v10_vs_v11_hands.jpg`](proof/v10_vs_v11_hands.jpg), top row v10 / bottom row v11 at `4.5 s`, `8.0 s`, `10.0 s`, `11.5 s`, `13.0 s`, `18.5 s`):

<img src="proof/v10_vs_v11_hands.jpg" width="100%" alt="The Ace of Stars v10 (top) vs v11 (bottom): replacing flat 2D painter layering with a 2x-supersampled per-pixel 3D depth buffer and contact solver">

- **Supersampled per-pixel 3D depth buffer (`film/zbuf.py`):** Every hand is rasterized both in flat cel color and as an exact un-antialiased part-ID map whose analytic 3D capsules (finger/thumb phalanges, palm slab, rings, jewels) yield exact per-pixel depth. Playing cards are true 3D homography quads with GPU mip-mapped textures slotted pixel-by-pixel among the fingers, palms, and jewel glow across `0–24 s`.
- **3D contact solver & automated penetration audit (`film/grip.py`, `film/zcheck.py`):** Verified across all `672` frames (`0–28 s`, `14,348` card poses sampled on a `13×17` grid per card) with `0` penetrations above `0.75 px`.
- **Honest scope note:** Hands in the `36–56 s` second half retain v10's earlier layering; the full 2 fps decoded `0–24 s` audit strips are preserved in [`proof/`](proof/).

## Built From Scratch (`9,980` Lines of Python + `2,027`-Line Event Timeline = `12,007` Lines)

All `21` files inside [`film/`](film/) are the untouched v11 source snapshot:

| Component | Source | Verified Mechanism |
|---|---|---|
| Per-Pixel 3D Depth Buffer & Contact Solver | [`film/zbuf.py`](film/zbuf.py) (`578` L), [`film/grip.py`](film/grip.py) (`271` L), [`film/zcheck.py`](film/zcheck.py) (`290` L) | 2× supersampled PyTorch CUDA per-pixel depth compositor uniting analytic 3D finger/palm capsule depth maps with homography-warped mip-mapped 3D card quads, plus exact 3D hand-card clearance solver and automated penetration checker. |
| 3D Skeletal Cel Hands & Character Acting | [`film/hand.py`](film/hand.py) (`533` L), [`film/conjurer.py`](film/conjurer.py) (`656` L), [`film/act.py`](film/act.py) (`223` L), [`film/ace.py`](film/ace.py) (`128` L) | Articulated 3D skeletal hands projected onto flat cel ribbons, draped gravity-driven bell sleeves, spring-damped overlapping action (wrist drag, staggered index→pinky finger wave, swinging sleeves, hat/beard lag), and the animated Ace of Stars rig. |
| Op-Art Worlds, Impossible Stairs & Choreography | [`film/shots.py`](film/shots.py) (`2,612` L), [`film/shot_stairs.py`](film/shot_stairs.py) (`487` L), [`film/s2geo.py`](film/s2geo.py) (`426` L), [`film/s3geo.py`](film/s3geo.py) (`230` L), [`film/stairs3d.py`](film/stairs3d.py) (`185` L), [`film/bgs.py`](film/bgs.py) (`150` L), [`film/cards.py`](film/cards.py) (`131` L), [`film/penrose.py`](film/penrose.py) (`124` L), [`film/core.py`](film/core.py) (`192` L), [`film/post.py`](film/post.py) (`71` L) | Supersampled GPU op-art backgrounds, procedural 52-card face/back textures, custom 3D looping giant-card staircase engine with affine-textured treads, Penrose impossible-stairs geometry, and full `1,560`-frame choreography. |
| Blind-Synthesized D Hijaz Score & Foley | [`film/sound.py`](film/sound.py) (`2,607` L), [`film/events.json`](film/events.json) (`2,027` L) | Pure NumPy + SciPy 48 kHz / 24-bit stereo sound engine: 120 BPM score in D Hijaz (Karplus-Strong double-course oud & pizzicato, darbuka, riq, breathy ney, Shepard-tone endless staircase, bassoon pair), two FDN reverbs, sidechain ducking, and frame-locked cartoon foley mastered to `-16.0 LUFS` / `-2.2 dBFS` true peak. |
| Frame Renderer & Deterministic Build | [`film/render.py`](film/render.py) (`70` L), [`film/encode.py`](film/encode.py) (`16` L), [`make_film.sh`](make_film.sh) | Multiprocess GPU/Cairo frame renderer piping raw RGB24 frames + WAV directly to `ffmpeg` (`libx264`, CRF 14, `-tune animation`, AAC 320 kbps). |

## Verification & Proof (`proof/`)

- **v10 → v11 hand-card comparison:** [`proof/v10_vs_v11_hands.jpg`](proof/v10_vs_v11_hands.jpg)
- **2 fps decoded `0–24 s` audit strips:** [`proof/debug_0_9s.jpg`](proof/debug_0_9s.jpg) · [`proof/debug_9_18s.jpg`](proof/debug_9_18s.jpg) · [`proof/debug_18_24s.jpg`](proof/debug_18_24s.jpg)
- **Audio spectrogram:** [`proof/sound_spectrogram.png`](proof/sound_spectrogram.png)
- **Full `ffprobe` + EBU R128 loudness dump:** [`proof/diagnostics.txt`](proof/diagnostics.txt)
- **Token usage log (v9–v11 overhaul passes):** [`proof/token_usage.json`](proof/token_usage.json)
- **File checksums:** [`proof/SHA256SUMS.txt`](proof/SHA256SUMS.txt)

## Reproducing Locally (Linux + CUDA GPU)

```bash
pip install numpy scipy soundfile pillow opencv-python pycairo torch
bash make_film.sh
```
