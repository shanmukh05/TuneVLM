---
title: Code2Music-Omni Dataset QA Studio
emoji: 🎵
colorFrom: blue
colorTo: purple
sdk: docker
app_port: 7860
suggested_hardware: cpu-basic
pinned: false
short_description: Interactive Code2Music-Omni v2.1 & TuneVLM QA Studio
---

# Code2Music-Omni · Dataset QA Studio

Interactive read-only explorer for the **Code2Music-Omni** multimodal dataset (`text`, `4-turn edits`, `images`, `1 FPS silent video with scene cuts`, and `unlabeled RL prompts`).

## Features
- **Zero-disk Hugging Face streaming:** Syncs only lightweight stage metadata on startup and streams images, 1 FPS video frames, and reference audio directly from the Hugging Face dataset repository over HTTPS byte ranges.
- **Synchronized A/B WebAudio player:** Instant live switching between original audio and rendered Strudel WAVs, plus on-demand pure-Node Superdough rendering and an embedded Strudel REPL.
- **Interactive analytics & diffs:** Filterable histograms (fidelity, duration, chroma, tempo error, cut sync), round-to-round refinement diffs, edit `v1 → v2` diffs, composer reasoning traces, and full provenance metadata.

## Space Configuration (Environment Variables & Secrets)
- `HF_DATASET_REPO` *(Variable, default: `tensorfiend/code2music-omni`)* — Target Hugging Face dataset repository ID.
- `TUNEVLM_VIEWER_READ_ONLY` *(Variable, default: `1`)* — Disables review mutation endpoints for public browsing.
- `TUNEVLM_VIEWER_ALLOW_RENDER` *(Variable, default: `1`)* — Enables on-demand Node.js Superdough WAV synthesis.
- `HF_TOKEN` *(Secret, optional)* — Required only while `HF_DATASET_REPO` is private; omit once the dataset is public.
