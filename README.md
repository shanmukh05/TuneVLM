# TuneVLM — Multimodal Strudel Music Generation (Gemma 4 12B)

> **V1 Archive:** The original LFM3-1.7B text-only Strudel pipeline is preserved on branch `tunelm-v1`.

TuneVLM is a multimodal data preparation, verification, QA, and finetuning repository for training **Gemma 4 12B Unified** to compose executable **[Strudel](https://strudel.cc/)** live-coding music from **Text**, **Multi-Turn Edits**, **Images**, **Silent 1 FPS Videos**, and **Mixed Image+Video+Text** inputs.

## Key Capabilities
- **Two-Phase Data Pipeline:**
  - **Phase A (`tunevlm data prepare`):** Zero Gemini spend. Smart intro-trimming & bar-aligned **20s–40s** audio slicing (Slakh2100, `JamendoMaxCaps`, FMA Large, + 30% Open T2M), 95% realistic image curation (`Unsplash Lite`, `Pexels Sharp`, `SUN397`, `Google DOCCI`, `EmoSet-118K`) with Open VLM captioning & pluggable `MiniMax-Music3` / `ACE-Step 1.5` synthesis on Modal, and `VidMuse` smart `PySceneDetect` scene-boundary clipping + GPU `htdemucs` vocal stripping.
  - **Phase B (`tunevlm data generate`):** Gemini 4 Neon / Carbon teacher distillation with 95% implicit caching on [assets/strudel_llms.txt](assets/strudel_llms.txt), resumable mini-batches (`50–100` rows), 6 realistic user prompt personas, exact per-sample USD cost accounting, and an automated **multimodal audio-feedback refinement loop** (`max_refinement_loops`).
- **Pure-Node Strudel Verifier & Superdough WAV Renderer:** Fast credential-free AST/runtime verification ([verifier/runtime.mjs](verifier/runtime.mjs)) and offline 48 kHz WAV synthesis ([verifier/render.mjs](verifier/render.mjs)) with zero Chromium overhead.
- **Modal-First Storage & Private HF Versioning:** Heavy model weights and raw media live on persistent Modal Volumes (`src/tunevlm/modal_apps/data_jobs.py`), while compact audio-stripped student splits publish to a private Hugging Face Dataset repo.
- **Advanced Multimodal Dataset Viewer & QA Studio (`tunevlm data viewer`):** Synchronized Original vs. Strudel dual-waveform A/B playback, on-demand WAV rendering, 1 FPS video filmstrip with `PySceneDetect` cut markers, clickable metric histograms, round-to-round code/metric diffs, and keyboard-driven QA verdicts.

## Quick Start
See the full guide in [docs/v2-data-pipeline.md](docs/v2-data-pipeline.md).

```bash
uv pip install -e ".[all]"
npm ci && npm run check:verifier

# 1. Phase A: Prepare samples on Modal ($0 Gemini spend)
tunevlm data prepare --stage 1a --tier smoke --modal
tunevlm data prepare --stage 2a --tier smoke --modal
tunevlm data prepare --stage 2b --tier smoke --modal

# 2. Inspect samples in the Multimodal Dataset QA Studio
tunevlm data viewer --data-root datasets/v2 --modal-volume tunelm-v2-data

# 3. Project Gemini 4 Batch costs before Phase B
tunevlm data costs --dry-run-all --tier mvp --model gemini-4-neon --mode batch
```
