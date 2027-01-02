# TuneVLM — Multimodal Strudel Music Generation (Gemma 4 12B)

[Try TuneVLM](https://tinkerability.com/tunevlm)

> **V1 Archive:** The original LFM3-1.7B text-only Strudel pipeline lives in the separate `TuneLM` repository.

TuneVLM is an end-to-end multimodal data curation, verification, QA, post-training, and evaluation repository for training **[`google/gemma-4-12B-it`](https://huggingface.co/google/gemma-4-12B-it)** to compose executable **[Strudel](https://strudel.cc/)** live-coding music from **Text Briefs**, **4-Turn Edits**, **Photographs/Artwork**, and **Silent 1 FPS Videos with Scene Cuts**.

## Highlights (v2.0 Completed · v2.1 Visual Grounding Rebuild In Progress)
- **Three-Stage Post-Training (`tunevlm train`):**
  - **Stage 1 SFT (`6,262` rows):** Text + 4-turn edits with strict final-assistant-turn loss masking, bf16 LoRA (`r=32, alpha=64`, `1.08%` trainable params), and Liger fused cross-entropy.
  - **Stage 2 Multimodal SFT (`4,560` rows):** Images + 1 FPS silent videos + `40%` Stage 1 replay, merged to bf16.
  - **Stage 3 Audio-Reward GRPO (`1,499` unlabeled prompts, `200` steps on `2× H100` w/ TRL vLLM server):** Renders live 20s WAV rollouts via pure-Node Superdough and optimizes CLAP + Audiobox Aesthetics + EmbeddingGemma-2 visual-audio sim + video cut sync.
  - **Headline v2.0 Benchmark Lift (200-sample Frozen Eval, 1-shot, 16k budget):** Healthy audio rendering jumps **`9.5% → 89.5%`** (`93.5%` compile, `100%` edit compile, `93.3%` image healthy), Audiobox `CE 6.81 / PQ 7.65`, video cut sync `39.4 ms`, and **`0.2971` CLAP** on 120-prompt MusicPrefs (beating `MusicGen-Small` `0.2841` and all TuneLM V1 baselines). Final v2.0 checkpoint published at `tensorfiend/tunevlm-gemma4-12b`.
- **Two-Phase Data Pipeline (`tunevlm data`) with v2.1 Grounding Upgrades:**
  - **Phase A (`tunevlm data prepare` — `$0` API on Modal):** Bar-aligned 20–40s audio slicing (`Slakh2100`, `JamendoMaxCaps`, `FMA Large`, + `10%` Open T2M), 95% realistic image curation (`Unsplash Lite`, `Pexels Sharp`, `SUN397`, `COCO`, `EmoSet-118K`, `5% WikiArt`), 100% diverse HD Pexels videos, batched `Qwen2.5-VL-7B` captioning (`bs=8` images / `bs=4` videos, SDPA, tempo/key de-biased), and batched `Stable Audio 3 Medium` (`bs=4`, `~3.6s/track`) + `htdemucs` purity gating.
  - **Phase B (`tunevlm data midi` + `tunevlm data generate`):** Step-0 `MuScriptor-large` MIDI guide on Modal `L40S` → Step-1 `gemini-4-hydrogen (low)` Batch distillation with warm full-stage prefix caching → Step-2 `gemini-3.8-flash` Batch enrichment with **attached image / 6 video keyframes** for concrete pixel-grounded `<thought>` traces and `70%` unguided visual prompts.
- **Pure-Node Strudel Verifier & Superdough WAV Renderer:** Credential-free Acorn AST + `@strudel/*` runtime + `UNUSED_VOICE` dead-stem verification ([verifier/runtime.mjs](verifier/runtime.mjs), [src/tunevlm/strudel/verifier.py](src/tunevlm/strudel/verifier.py)) and offline WAV synthesis ([verifier/render.mjs](verifier/render.mjs)) with zero headless browser overhead.
- **Multimodal Trials, Dual Benchmarks & QA Studio:** Local trial runner ([scripts/run_trials.py](scripts/run_trials.py), [scripts/score_videos.py](scripts/score_videos.py)) for testing unseen text/images/videos (MP3 + muxed video), vLLM-accelerated Frozen & MusicPrefs evaluation (`tunevlm eval`), and interactive **Dataset QA Studio** (`tunevlm data viewer`).

## Documentation
- **Data Pipeline & v2.1 Architecture:** [docs/v2-data-pipeline.md](docs/v2-data-pipeline.md)
- **Full-Tier Production Runbook:** [docs/full-run-guide.md](docs/full-run-guide.md)
- **Gemma 4 12B Post-Training, GRPO & Benchmark Guide:** [docs/v2-posttraining-guide.md](docs/v2-posttraining-guide.md)

## Quick Start
```bash
uv sync --frozen --extra all
npm ci && npm run check:verifier

# 1. Phase A: Prepare samples on Modal ($0 Gemini spend)
.venv/bin/tunevlm data prepare --stage 1a --tier smoke --modal
.venv/bin/tunevlm data prepare --stage 2a --tier smoke --modal
.venv/bin/tunevlm data prepare --stage 2b --tier smoke --modal

# 2. Inspect samples or eval predictions in the Multimodal Dataset QA Studio
.venv/bin/tunevlm data viewer --data-root datasets --modal-volume tunelm-v2-data

# 3. Project Gemini Batch costs before Phase B
.venv/bin/tunevlm data costs --dry-run-all --tier mvp --mode batch

# 4. Run multimodal trials (text + images + silent videos -> Strudel JS + MP3 + scored MP4)
.venv/bin/python scripts/run_trials.py --modality all --model grpo_200
```
