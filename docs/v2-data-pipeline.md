# TuneVLM — Multimodal Dataset Generation & QA Guide

TuneVLM builds a clean, audio-stripped multimodal dataset (**Text**, **Multi-Turn Edits**, **Image**, **Silent 1 FPS Video**, and **Unlabeled GRPO RL**) for finetuning **[`google/gemma-4-12B`](https://huggingface.co/google/gemma-4-12B)** to compose executable **[Strudel](https://strudel.cc/)** live-coding music.

To keep costs predictable and quality inspectable before spending Gemini API tokens, the pipeline is strictly split into **two decoupled phases**:
- **Phase A (`tunevlm data prepare`) — Sample Acquisition, Smart Clipping, VLM Grounding & Batched Open Synthesis (\$0 Gemini API spend):** Runs on **Modal** (`L4` GPUs + CPU workers, zero Vast.ai). Acquires and cleans real audio/images/videos, trims dead/noisy intros into bar-aligned **20s–40s** clips, runs `PySceneDetect` + strict `htdemucs` vocal/continuity gating, clusters with [`google/embeddinggemma-2`](https://huggingface.co/google/embeddinggemma-2), captions images & videos with [`Qwen/Qwen2.5-VL-7B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct), and synthesizes studio-grade instrumentals in mini-batches (`batch_size=4`) with **[`stabilityai/stable-audio-3-medium`](https://huggingface.co/stabilityai/stable-audio-3-medium)**.
- **Phase B (`tunevlm data midi` + `tunevlm data generate`) — 3-Step MIDI-Guided Strudel Distillation & Separate Enrichment:** Runs once Phase A samples are verified in the **Dataset QA Studio**:
  1. **Step 0 — GPU MIDI Transcription (`tunevlm data midi`, `$0` API):** [`MuScriptor/muscriptor-large`](https://huggingface.co/MuScriptor/muscriptor-large) on Modal `L40S` transcribes every WAV to `media/midi/<sample_id>.mid` and runs [`src/tunevlm/data/common/midi_sheet.py`](../src/tunevlm/data/common/midi_sheet.py) to save the phase-aligned **Path B v2** duration (`@n`) & audio-accent guide `media/midi/<sample_id>.txt`, auto-pushing both to HF `code2music-omni`.
  2. **Step 1 — Freeform Strudel Generation (`gemini-4-neon`, `low` Batch):** Receives the attached audio + Path B v2 MIDI `.txt` sheet + ~92% cached [`assets/strudel_llms.txt`](../assets/strudel_llms.txt) and outputs clean executable Strudel JS (with optional `r1` repair at `low` thinking if needed).
  3. **Step 2 — Separate Enrichment (`gemini-3.8-flash`, `low` Batch, 4× cheaper than Neon):** Receives verified Strudel JS + metadata (no `strudel_llms.txt`) and writes composer `<think>` reasoning + diverse user prompts / complementary / director text (`~$225` total API for 5,300 audio tracks + 1,200 edits in Batch).

> **Interactive Draw.io Visuals:** Every diagram below is saved as a standard **`.drawio.svg`** file inside [`docs/diagrams/`](diagrams/) — it renders natively in GitHub/Markdown preview **and** opens directly in [app.diagrams.net](https://app.diagrams.net/) or the VS Code Draw.io extension for editing.
>
> **Ready to launch `--tier full`?** Follow the ordered, copy-pasteable production checklist in [`docs/full-run-guide.md`](full-run-guide.md).

---

## 1. End-to-End Architecture

![TuneVLM End-to-End Two-Phase Architecture](diagrams/00_end_to_end_architecture.drawio.svg)

### Repository & Configuration Map

| Path | Purpose |
| :--- | :--- |
| [`configs/data/base.yaml`](../configs/data/base.yaml) | Shared paths, Modal volumes/GPUs, Private HF repo (`code2music-omni`, auto-push on `full`), 20–40s audio rules, Gemini 4 defaults, verification gates. |
| [`configs/data/pricing.yaml`](../configs/data/pricing.yaml) | Exact token rates for `gemini-4-neon`, `gemini-3.8-flash`, `gemini-4-hydrogen`, and `gemini-4-carbon` (Standard vs. Batch, cached vs. uncached, output+thinking) + dry-run budget estimator. |
| [`configs/data/01_text_to_strudel.yaml`](../configs/data/01_text_to_strudel.yaml) … [`07_pack_splits.yaml`](../configs/data/07_pack_splits.yaml) | Independent per-stage configs split into `sample_prep:` (Phase A) and `teacher_gen:` (Phase B). |
| [`prompts/`](../prompts/) | Modular prompt templates: `system_transcribe_rules.md` (Path B v2 Ear-First Fit + MIDI Guide), `system_enrich_rules.md`, per-stage Call-1/Call-2/Refine prompts (`wf_a`–`wf_c`, `wf_1b`, `wf_3a`), and Phase A VLM briefs. |
| [`assets/strudel_llms.txt`](../assets/strudel_llms.txt) | Immutable Strudel reference (Parts 1–6 official docs + Part 7 verified TuneVLM sound/bank/`gm_*` catalog) prepended to every Call-1 request for ~94% implicit caching. |
| [`verifier/`](../verifier/) & [`src/tunevlm/strudel/`](../src/tunevlm/strudel/) | Pure-Node Acorn AST + `@strudel/*` runtime verifier and offline `node-web-audio-api` + `superdough` WAV renderer (no headless Chromium). |
| [`src/tunevlm/data/`](../src/tunevlm/data/) | Per-stage pipelines (`text_to_strudel`, `strudel_edits`, `image_to_strudel`, `video_to_strudel`, `rl_pool`, `pack`) + shared engine in [`common/`](../src/tunevlm/data/common/) (including [`midi_sheet.py`](../src/tunevlm/data/common/midi_sheet.py)). |
| [`src/tunevlm/modal_apps/`](../src/tunevlm/modal_apps/) | Modal GPU compute apps: [`data_jobs.py`](../src/tunevlm/modal_apps/data_jobs.py) (Phase A + HF sync) and [`muscriptor_jobs.py`](../src/tunevlm/modal_apps/muscriptor_jobs.py) (Phase B Step 0 `MuScriptor-large` on `L40S`). |
| [`src/tunevlm/viewer/`](../src/tunevlm/viewer/) | **Dataset QA Studio** (FastAPI + A/B dual-waveform audio player + 1 FPS filmstrip + Phase A purity metrics + persistent QA tagging). |

---

## 2. Decoupled Storage Strategy (Laptop vs. Modal vs. Private HF `code2music-omni`)

Heavy model weights (`Stable Audio 3 Medium`, `Qwen2.5-VL-7B`, `EmbeddingGemma 2`, `htdemucs`, `CLAP`, `MERT`, `Audiobox`) and raw/intermediate media stay on **Modal Volumes**, keeping local laptop disk usage minimal (QA Studio streams media with **zero bulk download** directly over HTTPS from Private HF via `--hf-repo code2music-omni`, or lazily from Modal via `--modal-volume tunelm-v2-data`).

To keep datasets versioned and avoid long-term Modal storage costs, **Phase A samples** and **Phase B Strudel generations** are stored in **decoupled folders** inside Private Hugging Face Dataset repo **`code2music-omni`** and joined 1:1 by `sample_id`:

```text
<your-hf-username>/code2music-omni (Private HF Dataset Repo)
├── samples/                              # Phase A — auto-pushed after every `--tier full` stage run (or `--push-hf`)
│   ├── 01_text_to_strudel/               # manifest.parquet + media/audio/ (clean 20-40s WAVs)
│   ├── 03_image_to_strudel/              # manifest.parquet + media/images/ (512px) + media/audio/
│   ├── 04_video_to_strudel/              # manifest.parquet + media/frames/ (1 FPS 512px) + media/clean_audio/
│   └── 06_rl_pool/                       # manifest.parquet + unlabeled RL pool assets
├── strudel/                              # Phase B — Gemini 4 outputs & QA reviews (mapped 1:1 via sample_id)
│   ├── 01_text_to_strudel/               # candidates.jsonl + qa_reviews.jsonl + batch_state.jsonl
│   ├── 02_strudel_edits/                 # manifest.parquet + candidates.jsonl + qa_reviews.jsonl
│   ├── 03_image_to_strudel/
│   └── 04_video_to_strudel/
├── packed/                               # Stage 07 — audio-stripped Gemma 4 12B training splits
│   ├── train_sft_stage1.jsonl
│   ├── train_sft_stage2.jsonl
│   ├── rl_pool_stage3.jsonl
│   ├── eval_frozen.jsonl
│   ├── dataset_summary.json
│   └── media/                            # Compact 512px images + 1 FPS frames ONLY (zero reference audio)
└── cost_ledger.jsonl                     # Append-only per-sample USD cost ledger across all stages
```

---

## 3. Open Text-to-Music Backend Selection

All Phase A synthesis stages default to batched **`stabilityai/stable-audio-3-medium`** (`batch_size=4`, 8 steps, `chunked_decode=True`, 44.1 kHz stereo on Modal `L4`) based on official benchmarks ([arXiv:2605.17991](https://arxiv.org/abs/2605.17991), Table 7 — 20s instrumental) and our live Modal smoke audits:

| Backend Flag (`--t2m-backend`) | Model | 20s FAD (↓) | 20s CLAP (↑) | Modal GPU & Measured Speed | Notes |
| :--- | :--- | :---: | :---: | :--- | :--- |
| `stable_audio_3_medium` *(default)* | [`stabilityai/stable-audio-3-medium`](https://huggingface.co/stabilityai/stable-audio-3-medium) (`1.4B` + `SAME-Large`) | **`0.163`** | **`0.392`** | `L4` (`$0.80/hr`), **`~3.6s/track`** (`bs=4`, incl. Demucs + slice) | Best instrumental fidelity, cleanest studio mix, zero vocals (`m/v` up to `1,156×`), `<$5` Full run. |
| `stable_audio_3_small` | [`stabilityai/stable-audio-3-small-music`](https://huggingface.co/stabilityai/stable-audio-3-small-music) (`433M` + `SAME-Small`) | `0.196` | `0.376` | `L4` / CPU | Lightweight on-device fallback; lower FAD/CLAP than `medium`. |
| `minimax_music3` | [`MiniMaxAI/MiniMax-Music3`](https://huggingface.co/MiniMaxAI/MiniMax-Music3) (`11B+`) | — | — | `A100-40GB` (`$2.10/hr`), `~60s/track` (unbatched) | Strong long-form arcs, but ~35× costlier (`~$180` Full) and song/vocal-biased. |
| `ace_step_1_5` | [`ACE-Step/acestep-v15-xl-turbo`](https://huggingface.co/ACE-Step/Ace-Step1.5) (`4B` DiT) | — | — | `L4`, `~7.7s/track` (`bs=4`) | Fast & MIT-licensed, but lower audio fidelity than Stable Audio 3 Medium. |

---

## 4. Stage-by-Stage Workflows & Draw.io Visuals

### Stages 1A (`01_text_to_strudel`) & 1B (`02_strudel_edits`)

![Stages 1A and 1B Workflow](diagrams/01_stage_1a_1b_text_edits.drawio.svg)

- **Stage 1A ([`01_text_to_strudel.yaml`](../configs/data/01_text_to_strudel.yaml)) — Smoke: 10 · MVP: 360 (~1,080 rows) · Full: 1,400 (~4,200 rows):**
  - **90% Real Human Instrumentals:**
    - `30%` **Slakh2100** via [`J1mmymm/MIMuT_Data_v2`](https://huggingface.co/datasets/J1mmymm/MIMuT_Data_v2) (`mix.flac` selective pull)
    - `40%` **JamendoMaxCaps** via [`amaai-lab/JamendoMaxCaps`](https://huggingface.co/datasets/amaai-lab/JamendoMaxCaps) (direct `pyarrow` shard streaming + `ffmpeg` decode, strictly instrumental)
    - `20%` **FMA Large** via [FMA](https://github.com/mdeff/fma) parallel `remotezip` HTTP range pulls (`instrumentalness >= 0.75`, max 2/artist)
  - **10% Open T2M Supplement:** Real purely-instrumental captions sampled **`40%` [`amaai-lab/MidiCaps`](https://huggingface.co/datasets/amaai-lab/MidiCaps)**, **`30%` [`google/MusicCaps`](https://huggingface.co/datasets/google/MusicCaps)**, and **`30%` [`amaai-lab/MusicBench`](https://huggingface.co/datasets/amaai-lab/MusicBench)** (deduplicated by `ytid`), synthesized with batched **`Stable Audio 3 Medium`** on Modal `L4`.
  - **Smart Slicing ([`smart_slice.py`](../src/tunevlm/data/text_to_strudel/smart_slice.py)):** Trims dead/spoken intros (up to 25s), beat-tracks downbeats, snaps clean **20s–40s** even-bar phrases (`8/12/16/20` bars), and enforces `htdemucs` vocal ratio (`>= 0.85`).
- **Stage 1B ([`02_strudel_edits.yaml`](../configs/data/02_strudel_edits.yaml)) — Smoke: 10 · MVP: 300 · Full: 1,200 multi-turn pairs:**
  - Blends **35% harvested real Stage 1A Round 0 → Fixed repair pairs** with **65% deterministic AST corruptions** (`strip_form_mask`, `harsh_filter_mix`, `wrong_tempo`, `thin_arrangement`, `syntax_or_sound_bug`). Requires verified audio/compile improvement between `v1` and `v2`.

```bash
# Phase A — Stage 1A on Modal (default: batched Stable Audio 3 Medium on L4)
tunevlm data prepare --stage 1a --tier smoke --modal
tunevlm data prepare --stage 1a --tier full --modal   # auto-pushes samples/01_text_to_strudel/ to code2music-omni
```

---

### Stage 2A (`03_image_to_strudel`) — Realistic Photography + VLM + Batched SA3 Medium

![Stage 2A Image-to-Strudel Workflow](diagrams/02_stage_2a_image.drawio.svg)

- **Config:** [`03_image_to_strudel.yaml`](../configs/data/03_image_to_strudel.yaml) — **Smoke: 10 · MVP: 600 · Full: 2,100 pairs**
- **95% Realistic Photography + 5% Optional Art (6 HF Sources):**
  - `15%` [`1aurent/unsplash-lite`](https://huggingface.co/datasets/1aurent/unsplash-lite)
  - `15%` [`opendiffusionai/pexels-janpf-sharp`](https://huggingface.co/datasets/opendiffusionai/pexels-janpf-sharp)
  - `25%` [`1aurent/SUN397`](https://huggingface.co/datasets/1aurent/SUN397) (397 scene categories)
  - `20%` [`detection-datasets/coco`](https://huggingface.co/datasets/detection-datasets/coco) (candid everyday photos)
  - `20%` [`Woleek/EmoSet-118K`](https://huggingface.co/datasets/Woleek/EmoSet-118K) (8 visual emotion buckets)
  - `5%` [`huggan/wikiart`](https://huggingface.co/datasets/huggan/wikiart)
- **GPU Pipeline on Modal `L4`:**
  1. Laplacian sharpness (`>= 35.0`) + aspect filter (`0.4–2.5`) + compact `512px` JPEG export.
  2. [`google/embeddinggemma-2`](https://huggingface.co/google/embeddinggemma-2) stratified diversity clustering (`150` clusters, `min_dedup_dist: 0.08`).
  3. [`Qwen/Qwen2.5-VL-7B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) with [`vlm_image_to_music_brief.md`](../prompts/vlm_image_to_music_brief.md) — emits **`image_summary` first** (forcing visual grounding) before choosing a diverse genre, BPM, key, instruments, and natural-language `music_prompt`.
  4. Batched **`Stable Audio 3 Medium`** (`batch_size=4`, `~3.58s/track`) + strict `htdemucs` zero-vocal gate (`m/v >= 2.2`).
  5. Cross-modal `EmbeddingGemma 2` image–audio alignment filter (drops bottom `15%`; smoke verified `0.722–0.795` sim and `10` distinct genres across `10` photos).

```bash
tunevlm data prepare --stage 2a --tier smoke --modal
tunevlm data prepare --stage 2a --tier full --modal   # auto-pushes samples/03_image_to_strudel/ to code2music-omni
```

---

### Stage 2B (`04_video_to_strudel`) — Hybrid 60% Diverse Pexels + 40% Strict VidMuse

![Stage 2B Hybrid Video-to-Strudel Workflow](diagrams/03_stage_2b_video.drawio.svg)

- **Config:** [`04_video_to_strudel.yaml`](../configs/data/04_video_to_strudel.yaml) — **Smoke: 10 · MVP: 200 · Full: 800 clips**
- **60% Diverse Real-World Pexels Videos ([`acquire_pexels.py`](../src/tunevlm/data/video_to_strudel/acquire_pexels.py)):**
  - Streams `20s–65s` SFW metadata from **`60%` [`jovianzm/Pexels-400k`](https://huggingface.co/datasets/jovianzm/Pexels-400k)** + **`40%` [`ITOCJ/pexelvideos`](https://huggingface.co/datasets/ITOCJ/pexelvideos)**, deduplicates by Pexels `video_id`, and **clusters cleaned `title + description` via `EmbeddingGemma 2` (`mode="text"`) BEFORE downloading any MP4s** so every scenario is distinct.
  - Downloads only selected MP4s from `pexels.com/download/video/<id>`, runs `PySceneDetect` + extracts 1 FPS `512px` frames, prunes raw MP4s immediately.
  - Captions 6 sequential keyframes + scenario text + cut list via `Qwen2.5-VL-7B` ([`vlm_video_to_music_brief.md`](../prompts/vlm_video_to_music_brief.md)) → synthesizes studio-grade instrumentals with batched **`Stable Audio 3 Medium`** (`bs=4`, `~4.7s/track`) → syncs audio length 1:1 with 1 FPS frames → drops bottom 15% on `EmbeddingGemma 2` Video–Audio similarity.
- **40% Strictly Filtered VidMuse ([`video_to_strudel/pipeline.py`](../src/tunevlm/data/video_to_strudel/pipeline.py)):**
  - Pulls [`HKUSTAudio/VidMuse-V2M-Dataset`](https://huggingface.co/datasets/HKUSTAudio/VidMuse-V2M-Dataset) (`V2M-bench` MP4+WAV pairs on HF for `smoke`/`mvp`; `V2M-20k` + cookies for `full`).
  - **Strict Low-Demucs-Change & Continuity Gate** (rejects noisy dialogue/explosion trailers that sound hollow after Demucs):
    - `clean_energy_retention >= 0.995` (`< 0.5%` RMS removed by Demucs — virtually zero dialogue/voiceover change)
    - `music_to_vocal_ratio >= 3.0` (smoke verified **`35.8–869.2`**)
    - `quiet_frame_fraction <= 0.15` (rejects trailer dialogue/silence holes; smoke verified **`3.6%–12.1%`**)
    - `harmonic_ratio >= 0.30` via `librosa.effects.hpss` (rejects SFX-only trailers)
  - [`smart_clip.py`](../src/tunevlm/data/video_to_strudel/smart_clip.py) snaps BOTH clip edges onto real `PySceneDetect` cuts (`20–40s`, `2–10` internal cuts), extracts 1 FPS frames, and clusters via `EmbeddingGemma 2`.

```bash
tunevlm data prepare --stage 2b --tier smoke --modal
tunevlm data prepare --stage 2b --tier full --modal   # auto-pushes samples/04_video_to_strudel/ to code2music-omni
```

---

### Stage 3A (`06_rl_pool`), Phase B Refinement & Stage 07 Pack

- **Stage 3A ([`06_rl_pool.yaml`](../configs/data/06_rl_pool.yaml)) — Smoke: 15 · MVP: 400 · Full: 1,500:** Unlabeled GRPO RL pool (`50%` disjoint [Song Describer](https://github.com/mulab-mir/song-describer-dataset) text prompts + `30%` held-out 2A images + `20%` held-out 2B silent videos), guaranteed zero `artist_id`/`seed_id` overlap with SFT.
- **Phase B Audio-Feedback Refinement Engine:**
  - Every rendered Strudel WAV is scored across **Audio Health** (`rms_dbfs`, `peak_dbfs`, `clip_ratio`, `silence_ratio`), **Tempo/Groove** (`bpm_error_pct <= 5%`, `onset_env_corr`), **Arrangement Arc** (`energy_env_corr`), **Harmony** (`chroma_cosine >= 0.55`), **Spectral Balance** (`band_energy_l1_db`), **Video Cut Sync** (`cut_onset_delta_ms <= 250ms`), optional GPU **Neural Scorers** (`LAION-CLAP`, [`m-a-p/MERT-v1-330M`](https://huggingface.co/m-a-p/MERT-v1-330M), `Audiobox Aesthetics`), and **Zero-Audio-Leak** regex guardrails.
  - Any sample below `composite >= 0.65` automatically loops back to Gemini 4 with **BOTH original WAV + rendered Strudel WAV + structured diagnostics** for up to `max_refinement_loops` (`2`) fixes.
- **Stage 07 Student Packing ([`07_pack_splits.yaml`](../configs/data/07_pack_splits.yaml)):** Strips all reference audio, drops QA Studio `rejected` rows, verifies zero `artist_id`/`seed_id` leakage across splits, mixes `40%` Stage 1 replay into Stage 2, and writes `train_sft_stage1.jsonl`, `train_sft_stage2.jsonl`, `rl_pool_stage3.jsonl`, and `eval_frozen.jsonl` (150 balanced samples).

---

## 5. Setup & CLI Cheat Sheet

### Local Environment & Credentials
```bash
uv pip install -e ".[all]"
npm ci && npm run check:verifier
modal setup
```
Store `HF_TOKEN` (must have accepted gated access on `stabilityai/stable-audio-3-medium`) and `GEMINI_API_KEY` in `.env.local` (automatically forwarded into Modal containers via `modal.Secret.from_dict`).

### Phase A (Modal, \$0 Gemini Spend) & QA Studio Inspection
```bash
# Prepare any stage on Modal (default backend: batched stable_audio_3_medium on L4)
tunevlm data prepare --stage 1a --tier smoke --modal
tunevlm data prepare --stage 2a --tier smoke --modal
tunevlm data prepare --stage 2b --tier smoke --modal
tunevlm data prepare --stage 3a --tier smoke --modal

# Force-push any non-full tier's samples to Private HF repo `code2music-omni`
tunevlm data prepare --stage 2b --tier mvp --modal --push-hf

# Launch QA Studio directly from Private HF `code2music-omni` (zero bulk download — metadata only, streams media over HTTPS)
tunevlm data viewer --hf-repo code2music-omni

# Or launch QA Studio locally with lazy Modal Volume media streaming (useful for in-progress stages)
tunevlm data viewer --data-root datasets/v2 --modal-volume tunelm-v2-data
```
Inside QA Studio (`http://127.0.0.1:8420`):
- `--hf-repo code2music-omni` downloads only lightweight metadata (`manifest.parquet`, `*.jsonl`, `cost_ledger.jsonl`) into `.cache/viewer-hf-meta/code2music-omni/` and streams WAVs, images, and 1 FPS video frames directly over authenticated HTTPS (`HF_TOKEN`) with HTTP `Range` / `206` seeking — works even after cleaning up the Modal Volume. Restart the command to pick up newly pushed stages.
- View the **Phase A Audio & Video Purity Metrics** strip on every sample (`Demucs Retention %`, `Silence Holes %`, `Harmonicity`, `Music/Vocal Ratio`, `Scene Cuts`, `Image/Video–Audio Sim`, `Loudness`, `T2M Model`) and stage-wide ranges in the **📊 Analytics** drawer.
- Hotkeys: `j`/`k` next/prev, `Space` play/pause, `a`/`b` live A/B track toggle, `1`/`2`/`3` Approve/Flag/Reject, `?` shortcuts.

### Phase B (Step 0 MuScriptor MIDI → Step 1 Neon Med → Step 2 3.8 Flash Low), Packing & HF Publishing
```bash
# 0. Step 0: Transcribe stage WAVs to MIDI on Modal L40S (`MuScriptor-large`, $0 API)
tunevlm data midi --stage 1a
tunevlm data midi --stage 2a
tunevlm data midi --stage 2b

# 1. Dry-run Gemini API spend projection ($0 API calls; Neon Step 1 + 3.8 Flash Step 2)
tunevlm data costs --dry-run-all --tier full --mode batch

# 2. Realtime smoke test, then sharded Batch API runs (Step 1 Neon Med -> Step 2 3.8 Flash Low)
tunevlm data generate --stage 1a --tier smoke --mode realtime --limit 5
tunevlm data generate --stage 1a --tier full --mode batch
tunevlm data generate --stage 1a --tier full --poll-only

# 3. Derived stage 1B (after 1A completes Phase B)
tunevlm data prepare --stage 1b --tier full && tunevlm data generate --stage 1b --tier full --mode batch

# 4. Pack audio-stripped Gemma 4 12B splits & publish to `code2music-omni`
tunevlm data pack --tier full
tunevlm data publish --modal --stage 2b --phase samples   # push decoupled samples/<stage>/
tunevlm data publish --modal --stage 2b --phase strudel   # push decoupled strudel/<stage>/
tunevlm data publish --modal --phase packed               # push packed/ + all strudel/ + cost_ledger.jsonl
```

---

## 6. Estimated Full-Tier Modal Compute Budget (`10,000` Final Rows)

Measured from our live Modal `L4` (`~$1.20/hr` incl. 8 CPU / 32 GB RAM) and CPU (`~$0.55/hr`) smoke benchmarks:

| Component | Full-Tier Workload | Est. Modal Cost |
| :--- | :--- | :---: |
| **Stage 1A** (`text_to_strudel`) | 1,260 real tracks + ~185 batched `Stable Audio 3 Medium` tracks + Demucs | **\$1.50 – \$2.50** |
| **Stage 2A** (`image_to_strudel`) | 14K images → `EmbeddingGemma 2` → 2,730 `Qwen2.5-VL` captions → 2,730 batched `Stable Audio 3 Medium` (`3.6s/track`) → alignment | **\$18 – \$20** |
| **Stage 2B** (`video_to_strudel`, 60/40) | ~2.5K VidMuse strict Demucs/scene filter + 12K Pexels text cluster + ~700 Pexels `Qwen2.5-VL` 6-frame + batched `Stable Audio 3 Medium` | **\$13 – \$15** |
| **Stage 3A** (`rl_pool`) | Disjoint prompts, held-out images & silent videos | **~\$1.00** |
| **Phase B Rendering & Neural Scoring** | ~20K pure-Node Superdough renders (CPU) + optional CLAP/MERT/Audiobox (`L4`) | **\$7 – \$10** |
| **Modal Volume Storage** | ~45 GB model cache + ~35 GB active stage data (~1 month @ `$0.09/GiB-mo`) | **\$5 – \$7** |
| **TOTAL MODAL DATA GEN** | **All stages (Phase A + Phase B compute + storage)** | **~\$45 – \$56** |

*(Gemini 4 API tokens for Phase B are billed separately to your Google AI account; the remaining **~\$940+** of a \$1,000 Modal credit pool stays available for Gemma 4 12B SFT + GRPO finetuning.)*
