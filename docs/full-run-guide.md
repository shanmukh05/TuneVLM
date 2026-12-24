# TuneVLM — Full-Tier Production Runbook (`~10,000` Final Rows)

This is the exact, ordered step-by-step runbook to execute the **Full-tier (`--tier full`)** dataset build from start to finish — **Phase A** on Modal (`$0` API spend) → **QA Studio audit** → **Phase B Step 0** (`MuScriptor-large` GPU MIDI `.mid` + aligned `.txt` on Modal `L40S`, auto-pushed to HF) → **Phase B Step 1 & 2** (`gemini-4-neon` Low Batch + `gemini-3.8-flash` Low Batch Enrich, **`~$225` total API** for 5,300 audio tracks + 1,200 edits) → **Audio-Stripped Gemma 4 12B Pack** → Private Hugging Face **`code2music-omni`**.

> Every `--tier full` Phase A run **automatically pushes** its finished `manifest.parquet` + `media/` into decoupled `samples/<stage_id>/` inside your private HF repo **`code2music-omni`** and commits periodic checkpoints to Modal Volume so any interrupted job resumes cleanly.

---

## Step 0 — Pre-Flight Checks & Clean Slate (~2 min)

1. **Verify credentials in `.env.local`:**
   - `HF_TOKEN` (write access to private repo `code2music-omni` + gated access accepted for [`stabilityai/stable-audio-3-medium`](https://huggingface.co/stabilityai/stable-audio-3-medium))
   - `GEMINI_API_KEY` (needed starting in Part 2)
   - *(For Stage 2B Full `V2M-20k` YouTube clips only)* Export YouTube `cookies.txt` to repo root (`./cookies.txt`) or set `YT_COOKIES_TXT` in `.env.local` — automatically forwarded to Modal.
2. **Verify local verifier & Modal auth:**
   ```bash
   npm run check:verifier
   .venv/bin/modal profile current
   ```
3. **Clear previous `smoke` data on Modal Volume & local caches so Full starts spotless:**
   ```bash
   # Remove smoke manifests/media from Modal Volume (keeps /hf-cache weights intact!)
   .venv/bin/modal volume rm -r tunelm-v2-data stages

   # Clear local smoke manifests & viewer audio cache
   rm -rf datasets/stages .cache/viewer-modal-media
   mkdir -p datasets/stages
   ```
4. **Set shell helper for clean commands (run once per terminal session):**
   ```bash
   export PATH="$PWD/.venv/bin:$PATH"
   ```
   *(Tip: for multi-hour Phase A stages, run inside `tmux` or use `modal run --detach src/tunevlm/modal_apps/data_jobs.py::prepare_stage ...` so closing your laptop does not interrupt the job.)*

---

## Part 1 — Phase A: Full Sample Preparation on Modal (`$0` Gemini Spend)

Run Stages **1A → 2A → 2B → 3A** in order. Because `--tier full` auto-pushes `samples/<stage_id>/` to **`code2music-omni`** on completion, each completed stage is immediately backed up on Hugging Face.

### Step 1 — Stage 1A (`01_text_to_strudel`: `1,400` tracks → `~4,200` SFT rows)
- **Mix:** `30%` Slakh2100 + `40%` JamendoMaxCaps + `20%` FMA Large + `10%` Open T2M (`40/30/30` MidiCaps/MusicCaps/MusicBench → Batched `Stable Audio 3 Medium` on `L4`).
- **Est. Time / Cost:** `~1.5–2 hrs` · **`~$2` Modal**
```bash
tunevlm data prepare --stage 1a --tier full --modal
```
Sync the lightweight manifest locally for QA Studio:
```bash
mkdir -p datasets/stages/01_text_to_strudel
modal volume get --force tunelm-v2-data stages/01_text_to_strudel/manifest.parquet datasets/stages/01_text_to_strudel/manifest.parquet
```

### Step 2 — Stage 2A (`03_image_to_strudel`: `1,500` MVP v2.1 / `2,300` Full realistic image–audio pairs)
- **Pipeline:** `5,000` (MVP) / `14,000` (Full) images (6 HF sources) → `EmbeddingGemma 2` clustering → **Batched `Qwen2.5-VL-7B`** (`bs=8`, SDPA + OOM fallback, `~2.8s/img`, de-biased `tempo_feel`, checkpointed every ~32 images) → Batched `Stable Audio 3 Medium` (`bs=4`, checkpointed every 40 tracks) → Demucs (`m/v >= 2.2`) → top 85% Image–Audio alignment.
- **Est. Time / Cost:** `~2.5 hrs` (`mvp`, `1,500` pairs, `~\$2.50` Modal) or `~4 hrs` (`full`, `2,300` pairs, `~\$4.50` Modal) on `L4` (20h timeout, auto-resumable).
```bash
# Recommended detached Modal launch (isolated into v21/ subdir if rebuilding):
modal run --detach src/tunevlm/modal_apps/data_jobs.py::prepare_parallel \
  --stages 2a,2b --tier mvp --data-root-subdir v21 --no-push-hf

# Or full-tier single stage:
modal run --detach src/tunevlm/modal_apps/data_jobs.py::prepare_stage \
  --stage 03_image_to_strudel --tier full --t2m-backend stable_audio_3_medium
```
*(Monitor progress live at `https://modal.com/apps`. If ever preempted, simply re-run the exact same command — it automatically resumes from the latest checkpoint!)*
Sync manifest locally when done:
```bash
mkdir -p datasets/stages/03_image_to_strudel
modal volume get --force tunelm-v2-data stages/03_image_to_strudel/manifest.parquet datasets/stages/03_image_to_strudel/manifest.parquet
```

### Step 3 — Stage 2B (`04_video_to_strudel`: `500` MVP v2.1 / `1,000` Full HD Pexels clips)
- **Pipeline:**
  - `100%` Diverse HD Pexels (`Pexels-400k` + `ITOCJ/pexelvideos` text-clustered before download → **Batched `Qwen2.5-VL-7B`** 6-frame `bs=4`, `~6.9s/vid`, checkpointed every ~24 clips → Batched `Stable Audio 3 Medium` → top 85% Video–Audio alignment). *(VidMuse `V2M-20k` is disabled by default in v2.1 via `vidmuse_clean: 0.00`.)*
- **Est. Time / Cost:** `~1.7 hrs` (`mvp`, `500` clips, `~\$2` Modal) or `~3.5 hrs` (`full`, `1,000` clips, `~\$4` Modal) on `L4`.
```bash
modal run --detach src/tunevlm/modal_apps/data_jobs.py::prepare_stage \
  --stage 04_video_to_strudel --tier full --t2m-backend stable_audio_3_medium
```
Sync manifest locally when done:
```bash
mkdir -p datasets/stages/04_video_to_strudel
modal volume get --force tunelm-v2-data stages/04_video_to_strudel/manifest.parquet datasets/stages/04_video_to_strudel/manifest.parquet
```

### Step 4 — Stage 3A (`06_rl_pool`: `1,500` strictly disjoint unlabeled GRPO items)
- **Important:** Run **after** Steps 1–3 so Stage 3A reads `01`, `03`, and `04` manifests to guarantee zero `artist_id` / `seed_id` overlap!
- **Est. Time / Cost:** `~5–15 min` · **`~$1` Modal**
```bash
tunevlm data prepare --stage 3a --tier full --modal
mkdir -p datasets/stages/06_rl_pool
modal volume get --force tunelm-v2-data stages/06_rl_pool/manifest.parquet datasets/stages/06_rl_pool/manifest.parquet
```

### Step 5 — Phase A Human QA Spot-Check (Before Spending Gemini Tokens!)
Launch the QA Studio locally — either **directly from Hugging Face with zero bulk download** (recommended for completed/pushed stages) or lazily from the Modal Volume:
```bash
# Option A (Recommended): Direct zero-download streaming from Private HF `code2music-omni`
# Downloads ONLY tiny metadata (~250 KB manifest.parquet); streams WAVs/images/1 FPS frames over HTTPS with Range seeking.
tunevlm data viewer --hf-repo code2music-omni

# Option B: Stream in-progress stages directly from Modal Volume (requires local manifest.parquet)
tunevlm data viewer --data-root datasets --modal-volume tunelm-v2-data
```
Open `http://127.0.0.1:8420`:
- Open **📊 Analytics** on Stages 1A, 2A, and 2B to verify **Demucs Retention**, **Silence Holes**, **Harmonicity**, **Music/Vocal Ratio**, **Cross-Modal Sim**, and **Source Balance**.
- Spot-check 20–30 samples per stage (`j`/`k` navigate, `Space` play/pause, `1`/`2`/`3` Approve/Flag/Reject). Any `rejected` samples are automatically excluded during packing.
- When additional stages finish pushing to `code2music-omni`, restart `tunevlm data viewer --hf-repo code2music-omni` to pull their new `manifest.parquet` files automatically.

---

## Part 2 — Phase B: MuScriptor MIDI + Gemini 4 Hydrogen/Neon Low (Step 1) + Visually-Grounded Gemini 3.8 Flash (Step 2)

> **Prerequisite:** Verify `GEMINI_API_KEY` is in `.env.local` and `HF_TOKEN` has accepted gated access to [`MuScriptor/muscriptor-large`](https://huggingface.co/MuScriptor/muscriptor-large). Phase B runs in 3 decoupled steps:
> 1. **Step 0 (`tunevlm data midi`):** `MuScriptor-large` on Modal `L40S` writes `media/midi/<sample_id>.mid` + aligned Path B v2 `media/midi/<sample_id>.txt` and auto-pushes them to HF `code2music-omni` under `samples/<stage_id>/media/midi/`.
> 2. **Step 1 (`gemini-4-hydrogen` Low Batch for 2A/2B, `mini_batch_size: 1500/500`; `gemini-4-neon` Low Batch for 1A):** Audio + Path B v2 MIDI `.txt` sheet + warm cached `strudel_llms_teacher.txt` → freeform Strudel JS (+ targeted `r1` `low` repair if needed; `~\$46–\$55` total for `1,500` images + `500` videos).
> 3. **Step 2 (`gemini-3.8-flash` Low Batch):** Verified Strudel JS + metadata **+ actual image (2A) or up to 6 video keyframes (2B)** → pixel-grounded `<think>` + user prompts / non-visual complementary or director notes (`~\$4.63` total for 2,000 visual samples).

### Step 6 — Step 0 GPU MIDI Transcription (`$0` API Spend) & Dry-Run Budget Check
```bash
# Transcribe all Phase A WAVs to MIDI on Modal L40S (auto-resumable, checkpoints every 25 tracks)
tunevlm data midi --stage 1a
tunevlm data midi --stage 2a
tunevlm data midi --stage 2b

# Dry-run API spend projection ($0 API calls; Neon Step 1 + 3.8 Flash Step 2)
tunevlm data costs --dry-run-all --tier full --mode batch
```

### Step 7 — Stage 1A Phase B (Smoke Verify First, Then Full Mini-Batches)
```bash
# 7a. Quick 5-sample realtime sanity check (~2 min, ~$0.25)
tunevlm data generate --stage 1a --tier full --mode realtime --limit 5

# Inspect those 5 generated Strudel scripts + A/B audio in QA Studio before scaling!

# 7b. Submit full sharded mini-batches (Batch API)
tunevlm data generate --stage 1a --tier full --mode batch

# 7c. Poll & checkpoint completed batches + trigger audio-feedback refinement rounds (repeat until done)
tunevlm data generate --stage 1a --tier full --poll-only --neural-scorers

# 7d. Push decoupled Phase B Strudel outputs + QA reviews to `code2music-omni`
tunevlm data publish --stage 1a --phase strudel --message "Phase B strudel: 01_text_to_strudel (full)"
```

### Step 8 — Stage 1B Multi-Turn Edits (`02_strudel_edits`: `1,200` pairs from verified 1A)
```bash
# Harvests 35% real 1A repair pairs + 65% deterministic AST mutations
tunevlm data prepare --stage 1b --tier full
tunevlm data generate --stage 1b --tier full --mode batch
tunevlm data generate --stage 1b --tier full --poll-only --neural-scorers
tunevlm data publish --stage 1b --phase strudel --message "Phase B strudel: 02_strudel_edits (full)"
```

### Step 9 — Stage 2A Phase B (`03_image_to_strudel`: `2,300` pairs)
```bash
tunevlm data generate --stage 2a --tier full --mode batch
tunevlm data generate --stage 2a --tier full --poll-only --neural-scorers
tunevlm data publish --stage 2a --phase strudel --message "Phase B strudel: 03_image_to_strudel (full)"
```

### Step 10 — Stage 2B Phase B (`04_video_to_strudel`: `1,000` cut-aligned clips)
```bash
tunevlm data generate --stage 2b --tier full --mode batch
tunevlm data generate --stage 2b --tier full --poll-only --neural-scorers
tunevlm data publish --stage 2b --phase strudel --message "Phase B strudel: 04_video_to_strudel (full)"
```

---

## Part 3 — Final QA, Gemma 4 12B Pack & Release

### Step 11 — Final Cost Audit & QA Studio Review
```bash
# Print exact actual USD spend & cache hit ratio from cost_ledger.jsonl
tunevlm data costs

# Open QA Studio to audit lowest-fidelity samples (Sort: Lowest Fidelity) & reject outliers
tunevlm data viewer --hf-repo code2music-omni
# (Or locally / against Modal Volume: tunevlm data viewer --data-root datasets --modal-volume tunelm-v2-data)
```

### Step 12 — Stage 07 Audio-Stripped Gemma 4 12B Pack
Strips all reference audio, drops QA `rejected` rows, verifies zero audio-leak phrases and zero `artist_id`/`seed_id` leakage across splits, mixes `40%` Stage 1 replay into Stage 2, and writes `packed/*.jsonl`:
```bash
tunevlm data pack --tier full
```

### Step 13 — Final Publish to Private HF `code2music-omni` & Optional Modal Cleanup
```bash
# Push final packed/ splits + all strudel/ metadata + cost_ledger.jsonl
tunevlm data publish --phase packed --message "TuneVLM Full v1.0 (~10k rows)"

# (Optional) Once verified on Hugging Face, free Modal Data Volume space to stop monthly storage billing:
# modal volume rm -r tunelm-v2-data stages
```

---

## Quick Resume & Troubleshooting Cheatsheet
- **Job preempted or stopped mid-stage?** Re-run the exact same command. Stage 1A, Stage 2A (`acquire`, `cluster`, `caption` every 25 items, `t2m` every 40 tracks), and all Phase B mini-batches resume automatically from checkpoints.
- **Re-syncing updated audio in QA Studio?** Clear `.cache/viewer-modal-media/` and hard-refresh (`Cmd+Shift+R`) so stale cached WAVs are re-fetched from Modal.
- **Stage 2B `V2M-20k` YouTube rate limits?** Refresh `./cookies.txt` from a logged-in browser session and re-run Step 3 (Modal auto-uploads `./cookies.txt` as `YT_COOKIES_TXT`).
