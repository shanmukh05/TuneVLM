# TuneVLM — Gemma 4 12B Post-Training, GRPO & Frozen Benchmark Guide

This document is the complete technical reference for **TuneVLM post-training** on **[`google/gemma-4-12B-it`](https://huggingface.co/google/gemma-4-12B-it)** using our verified, audio-stripped multimodal dataset at **`tensorfiend/code2music-omni`**.

It covers the end-to-end architecture, Gemma 4 12B backbone & LoRA layer injection, exact chat-template input/output contracts, multi-turn loss masking, Stage 1 & Stage 2 SFT objectives, Stage 3 Audio-Reward GRPO equations & reward pipeline, the 200-sample frozen benchmark suite, and Modal GPU execution.

> **Interactive Draw.io Visuals:** Every diagram below is saved as a standard **`.drawio.svg`** file inside [`docs/diagrams/`](diagrams/) — it renders natively in GitHub/Markdown preview **and** opens directly in [app.diagrams.net](https://app.diagrams.net/) or the VS Code Draw.io extension for editing.

---

## 1. End-to-End Post-Training Architecture

TuneVLM trains one continuous capability ladder across **three sequential post-training stages**, anchored at every step by the strictly isolated **200-sample Frozen Benchmark** (`packed/eval_frozen.jsonl`):

![TuneVLM Three-Stage Gemma 4 12B Post-Training Architecture](diagrams/05_posttraining_overview.drawio.svg)

### Code & Configuration Map

| File | Role |
| :--- | :--- |
| [`configs/train/base.yaml`](../configs/train/base.yaml) | Shared `google/gemma-4-12B-it`, bf16 LoRA (`r=32, alpha=64`), `use_liger_kernel: true`, visually-grounded student system prompt, 1 FPS JPEG video frames (`prefer_mp4: false, max_frames: 24`), `max_new_tokens: 16384`, Modal GPU & volume config. |
| [`configs/train/sft_stage1.yaml`](../configs/train/sft_stage1.yaml) | Stage 1 Text + 4-Turn Edits SFT hyperparameters (`eff_batch=32`, `lr=2e-4`, `max_seq_len=4096`). |
| [`configs/train/sft_stage2.yaml`](../configs/train/sft_stage2.yaml) | Stage 2 Multimodal SFT hyperparameters (`eff_batch=16`, `lr=1e-4`, `max_seq_len=8192`, `merge_on_complete=true`). |
| [`configs/train/grpo_stage3.yaml`](../configs/train/grpo_stage3.yaml) | Stage 3 Audio-Reward GRPO (`2× H100` w/ TRL vLLM server on GPU 0, `max_steps=200`, `G=6`, `num_iterations=2`, `lr=2.5e-5`, `beta=0.01`, `8` video prompt keyframes, `6` reward keyframes, `75s` render timeout). |
| [`configs/train/eval_frozen.yaml`](../configs/train/eval_frozen.yaml) | 200-sample frozen benchmark evaluation settings (`16,384` token cap, vLLM fast serving). |
| [`src/tunevlm/train/config.py`](../src/tunevlm/train/config.py) | Deep-merges `base.yaml` + stage YAML and auto-resolves local vs. Modal `/vol/tunelm-v2-data` paths. |
| [`src/tunevlm/train/formatting.py`](../src/tunevlm/train/formatting.py) | Single source of truth for media resolution, Gemma 4 chat formatting (`thinking` → `reasoning_content`), `<|channel>thought...<channel|>` parsing, and `Gemma4MultimodalCollator`. |
| [`src/tunevlm/train/sft.py`](../src/tunevlm/train/sft.py) | Unified Stage 1 & 2 SFT trainer (`AutoModelForMultimodalLM` + Liger fused cross-entropy + PEFT LoRA + auto-checkpoint resume + `merge_lora_adapter()`). |
| [`src/tunevlm/train/rewards.py`](../src/tunevlm/train/rewards.py) | Two-phase GRPO reward engine (parallel CPU Node Superdough rendering → sequential main-thread VRAM-safe GPU neural scoring). |
| [`src/tunevlm/train/grpo.py`](../src/tunevlm/train/grpo.py) | Stage 3 `trl.GRPOTrainer` wrapper with TRL vLLM server rollout offloading and map-style mixed-modality dataset. |
| [`src/tunevlm/eval/`](../src/tunevlm/eval/) | Dual benchmark harness: [`frozen_eval.py`](../src/tunevlm/eval/frozen_eval.py), [`musicprefs_eval.py`](../src/tunevlm/eval/musicprefs_eval.py), [`vllm_engine.py`](../src/tunevlm/eval/vllm_engine.py), [`provider_eval.py`](../src/tunevlm/eval/provider_eval.py), and [`sync.py`](../src/tunevlm/eval/sync.py) (Modal download + local MP3 audio render for QA Studio). |
| [`scripts/run_trials.py`](../scripts/run_trials.py) & [`scripts/score_videos.py`](../scripts/score_videos.py) | Real-world multimodal trial runners for testing unseen text prompts, images, and silent videos (MP3 + muxed scored MP4). |
| [`src/tunevlm/modal_apps/train_jobs.py`](../src/tunevlm/modal_apps/train_jobs.py) | Modal GPU container (`CUDA 12.6 + Python 3.12 + Node 22 + Superdough + transformers>=5.10 + trl + vllm + peft`), remote SFT/GRPO/eval/trial entrypoints, and CPU-only `push_hub`. |
| [`src/tunevlm/cli.py`](../src/tunevlm/cli.py) | Unified CLI: `tunevlm train {sft,merge,grpo}` and `tunevlm eval {frozen,musicprefs,sync}`. |

---

## 2. Base Model Anatomy (`google/gemma-4-12B-it`) & LoRA Layer Injection

### 2.1 Gemma 4 12B Unified Architecture
Verified directly from `google/gemma-4-12B-it/config.json` and `processor_config.json`:

| Component | Specification |
| :--- | :--- |
| **Architecture Class** | `Gemma4UnifiedForConditionalGeneration` (loaded via `AutoModelForMultimodalLM`) |
| **Total Parameters** | ~11.95B dense (`~24 GB` in `bfloat16`) — **encoder-free unified multimodal transformer** |
| **Decoder Depth & Width** | `48` transformer layers · `hidden_size = 3,840` · `intermediate_size = 15,360` (GeLU-tanh gated MLP) |
| **Hybrid Attention Pattern** | Repeating `[5× sliding_attention (window=1,024) + 1× full_attention]` × 8 (`40` sliding + `8` global layers) |
| **Attention Heads (GQA)** | `16` Query heads · `8` KV heads (`head_dim = 256`) on sliding layers · `1` KV head (`global_head_dim = 512`, `k_eq_v = true`) on full layers |
| **Context Window** | `262,144` tokens (`max_position_embeddings`) · Proportional RoPE on global layers ($\theta = 10^6$), standard RoPE ($\theta = 10^4$) on sliding layers |
| **Visual / Video Ingestion** | `Gemma4UnifiedVideoProcessor`: `patch_size = 16`, `pooling_kernel_size = 3`, `max_soft_tokens = 70` per frame; capped at `num_frames = 24` in Stage 2/3 (`≤ 1,680` soft visual tokens per 20–40s clip) |
| **Native Reasoning Channel** | Enabled via `enable_thinking=True` → injects `<|think|>` and emits `<|channel>thought\n...<channel|>` before the final answer |

### 2.2 LoRA Parameterization & Targeted Layers

For every targeted linear projection $W_0 \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$, PEFT freezes $W_0$ in `bfloat16` and injects a trainable low-rank residual branch:

$$h = W_0 x + \frac{\alpha}{r}\, B A \,\text{Dropout}(x), \qquad A \in \mathbb{R}^{r \times d_{\text{in}}},\; B \in \mathbb{R}^{d_{\text{out}} \times r}$$

With TuneVLM defaults (`r = 32`, `lora_alpha = 64`, `lora_dropout = 0.05`, scaling $\frac{\alpha}{r} = 2.0$, `bias = "none"`):

| Transformer Sub-Block | Targeted Projections | Shapes (Sliding / Global) | Trainable Params per Layer |
| :--- | :--- | :--- | :---: |
| **Self-Attention** | `q_proj`, `k_proj`, `v_proj`, `o_proj` | Sliding: `3840↔4096`, `3840→2048` (×2)<br>Global: `3840↔8192`, `3840→512` | `884,736` (sliding)<br>`909,312` (global) |
| **Gated FFN (MLP)** | `gate_proj`, `up_proj`, `down_proj` | `3840 → 15360` (×2), `15360 → 3840` | `1,843,200` |
| **Frozen Components** | Token embeddings (`tie_word_embeddings=true`), RMSNorms, multimodal patch/audio input projections | Frozen in `bf16` (preserves pre-trained vision/video semantics while adapting cross-modal routing in all 48 attention + MLP blocks) | `0` |
| **Total Trainable LoRA** | **48 layers × 7 projections = 336 LoRA modules** | — | **`~131.1M–132.3M` params (`~1.10%` of 11.95B)** |

### 2.3 Adapter Lifecycle Across Stages
1. **Stage 1 SFT:** Initializes fresh LoRA (`r=32, alpha=64`) on `google/gemma-4-12B-it` → saves `checkpoints/tunevlm_gemma4_12b_stage1_sft/final_adapter`.
2. **Stage 2 Multimodal SFT:** Loads `google/gemma-4-12B-it` + **resumes Stage 1's `final_adapter` with `is_trainable=True`** at half the learning rate (`1e-4`) so visual alignment builds directly on Stage 1's Strudel syntax and edit skills.
3. **LoRA Merge (`merge_lora_adapter`):** At the end of Stage 2, computes $W_{\text{SFT}} = W_0 + \frac{\alpha}{r} B_{\text{S2}} A_{\text{S2}}$ in `bfloat16` and saves a standalone `merged_model/`.
4. **Stage 3 GRPO:** Loads `merged_model/` as the frozen KL reference policy $\pi_{\text{ref}}$ and attaches a **fresh RL LoRA adapter** (`r=32, alpha=64`). Merging before GRPO guarantees clean adapter reloading and exact KL regularization against the Stage 2 SFT distribution (preventing catastrophic forgetting of Strudel syntax).

---

## 3. Data Workflows, Input–Output Contracts & Loss Masking

### 3.1 Packed Dataset Splits (`tensorfiend/code2music-omni/packed/`)

Every media path inside `packed/*.jsonl` uses canonical `samples/<stage_id>/media/...` paths (`30,897 / 30,897` verified present on HF with `0` missing and `0` audio leaks). [`resolve_media_path()`](../src/tunevlm/train/formatting.py) resolves them transparently across three environments:
1. HF snapshot checkout (`data_root/samples/...`),
2. Modal Volume `/vol/tunelm-v2-data` (`data_root/stages/...`),
3. Lazy `hf_hub_download` fallback when running locally without bulk media.

| Split | Rows | Composition | Media Resolution | Used In |
| :--- | ---: | :--- | :--- | :--- |
| `train_sft_stage1.jsonl` | **6,262** | Stage 1A (`1,743` tracks × 3 styles) + Stage 1B (`1,167` 4-turn edits) | Text-only | Stage 1 SFT |
| `train_sft_stage2.jsonl` | **4,560** | `2,019` Image + `717` Video + `1,488` Text replay + `336` Edit replay *(40% S1 replay)* | `2,019` JPEGs, `717` `.mp4` + 1fps frames | Stage 2 SFT |
| `rl_pool_stage3.jsonl` | **1,499** | `750` Text + `449` Image + `300` Video *(unlabeled, strictly disjoint)* | `449` JPEGs, `300` `.mp4` + 1fps frames | Stage 3 GRPO |
| `eval_frozen.jsonl` | **200** | `50` Text + `30` Edit + `60` Image + `60` Video *(artist/seed connected-component isolated; `68` siblings locked out)* | `60` JPEGs, `60` `.mp4` + 1fps frames | All 4 Frozen Evals |

### 3.2 Input → Gemma 4 Chat Template, LoRA Injection & Loss Masking

![Gemma 4 12B LoRA Layer Injection & Multi-Turn Loss Masking](diagrams/06_lora_and_loss_masking.drawio.svg)

**Critical Gemma 4 Template Invariants (verified live against `google/gemma-4-12B-it/chat_template.jinja`):**
1. **`thinking` → `reasoning_content`:** Gemma 4's official template checks `message.get('reasoning') or message.get('reasoning_content')` — it ignores a field named `thinking`. [`example_to_gemma4_messages()`](../src/tunevlm/train/formatting.py) maps `thinking` → `reasoning_content`, producing exact `<|channel>thought\n{thinking}\n<channel|>{strudel_code}<turn|>\n` blocks.
2. **Pre-Extracted 1 FPS Video Frames (`prefer_mp4: false`):** Stage 2/3 and frozen eval load up to `24` uniformly sampled 1 FPS RGB JPEG frames directly (with explicit `fps=1.0` metadata), avoiding `torchcodec` overhead and keeping SFT/vLLM decoding deterministic; during Stage 3 GRPO rollouts via TRL vLLM server, `8` evenly-spaced keyframes are passed as multi-image blocks.
3. **Output Parsing (`parse_gemma4_output`):** Decodes generated tokens (`skip_special_tokens=False`), splits `<|channel>thought\n(.*?)<channel|>(.*)`, strips trailing `<turn|>`/`<eos>` and optional markdown JS fences, returning clean `(thinking, strudel_code)`.

### 3.3 Exact Input / Output Examples by Modality

#### A. Stage 1A — Text-to-Strudel (3 turns incl. system)
- **Input (`system` + `user`):**
  ```text
  <|turn>system
  <|think|>You are TuneVLM, an expert Strudel live-coding composer...<turn|>
  <|turn>user
  Produce a 24-second deep house groove at 122 BPM with warm Rhodes chords, punchy 909 kick, and crisp shuffled hats.<turn|>
  <|turn>model
  ```
- **Target Output (supervised):**
  ```text
  <|channel>thought
  Tempo: 122 BPM -> setcpm(122/4). Key: F minor. Structure 12 bars via arrange(): 2-bar Rhodes intro, 8-bar full groove with syncopated bass and 909 drums, 2-bar ambient outro...
  <channel|>setcpm(122/4)
  const kick = arrange([2, silence], [8, s("bd*4")], [2, silence]).bank('RolandTR909')...
  stack(kick, hats, chords, bass)<turn|>
  ```

#### B. Stage 1B — Multi-Turn Strudel Edits (5 turns incl. system)
- **Context (`system` → `user1` → `assistant1 [v1_code]` → `user2 [edit request]` — ALL MASKED TO `-100`!):**
  - `user1`: Initial music brief.
  - `assistant1`: Unrefined or buggy `v1_code` (from real Stage 1A `r0` failures or AST mutations: dropped layers, collapsed `arrange()`, wrong tempo, harsh filter, syntax bug). **Never supervised.**
  - `user2`: Natural producer critique or verifier error message.
- **Target Output (`assistant2` — ONLY THIS TURN IS SUPERVISED):**
  - `<|channel>thought\n{diagnosis & surgical edit plan}\n<channel|>{fixed v2_code}<turn|>`

#### C. Stage 2A — Image-to-Strudel & Stage 2B — Silent Video-to-Strudel
- **Image User Turn:** `[{"type": "image", "image": ".../2a_coco_candid_10040.jpg"}, {"type": "text", "text": "<70% minimal (v2.1; 40% in v2.0) OR 30% non-visual complementary spec>"}]` → renders `<|image|>` before text.
- **Video User Turn:** `[{"type": "video", "video": ".../2b_px_10034014.mp4"}, {"type": "text", "text": "21.0s clip, scene cuts at [5.4s, 12.1s]. <70% minimal (v2.1; 40% in v2.0) OR 30% non-visual director spec>"}]` → renders `<|video|>` before text.
- **Target Output:** Composer `<|channel>thought>` concretely naming observed visual subjects, lighting, motion, and exact `cut_cycle = cut_sec * cps` boundaries before mapping them into cut-aligned `arrange()`/`.mask()` Strudel JS (zero audio-leak wording, every voice played via `$:`).

### 3.4 Strict Final-Assistant-Turn Loss Masking

Inside [`Gemma4MultimodalCollator`](../src/tunevlm/train/formatting.py), we locate the **final** `<|turn>model\n` token subsequence at index $p_{\text{start}}$ and construct the label vector $y \in (\mathbb{Z} \cup \{-100\})^T$:

$$y_t = \begin{cases} -100 & \text{if } t < p_{\text{start}} \;\text{(system, user turns, buggy Stage 1B } v_1\text{ code)} \\ -100 & \text{if } x_t \in \{\text{pad}, \text{boi}, \text{image}, \text{eoi}, \text{boa}, \text{audio}, \text{eoa}, \text{video}\} \\ x_t & \text{otherwise (final assistant } \texttt{<|channel>thought...<channel|>strudel\_code<turn|>}\text{)} \end{cases}$$

This guarantees **zero gradient** flows into visual placeholders, user prompts, or broken Stage 1B `v1_code`.

---

## 4. Stage 1 & Stage 2 SFT Formulation & Hyperparameters

### 4.1 SFT Objective
Both SFT stages optimize masked token-level cross-entropy strictly over the unsupervised-masked target set $\mathcal{T}_i = \{t \in [1, T_i] : y_{i,t} \neq -100\}$:

$$\mathcal{L}_{\text{SFT}}(\theta) = -\frac{1}{\sum_{i=1}^{B} |\mathcal{T}_i|} \sum_{i=1}^{B} \sum_{t \in \mathcal{T}_i} \log P_\theta\!\left(y_{i,t} \mid x_{i,<t},\, \mathcal{V}_i\right)$$

where $\theta$ denotes the LoRA parameters $(A, B)$ and $\mathcal{V}_i$ denotes the optional image or 24-frame video input. Note that **both** the `<|channel>thought>` tokens and the Strudel JS tokens are included in $\mathcal{T}_i$, teaching Gemma 4 to jointly plan musical form/cut math and emit exact Strudel syntax.

### 4.2 Stage 1 vs. Stage 2 Hyperparameter Summary

| Hyperparameter | Stage 1 SFT (`sft_stage1.yaml`) | Stage 2 Multimodal SFT (`sft_stage2.yaml`) |
| :--- | :--- | :--- |
| **Dataset** | `train_sft_stage1.jsonl` (`6,262` rows) | `train_sft_stage2.jsonl` (`4,560` rows incl. 40% S1 replay) |
| **Starting Checkpoint** | `google/gemma-4-12B-it` + fresh LoRA | `google/gemma-4-12B-it` + Stage 1 `final_adapter` |
| **Precision & Optimizer** | `bfloat16` + `adamw_torch_fused` (`wd=0.01`) | `bfloat16` + `adamw_torch_fused` (`wd=0.01`) |
| **Micro-Batch × Grad Accum** | `2 × 16 = 32` effective batch | `1 × 16 = 16` effective batch *(1 prevents mixed-video VRAM spikes)* |
| **Epochs / Approx. Steps** | `2.0` epochs (~`392` opt steps) | `2.0` epochs (~`570` opt steps) |
| **Learning Rate & Schedule** | `2.0e-4`, cosine decay, `5%` linear warmup | `1.0e-4`, cosine decay, `5%` linear warmup |
| **Max Sequence Length** | `4,096` tokens | `8,192` tokens *(accommodates ~1,680 visual tokens + code)* |
| **Gradient Checkpointing** | Enabled (`use_reentrant=False`) | Enabled (`use_reentrant=False`) |
| **Checkpointing & Resume** | Save every `100` steps (`keep 3`), auto-resumes latest `checkpoint-*` | Save every `100` steps (`keep 3`), auto-merges into `merged_model/` |
| **Hardware (Modal)** | `1× H100` (`~1.0 hr`, `~$4–$5`) | `1× H100` (`~1.6 hr`, `~$6–$9`) |

**Why 40% Stage 1 Replay in Stage 2?**
Without text & edit replay, tuning on image/video pairs degrades Stage 1B multi-turn editing and complex pure-text prompt adherence. Mixing `1,488` text + `336` edit rows into Stage 2 (`40.0%` of the `4,560`-row split) keeps text/edit fluency sharp while adding visual & cut-sync grounding.

---

## 5. Stage 3 Audio-Reward GRPO — Architecture, Equations & Reward Pipeline

Unlike SFT (which mimics teacher transcripts token-by-token), **Stage 3 GRPO** lets Gemma 4 12B compose freely on `1,499` held-out unlabeled prompts (`750` text, `449` image, `300` video), **actually renders every generated Strudel script to real WAV audio**, and directly optimizes perceptual quality, prompt alignment, visual-audio match, and video cut-sync!

### 5.1 Single GRPO Step Execution Flow

![Stage 3 Audio-Reward GRPO — Two-Phase Verification & Policy Update](diagrams/07_grpo_audio_reward_loop.drawio.svg)

### 5.2 GRPO Mathematical Objective

For a prompt $q$ (text, image, or video) and a group of $G = 6$ sampled completions $\{o_1, \dots, o_G\} \sim \pi_{\theta_{\text{old}}}(\cdot \mid q)$ with scalar rewards $\{R_1, \dots, R_G\}$:

1. **Group-Relative Advantage (critic-free baseline):**
   $$\hat{A}_i = \frac{R_i - \operatorname{mean}(R_1, \dots, R_G)}{\operatorname{std}(R_1, \dots, R_G) + \varepsilon}$$

2. **Clipped Surrogate Objective with KL Regularization ($\beta = 0.01$):**
   $$\mathcal{L}_{\text{GRPO}}(\theta) = -\frac{1}{G} \sum_{i=1}^{G} \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} \left[ \min\!\left(r_{i,t}(\theta)\,\hat{A}_i,\; \operatorname{clip}\!\big(r_{i,t}(\theta),\, 1-\epsilon,\, 1+\epsilon\big)\,\hat{A}_i\right) - \beta\, D_{\text{KL}}\!\left(\pi_\theta \,\|\, \pi_{\text{ref}}\right)_{i,t} \right]$$
   where the importance ratio and unbiased Schulman KL estimator are:
   $$r_{i,t}(\theta) = \frac{\pi_\theta(o_{i,t} \mid q, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t} \mid q, o_{i,<t})}, \qquad D_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})_{i,t} = \frac{\pi_{\text{ref}}(o_{i,t} \mid \cdot)}{\pi_\theta(o_{i,t} \mid \cdot)} - \log \frac{\pi_{\text{ref}}(o_{i,t} \mid \cdot)}{\pi_\theta(o_{i,t} \mid \cdot)} - 1$$

### 5.3 Composite Audio & Multimodal Reward Formula (`rewards.py`)

#### Hard Gates (Short-Circuit Before Neural Scoring)
- **Empty Strudel code, JS/AST syntax error, unknown sound/bank, static `UNUSED_VOICE` dead-stem error, render timeout (`>75s`), or any audio-leak regex hit in `<|channel>thought>`** → **$R = 0.0$**.
- Compiles & renders WAV, but fails audio health (`rms < -38 dBFS`, `peak > -0.05 dBFS`, or `silence_ratio > 0.30`) → **$R = 0.05$** *(tiny gradient nudge above hard crashes)*.

#### Normalized Component Scores (all clamped to $[0, 1]$)

| Component | Signal Source | Normalization Formula |
| :--- | :--- | :--- |
| $S_{\text{clap}}$ | LAION-CLAP cosine sim `sim(prompt_text, wav)` | $\operatorname{clamp}_{[0,1]}\!\left(\frac{\text{sim} - 0.05}{0.50}\right)$ |
| $S_{\text{abox}}$ | Meta Audiobox Aesthetics (`CE` = Content Enjoyment, `PQ` = Production Quality, scale `1..10`) | $\operatorname{clamp}_{[0,1]}\!\left(\frac{0.5\,\text{CE} + 0.5\,\text{PQ} - 1.0}{9.0}\right)$ |
| $S_{\text{vis}}$ | `EmbeddingGemma-2 (mode="all")` cosine sim between audio embedding and mean normalized embedding of `1` image or `6` uniform video keyframes | $\operatorname{clamp}_{[0,1]}\!\left(\frac{\text{sim} + 0.05}{0.50}\right)$ |
| $S_{\text{cut}}$ | Median onset-shift delta $\Delta_{\text{cut}}$ (ms) to PySceneDetect video cuts | $\operatorname{clamp}_{[0,1]}\!\left(1 - \frac{\Delta_{\text{cut}}}{500}\right)$ *(0 ms → 1.0, 250 ms → 0.5)* |
| $S_{\text{form}}$ | Structural richness heuristic (guards against 1-bar RL hacks) | $+0.25$ `setcpm/setcps` $+ 0.35$ `arrange()/.mask()` $+ 0.25$ ($\ge 3$ sounds; $+0.15$ for $2$) $+ 0.15$ ($\ge 15$ lines) |

#### Modality Weights & Minimal-Prompt CLAP Redistribution
When `is_minimal_visual_prompt(prompt_text)` detects generic boilerplate (e.g., *"Score this scene as a 24s Strudel JS track"* with `< 3` substantive musical words), CLAP's weight is dropped and proportionally re-normalized across the remaining signals ($w'_k = w_k / \sum_{j \neq \text{clap}} w_j$):

| RL Modality | $S_{\text{vis}}$ | $S_{\text{cut}}$ | $S_{\text{clap}}$ | $S_{\text{abox}}$ | $S_{\text{form}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`rl_text`** | — | — | `0.50` | `0.35` | `0.15` |
| **`rl_image` (with musical text)** | `0.40` | — | `0.20` | `0.30` | `0.10` |
| **`rl_image` (minimal prompt)** | **`0.500`** | — | *(dropped)* | **`0.375`** | **`0.125`** |
| **`rl_video` (with director text)** | `0.30` | `0.20` | `0.15` | `0.25` | `0.10` |
| **`rl_video` (minimal prompt)** | **`0.353`** | **`0.235`** | *(dropped)* | **`0.294`** | **`0.118`** |

#### Final Reward with Thinking & Length Regularization
$$R_{\text{raw}} = \sum_{k} w_k S_k, \qquad R_{\text{final}} = \operatorname{clamp}_{[0,1]}\!\Big(\gamma_{\text{think}} \cdot R_{\text{raw}} - P_{\text{len}}(L)\Big)$$
where $\gamma_{\text{think}} = 1.0$ if a non-empty `<|channel>thought>` block was emitted (else `0.85`), and the overlong penalty ramps linearly from `0.0` at $L \le 9{,}000$ chars to `0.25` at $L \ge 14{,}000$ chars.

### 5.4 Engineering Safeguards Built Into GRPO
- **Fail-fast warmup (`reward_fn.warmup()`):** Loads CLAP, Audiobox Aesthetics, and `EmbeddingGemma-2 (mode="all")` before step 0 and raises immediately if any scorer fails (never silently flattens rewards).
- **Thread-safe two-phase execution:** Phase 1 renders WAVs across `6` parallel CPU threads; Phase 2 runs GPU neural models sequentially on the main thread (zero CUDA thread contention).
- **VRAM-safe CPU offloading (`offload_reward_models_to_cpu: true`):** Keeps CLAP on CPU (`~0.1s/WAV`), swaps `EmbeddingGemma-2` to CUDA once per `G=6` group (caching the shared visual embedding across all 6 rollouts!), then immediately moves back to CPU + `torch.cuda.empty_cache()` so the 80 GB H100 has full headroom for Gemma 4's backward pass.
- **Two-GPU vLLM Server + Final GRPO Budget (`grpo_stage3.yaml`):** Runs on `2× H100` (`GPU 0` dedicated to `trl vllm-serve` for 8–10× faster $G=6$ rollouts; `GPU 1` for GRPO trainer + CPU-offloaded reward scorers) with `max_steps = 200`, `grad_accum = 6` (pure single-modality batches), `num_iterations = 2`, `lr = 2.5e-5`, `beta = 0.01`, `max_completion_length = 8192`, `video_prompt_keyframes = 8`, and `merge_on_complete = true`. Total v2.0 Stage 3 GRPO completed all `200/200` steps and merged a `22.3 GiB` bf16 checkpoint published to **`tensorfiend/tunevlm-gemma4-12b`**.

---

## 6. Frozen 200-Sample Benchmark Evaluation (`frozen_eval.py`)

![TuneVLM Frozen 200-Sample Multimodal Benchmark Harness](diagrams/08_frozen_eval_harness.drawio.svg)

Every checkpoint (`base_gemma4_12b_it` → `sft_stage1` → `sft_stage2` → `grpo_stage3`) is evaluated identically on `packed/eval_frozen.jsonl` (`50` text, `30` edit, `60` image, `60` video) with ground-truth references in `packed/eval_frozen_references.jsonl`:

| Metric Group | Tracked Metrics | Exit Gate / Target |
| :--- | :--- | :--- |
| **Execution & Hygiene** | `compile_rate`, `render_rate`, `audio_health_rate`, `zero_audio_leak_rate`, `has_thinking_rate` | Compile `≥ 95%`, Zero-Leak `= 100%` |
| **Reference Audio Fidelity** | `composite_vs_ref`, `chroma_vs_ref`, `onset_corr_vs_ref`, `bpm_err_pct_vs_ref` *(vs. ground-truth WAVs)* | Monotonic lift Base → SFT1 → SFT2 |
| **Multimodal & Aesthetics** | `clap_text_sim`, `visual_audio_sim` *(6-frame video / image)*, `audiobox_ce`, `audiobox_pq` | Visual lift over text-only; Audiobox gain in GRPO |
| **Video Temporal Sync** | `cut_sync_median_ms`, `cut_sync_pass_rate` (`≤ 250 ms`) | Median `≤ 150 ms`, pass rate `≥ 80%` |
| **Anti-Collapse Diversity** | `ngram3_diversity` (unique Strudel 3-grams / total), `code_lines_mean`, `thinking_words_mean` | Stop GRPO early if 3-gram diversity drops sharply |

Outputs are saved to `/vol/tunelm-v2-data/eval_results/<run_name>/` (`eval_summary.json` + per-sample `predictions.jsonl`) and synced locally via `tunevlm eval sync --run-name <run_name> --render-audio` for QA Studio inspection.

### 6.1 Completed v2.0 Benchmark Progression (Verified Results)

#### Frozen 200-Sample Multimodal Benchmark (Strict 1-Shot, 16,384-Token Cap)

| Checkpoint | Compile (%) | Healthy Render (%) | Edit Comp. / Img Health | CLAP ↑ | Vis–Aud (Vid) ↑ | Audiobox CE / PQ ↑ | BPM Err Med (%) ↓ | Cut Sync Med (ms) ↓ | 3-Gram Div. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gemma 4 12B-IT (Base)** | `11.0%` | `9.5%` | `66.7%` / `1.7%` | `0.383`* | `0.718`* | `6.14 / 7.41` | `27.7%` | — | `0.840` |
| **TuneVLM Stage 1 SFT** | `89.0%` | `85.0%` | `96.7%` / `90.0%` | `0.369` | `0.678` (`0.697`) | `6.57 / 7.59` | `3.5%` | `42.5 ms` | `0.520` |
| **TuneVLM Stage 2 SFT** | `92.5%` | `87.5%` | `96.7%` / `86.7%` | `0.376` | **`0.686`** (`0.704`) | `6.74 /` **`7.67`** | **`0.0%`** | `40.8 ms` | `0.517` |
| **TuneVLM Stage 3 GRPO (Step 200)** | **`93.5%`** | **`89.5%`** | **`100.0%`** / **`93.3%`** | **`0.385`** (`0.421` text) | **`0.686`** (**`0.707`**) | **`6.81`** (`7.02` med) `/ 7.65` | **`0.0%`** (`5.10%` mean) | **`39.4 ms`** | **`0.540`** |

*\*Base Gemma 4 produced only `n=19` healthy renders total (`n=1` visual, `n=2` DSP) vs. `n=179` (`n=110` visual, `n=153` DSP) for Stage 3 GRPO.*

#### Independent 120-Prompt MusicPrefs Benchmark (10s Prefix, V1-Exact Protocol)

| System | Rendered N | CLAP ↑ | FAD ↓ | FAD-CLAP ↓ | MAD ↓ | Audiobox CE / PQ ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `musicgen_medium` *(waveform ref)* | `103` | `0.3019` | `3.22` | `0.4176` | `0.70` | — |
| `musicgen_small` *(waveform ref)* | `103` | `0.2841` | `3.20` | `0.4515` | `0.66` | — |
| TuneLM V1 GRPO *(best V1)* | `103` | `0.2765` | `5.40` | `0.4547` | `1.24` | — |
| **TuneVLM Stage 1 SFT (1-shot)** | `89` | `0.2846` | **`4.86`** | `0.5337` | `2.09` | `5.98 / 7.47` |
| **TuneVLM Stage 2 SFT (1-shot)** | `93` | `0.2773` | `4.88` | `0.5369` | **`1.19`** | `6.14 / 7.53` |
| **TuneVLM Stage 3 GRPO Step 100** | `93` | `0.2930` | `5.14` | `0.5284` | `2.64` | **`6.34`** `/ 7.55` |
| **TuneVLM Stage 3 GRPO Step 200 (Final v2.0)** | **`95`** | **`0.2971`** | `5.35` | **`0.5278`** | `2.89` | `6.29 /` **`7.57`** |

### 6.2 v2.0 Real-World Trial Audit → v2.1 Visual Grounding Rebuild
Running out-of-distribution multimodal trials (`scripts/run_trials.py`: 10 unseen text prompts, 8 unseen HD photos, 6 silent videos including product-launch reels) exposed three v2.0 data-pipeline root causes that were hidden by in-distribution metrics:
1. **Tempo/Key Anchoring:** v2.0 VLM brief prompts contained literal `"bpm": 110, "key": "D minor"` / `"bpm": 112, "key": "G major"` examples, causing `Qwen2.5-VL-7B` to anchor `85–93%` of images and `43%+` of videos to those defaults.
2. **Non-Visual `<thought>` Traces:** v2.0 Call-2 enrichment did not attach the image or video frames, producing generic boilerplate monologues instead of concrete pixel-grounded reasoning.
3. **Over-Reliance on Complementary Text (`40%` minimal) & Dead Voices:** Raising unguided visual prompts to `70%` and adding the static `UNUSED_VOICE` verifier check eliminate both shortcuts.

v2.1 rebuilds Stage 2A (`1,500` images) and Stage 2B (`500` 100% HD Pexels videos) in isolated `/vol/tunelm-v2-data/v21/`, verified on a 50-sample smoke audit (`0%` 110 BPM collapse, `0%` cliché openers, `100%` pixel-grounded `<thought>`), before retraining Stage 2 SFT and gating on the 24 real-world trials.

---

## 7. Modal Infrastructure, Cost Estimates & Runbook Commands

### 7.1 Modal Runtime Environment (`src/tunevlm/modal_apps/train_jobs.py`)
- **Base Image:** `nvidia/cuda:12.6.2-cudnn-devel-ubuntu22.04` + Python `3.12` + **Node `22` LTS** (`npm ci --omit=dev` for `verifier/`) + `ffmpeg` + `transformers>=5.10.0`, `trl>=0.16.0`, `peft>=0.14.0`, `accelerate`, `bitsandbytes`, `av`, `laion-clap`, `audiobox_aesthetics`.
- **Mounted Persistent Volumes:**
  - `/vol/tunelm-v2-data` (`tunelm-v2-data`) — packed splits, media, checkpoints, eval results.
  - `/hf-cache` (`tunelm-v2-hf-cache`) — cached `google/gemma-4-12B-it` & scorer weights.
  - `/strudel-cache` (`tunelm-v2-strudel-cache`) — cached Superdough soundfonts & drum banks.

### 7.2 Estimated Modal Runtime & Cost (`google/gemma-4-12B-it`)

| Step | GPU | Est. Wall Time | Est. Modal Cost |
| :--- | :--- | :---: | :---: |
| **Zero-Shot / Stage Evals** (`200` samples, `--engine vllm`) | `1× A100-80GB` | ~10–15 min (`~675 tok/s`) | ~\$0.70–\$1.00 |
| **Stage 1 Smoke Test** (`50` steps) | `1× H100` | ~8 min | ~\$0.60 |
| **Stage 1 Full SFT** (`6,262` rows × 2 ep, Liger) | `1× H100` | ~1.0 hr | ~\$4–\$5 |
| **Stage 2 Full Multimodal SFT + Merge** (`4,560` rows × 2 ep, Liger) | `1× H100` | ~1.6 hr | ~\$6.50–\$9.00 |
| **Stage 3 GRPO** (`200` steps, `G=6`, `2× H100` w/ vLLM server) | `2× H100` | ~3.5–4.5 hr | ~\$28–\$36 |
| **Final HF Push (`push_hub`, CPU-only)** | CPU | ~2 min | ~\$0.02 |
| **Grand Total (All 3 Stages + 4 Frozen + 3 MusicPrefs Evals)** | — | **~7–8 hr** | **~\$42–\$54** |

### 7.3 Ordered Copy-Pasteable Runbook

```bash
export PATH="$PWD/.venv/bin:$PATH"

# 0. Local dry-run checks ($0 GPU — validates packed JSONLs & Gemma 4 formatting)
tunevlm eval frozen --run-name dry_check --data-root datasets --limit 8 --dry-run
tunevlm train sft --stage stage2 --data-root datasets --limit 20 --dry-run
tunevlm train grpo --data-root datasets --limit 10 --dry-run

# 1. Zero-shot baseline on frozen 200-sample benchmark (vLLM fast mode)
tunevlm eval frozen --run-name base_gemma4_12b_it --modal

# 2. Stage 1 SFT (50-step smoke check first, then full 2 epochs on H100)
tunevlm train sft --stage stage1 --smoke-steps 50 --modal
tunevlm train sft --stage stage1 --modal --detach
tunevlm eval frozen --run-name sft_stage1 --adapter tunevlm_gemma4_12b_stage1_sft/final_adapter --modal
tunevlm eval musicprefs --run-name tunevlm_stage1_sft --adapter tunevlm_gemma4_12b_stage1_sft/final_adapter --modal

# 3. Stage 2 Multimodal SFT (resumes Stage 1 LoRA, auto-merges into merged_model/)
tunevlm train sft --stage stage2 --modal --detach
tunevlm eval frozen --run-name sft_stage2 --model tunevlm_gemma4_12b_stage2_multimodal/merged_model --modal
tunevlm eval musicprefs --run-name tunevlm_stage2_sft --model tunevlm_gemma4_12b_stage2_multimodal/merged_model --modal

# 4. Stage 3 Audio-Reward GRPO (2x H100 vLLM server -> merged_model/ on Modal volume)
tunevlm train grpo --smoke-steps 10 --modal
tunevlm train grpo --modal --detach --no-push-to-hub
tunevlm eval frozen --run-name grpo_stage3 --model tunevlm_gemma4_12b_stage3_grpo/merged_model --modal
tunevlm eval musicprefs --run-name tunevlm_stage3_grpo --model tunevlm_gemma4_12b_stage3_grpo/merged_model --modal

# 5. Sync eval predictions + render local MP3s for QA Studio, and run OOD multimodal trials
tunevlm eval sync --run-name grpo_stage3 --render-audio --audio-format mp3
.venv/bin/python scripts/run_trials.py --modality all --model grpo_200

# 6. Push ONLY verified final checkpoint to Private HF (CPU-only, ~$0.02)
modal run src/tunevlm/modal_apps/train_jobs.py::push_hub \
  --checkpoint-subdir tunevlm_gemma4_12b_stage3_grpo \
  --hub-repo-id tensorfiend/tunevlm-gemma4-12b
```
