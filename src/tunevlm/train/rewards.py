"""Stage 3 GRPO composite audio, multi-frame visual-alignment, cut-sync, and structural reward engine."""

from __future__ import annotations

import json
import re
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from tunevlm.data.common.audio_metrics import compute_dsp_diff_metrics
from tunevlm.data.common.guardrails import evaluate_guardrails
from tunevlm.data.common.schemas import AudioDiffMetrics, SceneCut
from tunevlm.strudel.renderer import render_strudel_wav
from tunevlm.train.formatting import parse_gemma4_output, resolve_media_path

# Patterns identifying minimal/generic visual prompts with no substantive musical text cues for CLAP
_MINIMAL_VISUAL_STRIP_RE = re.compile(
    r"(?:<image>|<video>|score this (?:image|scene|video|clip)|"
    r"compose (?:a )?(?:music|soundtrack|score|track) (?:for|to) this (?:image|scene|video|clip)|"
    r"as a \d+(?:\.\d+)?s strudel(?: js)? track|in strudel(?: js)?|"
    r"with scene cuts at \[[^\]]*\]|\d+(?:\.\d+)?s clip,?\s*scene cuts at \[[^\]]*\]|"
    r"match the visual mood|generate strudel(?: code| music)?)",
    re.IGNORECASE,
)


def is_minimal_visual_prompt(prompt_text: str | None) -> bool:
    """Return True when a visual prompt is generic boilerplate (so CLAP text-audio shouldn't inject noise)."""
    if not prompt_text:
        return True
    cleaned = _MINIMAL_VISUAL_STRIP_RE.sub(" ", prompt_text)
    remaining_words = re.findall(r"[A-Za-z]{3,}", cleaned)
    return len(remaining_words) < 3


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def _overlong_penalty(text: str, *, soft_chars: int = 9000, hard_chars: int = 14000) -> float:
    n = len(text or "")
    if n <= soft_chars:
        return 0.0
    if n >= hard_chars:
        return 0.25
    return 0.25 * (n - soft_chars) / max(1, hard_chars - soft_chars)


def _structural_form_score(code: str, *, has_form_modifiers: bool, sound_count: int) -> float:
    """Reward rich, idiomatic multi-bar Strudel structure across all modalities (prevents 1-bar RL hacks)."""
    score = 0.0
    if "setcpm(" in code or "setcps(" in code:
        score += 0.25
    if has_form_modifiers or "arrange(" in code or ".mask(" in code:
        score += 0.35
    if sound_count >= 3:
        score += 0.25
    elif sound_count >= 2:
        score += 0.15
    if len(code.splitlines()) >= 15:
        score += 0.15
    return _clamp01(score)


def _redistribute_weights(weights: dict[str, float], *, drop_key: str) -> dict[str, float]:
    """Drop `drop_key` and re-normalize remaining positive weights to sum to 1.0."""
    kept = {k: float(v) for k, v in weights.items() if k != drop_key and float(v) > 0}
    total = sum(kept.values())
    if total <= 0:
        return {k: 1.0 / max(1, len(kept)) for k in kept}
    return {k: v / total for k, v in kept.items()}


class MultimodalRewardScorer:
    """Fail-fast, VRAM-safe scorer combining LAION-CLAP, Audiobox Aesthetics, and EmbeddingGemma-2 (`mode='all'`)."""

    def __init__(
        self,
        *,
        enable_neural: bool = True,
        offload_to_cpu: bool = True,
        fail_fast: bool = True,
    ) -> None:
        self.enable_neural = bool(enable_neural)
        self.offload_to_cpu = bool(offload_to_cpu)
        self.fail_fast = bool(fail_fast)
        self._audio_scorer: Any = None
        self._embedder: Any = None
        self._warmed_up = False

    def warmup(self) -> None:
        """Explicitly load & validate all enabled neural reward models at startup (fail loudly, never flat-zero)."""
        if not self.enable_neural or self._warmed_up:
            return
        import torch
        from tunevlm.data.common.gpu_models import EmbeddingGemma2Encoder, NeuralAudioScorer

        # Keep CLAP on CPU when offloading (~0.1s/WAV) so H100 VRAM stays free for Gemma 4 12B backward pass
        clap_dev = "cpu" if self.offload_to_cpu else ("cuda" if torch.cuda.is_available() else "cpu")
        self._audio_scorer = NeuralAudioScorer(
            enable_clap=True,
            enable_mert=False,
            enable_audiobox=True,
            device=clap_dev,
        )
        try:
            self._audio_scorer._load_clap()
            self._audio_scorer._load_audiobox()
        except Exception as exc:
            if self.fail_fast:
                raise RuntimeError(f"Failed to load LAION-CLAP / Audiobox reward scorer: {exc}") from exc
            print(f"[reward] WARNING: NeuralAudioScorer warmup failed ({exc})")

        try:
            # MUST use mode="all" so BOTH vision and audio towers stay loaded for visual<->audio cosine sim!
            emb_dev = "cpu" if self.offload_to_cpu else ("cuda" if torch.cuda.is_available() else "cpu")
            self._embedder = EmbeddingGemma2Encoder(mode="all", device=emb_dev)
        except Exception as exc:
            if self.fail_fast:
                raise RuntimeError(f"Failed to load EmbeddingGemma-2 (mode='all') reward scorer: {exc}") from exc
            print(f"[reward] WARNING: EmbeddingGemma-2 warmup failed ({exc})")
            self._embedder = None

        self._warmed_up = True

    def score_batch_neural(
        self,
        items: list[dict[str, Any]],
    ) -> list[dict[str, float | None]]:
        """Score a batch of rendered WAV items, swapping EmbeddingGemma-2 to GPU once per group when offloading."""
        n = len(items)
        results: list[dict[str, float | None]] = [
            {"clap_text_sim": None, "audiobox_ce": None, "audiobox_pq": None, "visual_audio_sim": None}
            for _ in range(n)
        ]
        if not self.enable_neural or n == 0:
            return results

        self.warmup()
        import numpy as np
        import torch

        # 1. CLAP + Audiobox Aesthetics per valid WAV
        for idx, item in enumerate(items):
            wav_p = item.get("wav_path")
            if not wav_p or not Path(wav_p).is_file():
                continue
            m = AudioDiffMetrics()
            prompt_for_clap = None if item.get("skip_clap") else item.get("prompt_text")
            self._audio_scorer.enrich_metrics(
                m,
                ref_audio_path=None,
                rendered_wav_path=Path(wav_p),
                prompt_text=prompt_for_clap,
            )
            results[idx]["clap_text_sim"] = m.clap_text_sim
            results[idx]["audiobox_ce"] = m.audiobox_ce
            results[idx]["audiobox_pq"] = m.audiobox_pq

        # 2. Multi-frame EmbeddingGemma-2 visual <-> audio similarity (single GPU swap for whole group!)
        vis_targets = [
            (idx, item)
            for idx, item in enumerate(items)
            if item.get("wav_path")
            and Path(item["wav_path"]).is_file()
            and item.get("visual_paths")
        ]
        if vis_targets and self._embedder is not None:
            moved_to_cuda = False
            try:
                if self.offload_to_cpu and torch.cuda.is_available():
                    self._embedder.model.to("cuda", dtype=torch.bfloat16)
                    moved_to_cuda = True

                # Cache visual embeddings within a GRPO group (all G=6 rollouts share the same image/keyframes!)
                vis_emb_cache: dict[tuple[str, ...], np.ndarray] = {}
                for idx, item in vis_targets:
                    vpaths = [str(p) for p in item["visual_paths"] if Path(p).is_file()]
                    if not vpaths:
                        continue
                    vkey = tuple(vpaths)
                    if vkey not in vis_emb_cache:
                        vis_convs = [
                            [{"role": "user", "content": [{"type": "image", "url": vp}]}]
                            for vp in vpaths
                        ]
                        v_embs = self._embedder.encode_conversations(vis_convs, batch_size=len(vis_convs))
                        # Mean normalized visual vector across 1 image or 4-6 video keyframes
                        v_mean = v_embs.mean(axis=0)
                        v_mean = v_mean / max(float(np.linalg.norm(v_mean)), 1e-8)
                        vis_emb_cache[vkey] = v_mean

                    aud_emb = self._embedder.encode_conversations(
                        [[{"role": "user", "content": [{"type": "audio", "url": str(item["wav_path"])}]}]],
                        batch_size=1,
                    )[0]
                    sim = float(np.dot(vis_emb_cache[vkey], aud_emb))
                    results[idx]["visual_audio_sim"] = round(sim, 4)
            finally:
                if moved_to_cuda:
                    self._embedder.model.to("cpu")
                    torch.cuda.empty_cache()

        return results

    def score_neural(
        self,
        wav_path: Path,
        *,
        prompt_text: str | None = None,
        visual_paths: list[Path] | None = None,
        skip_clap: bool = False,
    ) -> dict[str, float | None]:
        """Convenience single-item wrapper around `score_batch_neural`."""
        return self.score_batch_neural(
            [
                {
                    "wav_path": wav_path,
                    "prompt_text": prompt_text,
                    "visual_paths": visual_paths or [],
                    "skip_clap": skip_clap,
                }
            ]
        )[0]


class StrudelGRPORewardFunction:
    """Callable TRL GRPO reward plugin: parallel CPU Strudel rendering + VRAM-safe GPU neural scoring.

    Hard gates:
    - Any JS/AST/catalog error, render timeout, or audio-leak guardrail violation returns `0.0`.
    - Compiled/rendered but silent or hard-clipping WAV returns `0.05`.
    """

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg
        self.rcfg = cfg["reward"]
        self.data_root = Path(cfg["paths"]["data_root"])
        self.hf_repo = cfg["paths"].get("hf_dataset_repo")
        self.asset_cache = Path(cfg["paths"]["strudel_asset_cache"])
        self.neural = MultimodalRewardScorer(
            enable_neural=bool(self.rcfg.get("use_neural_scorers", True)),
            offload_to_cpu=bool(self.rcfg.get("offload_reward_models_to_cpu", True)),
            fail_fast=True,
        )
        self.__name__ = "strudel_multimodal_reward"

    def warmup(self) -> None:
        """Load & validate neural scorers upfront before GRPO starts stepping."""
        self.neural.warmup()

    def _render_and_dsp_one(
        self,
        idx: int,
        completion_text: str,
        meta: dict[str, Any],
        scratch_dir: Path,
    ) -> dict[str, Any]:
        """Phase 1 (CPU thread-pool safe): parse, guardrails, Node Superdough WAV render, DSP cut-sync."""
        thinking, code = parse_gemma4_output(completion_text)
        if not code.strip():
            return {"idx": idx, "early_reward": 0.0}

        guard = evaluate_guardrails(thinking, complementary_text=None, enforce_non_visual=False)
        if not guard.passed:
            return {"idx": idx, "early_reward": 0.0}

        dur = min(
            float(self.rcfg.get("render_duration_sec", 20.0)),
            max(12.0, float(meta.get("duration_sec") or 20.0)),
        )
        wav_path = scratch_dir / f"rollout_{idx}.wav"
        r_res = render_strudel_wav(
            code,
            wav_path,
            self.asset_cache,
            seconds=dur,
            timeout_sec=float(self.rcfg.get("render_timeout_sec", 45.0)),
        )
        if not r_res.valid or not wav_path.is_file():
            return {"idx": idx, "early_reward": 0.0}

        min_rms = float(self.rcfg.get("min_rms_dbfs", -38.0))
        max_peak = float(self.rcfg.get("max_peak_dbfs", -0.05))
        max_sil = float(self.rcfg.get("max_silence_ratio", 0.30))
        if (
            (r_res.rms_dbfs is None or r_res.rms_dbfs < min_rms)
            or (r_res.peak_dbfs is not None and r_res.peak_dbfs > max_peak)
            or (r_res.silence_ratio is not None and r_res.silence_ratio > max_sil)
        ):
            return {"idx": idx, "early_reward": 0.05}

        cuts_raw = meta.get("scene_cuts") or []
        cuts = [SceneCut.model_validate(c) for c in cuts_raw if isinstance(c, dict) and "cut_sec" in c]
        cut_score = 0.5
        if cuts:
            try:
                dsp = compute_dsp_diff_metrics(None, wav_path, scene_cuts=cuts)
                if dsp.cut_onset_delta_ms is not None:
                    cut_score = _clamp01(1.0 - (dsp.cut_onset_delta_ms / 500.0))
            except Exception:
                cut_score = 0.25

        has_form = bool(r_res.verification and r_res.verification.has_form_modifiers)
        n_sounds = len(r_res.verification.sounds) if r_res.verification else 0
        form_score = _structural_form_score(code, has_form_modifiers=has_form, sound_count=n_sounds)

        rl_mod = str(meta.get("rl_modality") or "text")
        prompt_text = str(meta.get("prompt_text") or "")
        skip_clap = rl_mod in ("image", "video") and is_minimal_visual_prompt(prompt_text)

        visual_paths: list[Path] = []
        for rel in meta.get("visual_rels") or []:
            rp = resolve_media_path(rel, data_root=self.data_root, hf_dataset_repo=self.hf_repo)
            if rp is not None and rp.is_file():
                visual_paths.append(rp)

        return {
            "idx": idx,
            "early_reward": None,
            "wav_path": wav_path,
            "thinking": thinking,
            "completion_text": completion_text,
            "cut_score": cut_score,
            "form_score": form_score,
            "rl_modality": rl_mod,
            "prompt_text": prompt_text,
            "skip_clap": skip_clap,
            "visual_paths": visual_paths,
        }

    def _combine_reward(self, item: dict[str, Any], ns: dict[str, float | None]) -> float:
        rl_mod = item["rl_modality"]
        w_base = dict(self.rcfg["weights"].get(rl_mod, self.rcfg["weights"]["text"]))

        # Redistribute CLAP weight when visual prompt is minimal/generic (zero musical keywords)
        if item["skip_clap"] and "clap_text" in w_base:
            w = _redistribute_weights(w_base, drop_key="clap_text")
        else:
            w = w_base

        # Normalize neural metrics (when neural scorers are intentionally disabled for CPU smoke checks, use neutral 0.5)
        neural_on = self.neural.enable_neural
        clap_val = ns.get("clap_text_sim")
        ce_val = ns.get("audiobox_ce")
        pq_val = ns.get("audiobox_pq")
        vis_val = ns.get("visual_audio_sim")

        if neural_on:
            if not item["skip_clap"] and clap_val is None and "clap_text" in w:
                w = _redistribute_weights(w, drop_key="clap_text")
            if (ce_val is None or pq_val is None) and "audiobox" in w:
                w = _redistribute_weights(w, drop_key="audiobox")
            if vis_val is None and "visual_audio_sim" in w:
                w = _redistribute_weights(w, drop_key="visual_audio_sim")

        clap_norm = _clamp01(((clap_val if clap_val is not None else 0.30) - 0.05) / 0.50)
        audiobox_norm = (
            _clamp01(((0.5 * ce_val + 0.5 * pq_val) - 1.0) / 9.0)
            if (ce_val is not None and pq_val is not None)
            else 0.5
        )
        vis_norm = _clamp01(((vis_val if vis_val is not None else 0.20) + 0.05) / 0.50)

        components = {
            "clap_text": clap_norm,
            "audiobox": audiobox_norm,
            "visual_audio_sim": vis_norm,
            "cut_sync": item["cut_score"],
            "form_structure": item["form_score"],
        }
        reward = sum(float(wt) * float(components[k]) for k, wt in w.items() if k in components)

        if not item["thinking"].strip():
            reward *= 0.85
        penalty = _overlong_penalty(
            item["completion_text"],
            soft_chars=int(self.rcfg.get("overlong_soft_chars", 9000)),
            hard_chars=int(self.rcfg.get("overlong_hard_chars", 14000)),
        )
        return round(_clamp01(reward - penalty), 4)

    def __call__(
        self,
        completions: list[Any],
        prompts: list[Any] | None = None,
        **kwargs: Any,
    ) -> list[float]:
        """TRL GRPOTrainer-compatible reward signature returning one float reward per completion."""
        n = len(completions)
        if n == 0:
            return []

        texts: list[str] = []
        for comp in completions:
            if isinstance(comp, str):
                texts.append(comp)
            elif isinstance(comp, list) and comp:
                texts.append(str(comp[-1].get("content") or ""))
            else:
                texts.append(str(comp))

        rl_mods = kwargs.get("rl_modality") or ["text"] * n
        prompt_texts = kwargs.get("prompt_text") or [""] * n
        durations = kwargs.get("duration_sec") or [20.0] * n
        visual_rels_list = kwargs.get("visual_rels_json") or ["[]"] * n
        cuts_list = kwargs.get("scene_cuts_json") or ["[]"] * n

        metas = []
        for i in range(n):
            try:
                cuts = json.loads(cuts_list[i]) if isinstance(cuts_list[i], str) else (cuts_list[i] or [])
            except Exception:
                cuts = []
            try:
                vrels = (
                    json.loads(visual_rels_list[i])
                    if isinstance(visual_rels_list[i], str)
                    else (visual_rels_list[i] or [])
                )
            except Exception:
                vrels = []
            metas.append(
                {
                    "rl_modality": rl_mods[i],
                    "prompt_text": prompt_texts[i],
                    "duration_sec": durations[i],
                    "visual_rels": vrels,
                    "scene_cuts": cuts,
                }
            )

        workers = max(1, int(self.rcfg.get("render_workers", 6)))
        rewards = [0.0] * n
        scratch = Path(tempfile.mkdtemp(prefix="tunevlm-grpo-"))
        try:
            # Phase 1: Parallel CPU Node rendering + DSP cut-sync + structural check
            rendered_items: list[dict[str, Any]] = []
            with ThreadPoolExecutor(max_workers=min(workers, n)) as pool:
                futs = [
                    pool.submit(self._render_and_dsp_one, i, texts[i], metas[i], scratch)
                    for i in range(n)
                ]
                for fut in as_completed(futs):
                    rendered_items.append(fut.result())

            # Phase 2: Batched, VRAM-safe main-thread GPU neural scoring
            valid_items = [it for it in rendered_items if it["early_reward"] is None]
            for it in rendered_items:
                if it["early_reward"] is not None:
                    rewards[it["idx"]] = float(it["early_reward"])

            if valid_items:
                neural_scores = self.neural.score_batch_neural(valid_items)
                for it, ns in zip(valid_items, neural_scores):
                    rewards[it["idx"]] = self._combine_reward(it, ns)
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
        return rewards
