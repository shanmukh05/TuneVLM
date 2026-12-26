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

# Generic boilerplate tokens found in unguided visual prompts (carry zero genre/mood/instrument cue for CLAP)
_MINIMAL_VISUAL_STOPWORDS = frozenset(
    {
        "image",
        "video",
        "photo",
        "photograph",
        "picture",
        "scene",
        "clip",
        "shot",
        "visual",
        "silent",
        "continuous",
        "score",
        "compose",
        "create",
        "write",
        "turn",
        "generate",
        "match",
        "matching",
        "fitting",
        "inspired",
        "evolving",
        "naturally",
        "original",
        "multi",
        "layered",
        "full",
        "instrumental",
        "music",
        "musical",
        "piece",
        "track",
        "soundtrack",
        "arrangement",
        "composition",
        "script",
        "code",
        "strudel",
        "mood",
        "atmosphere",
        "texture",
        "lighting",
        "motion",
        "flow",
        "pacing",
        "changes",
        "cuts",
        "cut",
        "aligned",
        "second",
        "seconds",
        "sec",
        "this",
        "that",
        "the",
        "and",
        "for",
        "with",
        "into",
        "from",
        "start",
        "end",
        "cohesive",
        "rhythmic",
        "groove",
        "expressive",
        "instrumentation",
        "evocative",
        "pattern",
        "clear",
        "harmonic",
        "movement",
        "dynamics",
        "hitting",
        "transitions",
        "around",
        "natural",
        "dynamic",
        "rich",
        "vivid",
        "express",
        "capture",
        "capturing",
        "energy",
        "tone",
        "feel",
        "feeling",
        "vibe",
    }
)
_CUTS_BRACKET_RE = re.compile(r"\[[^\]]*\]")
_DURATION_TOKEN_RE = re.compile(r"\b\d+(?:\.\d+)?\s*(?:s|sec|second|seconds)\b", re.IGNORECASE)


def is_minimal_visual_prompt(prompt_text: str | None) -> bool:
    """Return True when a visual prompt is generic boilerplate (so CLAP text-audio doesn't inject noise)."""
    if not prompt_text:
        return True
    cleaned = re.sub(r"<(?:image|video)>", " ", prompt_text, flags=re.IGNORECASE)
    cleaned = _CUTS_BRACKET_RE.sub(" ", cleaned)
    cleaned = _DURATION_TOKEN_RE.sub(" ", cleaned)
    tokens = [w.lower() for w in re.findall(r"[A-Za-z]{3,}", cleaned)]
    substantive = [w for w in tokens if w not in _MINIMAL_VISUAL_STOPWORDS]
    return len(substantive) < 2


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def _overlong_penalty(text: str, *, soft_chars: int = 7500, hard_chars: int = 12000) -> float:
    n = len(text or "")
    if n <= soft_chars:
        return 0.0
    if n >= hard_chars:
        return 0.30
    return 0.30 * (n - soft_chars) / max(1, hard_chars - soft_chars)


def _repetition_loop_penalty(code: str) -> float:
    """Penalize degenerate bar-by-bar repetition loops (both 1-line runs >=10 and multi-bar cycles)."""
    lines = [l.strip() for l in (code or "").splitlines() if l.strip() and not l.strip().startswith("//")]
    n = len(lines)
    if n < 40:
        return 0.0
    max_run = 1
    cur = 1
    for i in range(1, n):
        if lines[i] == lines[i - 1]:
            cur += 1
            if cur > max_run:
                max_run = cur
        else:
            cur = 1
    dup_ratio = 1.0 - (len(set(lines)) / n)
    # Also detect 2-to-4-bar periodic cycles repeated many times (e.g. A, B, C, A, B, C, ...)
    from collections import Counter

    line_counts = Counter(lines)
    top3_share = sum(c for _, c in line_counts.most_common(3)) / n
    pen = 0.0
    if max_run >= 10:
        pen += min(0.25, 0.03 * (max_run - 9))
    if dup_ratio > 0.55:
        pen += min(0.25, (dup_ratio - 0.55) * 0.9)
    if n >= 70 and top3_share > 0.55:
        pen += min(0.25, (top3_share - 0.55) * 0.9)
    return min(0.35, pen)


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

        active_cuda = f"cuda:{torch.cuda.current_device()}" if torch.cuda.is_available() else "cpu"
        # Keep lightweight CLAP (~0.7 GB) & Audiobox (~1.2 GB) on active GPU when available (10x faster than CPU!);
        # only EmbeddingGemma-2 (~3.5 GB) uses CPU offload swapping.
        self._audio_scorer = NeuralAudioScorer(
            enable_clap=True,
            enable_mert=False,
            enable_audiobox=True,
            device=active_cuda,
        )
        target_dev = "cpu" if self.offload_to_cpu else active_cuda
        try:
            self._audio_scorer._load_clap()
            self._audio_scorer._load_audiobox()
        except Exception as exc:
            if self.fail_fast:
                raise RuntimeError(f"Failed to load LAION-CLAP / Audiobox reward scorer: {exc}") from exc
            print(f"[reward] WARNING: NeuralAudioScorer warmup failed ({exc})")

        try:
            # MUST use mode="all" so BOTH vision and audio towers stay loaded for visual<->audio cosine sim!
            self._embedder = EmbeddingGemma2Encoder(mode="all", device=target_dev)
        except Exception as exc:
            if self.fail_fast:
                raise RuntimeError(f"Failed to load EmbeddingGemma-2 (mode='all') reward scorer: {exc}") from exc
            print(f"[reward] WARNING: EmbeddingGemma-2 warmup failed ({exc})")
            self._embedder = None

        self._warmed_up = True

    def _score_audio_clap_audiobox(
        self, items: list[dict[str, Any]], results: list[dict[str, float | None]]
    ) -> None:
        for idx, item in enumerate(items):
            wav_p = item.get("wav_path")
            if not wav_p or not Path(wav_p).is_file():
                continue
            metrics = AudioDiffMetrics()
            prompt_for_clap = None if item.get("skip_clap") else item.get("prompt_text")
            self._audio_scorer.enrich_metrics(
                metrics,
                ref_audio_path=None,
                rendered_wav_path=Path(wav_p),
                prompt_text=prompt_for_clap,
            )
            results[idx]["clap_text_sim"] = metrics.clap_text_sim
            results[idx]["audiobox_ce"] = metrics.audiobox_ce
            results[idx]["audiobox_pq"] = metrics.audiobox_pq

    def _score_visual_audio_batch(
        self, items: list[dict[str, Any]], results: list[dict[str, float | None]]
    ) -> None:
        """Score visual<->audio cosine sim with batched audio encoding and a single GPU swap per group."""
        if self._embedder is None:
            return
        vis_targets = [
            (idx, item, [str(p) for p in (item.get("visual_paths") or []) if Path(p).is_file()])
            for idx, item in enumerate(items)
            if item.get("wav_path") and Path(item["wav_path"]).is_file()
        ]
        vis_targets = [(idx, item, vp) for idx, item, vp in vis_targets if vp]
        if not vis_targets:
            return

        import numpy as np
        import torch

        moved_to_cuda = False
        try:
            if self.offload_to_cpu and torch.cuda.is_available():
                cuda_dev = f"cuda:{torch.cuda.current_device()}"
                self._embedder.model.to(cuda_dev, dtype=torch.bfloat16)
                moved_to_cuda = True

            # Cache visual embeddings within a GRPO group (all G=6 rollouts share the same visual prompt!)
            vis_emb_cache: dict[tuple[str, ...], np.ndarray] = {}
            for _, _, vpaths in vis_targets:
                vkey = tuple(vpaths)
                if vkey in vis_emb_cache:
                    continue
                vis_convs = [[{"role": "user", "content": [{"type": "image", "url": vp}]}] for vp in vpaths]
                v_embs = self._embedder.encode_conversations(vis_convs, batch_size=len(vis_convs))
                v_mean = v_embs.mean(axis=0)
                vis_emb_cache[vkey] = v_mean / max(float(np.linalg.norm(v_mean)), 1e-8)

            # Batch-encode all valid rendered WAVs in one GPU pass (~4-6x faster than batch_size=1!)
            aud_convs = [
                [{"role": "user", "content": [{"type": "audio", "url": str(item["wav_path"])}]}]
                for _, item, _ in vis_targets
            ]
            aud_embs = self._embedder.encode_conversations(aud_convs, batch_size=min(8, len(aud_convs)))
            for (idx, _, vpaths), aud_emb in zip(vis_targets, aud_embs, strict=True):
                sim = float(np.dot(vis_emb_cache[tuple(vpaths)], aud_emb))
                results[idx]["visual_audio_sim"] = round(sim, 4)
        finally:
            if moved_to_cuda:
                self._embedder.model.to("cpu")
                torch.cuda.empty_cache()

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
        self._score_audio_clap_audiobox(items, results)
        self._score_visual_audio_batch(items, results)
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

    def _is_audio_healthy(self, r_res: Any) -> bool:
        min_rms = float(self.rcfg.get("min_rms_dbfs", -38.0))
        max_peak = float(self.rcfg.get("max_peak_dbfs", -0.05))
        max_sil = float(self.rcfg.get("max_silence_ratio", 0.30))
        if r_res.rms_dbfs is None or r_res.rms_dbfs < min_rms:
            return False
        if r_res.peak_dbfs is not None and r_res.peak_dbfs > max_peak:
            return False
        return not (r_res.silence_ratio is not None and r_res.silence_ratio > max_sil)

    @staticmethod
    def _compute_cut_score(wav_path: Path, cuts_raw: list[Any]) -> float:
        cuts = [SceneCut.model_validate(c) for c in cuts_raw if isinstance(c, dict) and "cut_sec" in c]
        if not cuts:
            return 0.5
        try:
            dsp = compute_dsp_diff_metrics(None, wav_path, scene_cuts=cuts)
            if dsp.cut_onset_delta_ms is not None:
                return _clamp01(1.0 - (dsp.cut_onset_delta_ms / 250.0))
            return 0.5
        except Exception:
            return 0.25

    def _resolve_visual_paths(self, visual_rels: list[str]) -> list[Path]:
        paths: list[Path] = []
        for rel in visual_rels:
            rp = resolve_media_path(rel, data_root=self.data_root, hf_dataset_repo=self.hf_repo)
            if rp is not None and rp.is_file():
                paths.append(rp)
        return paths

    def _render_and_dsp_one(
        self,
        idx: int,
        completion_text: str,
        meta: dict[str, Any],
        scratch_dir: Path,
    ) -> dict[str, Any]:
        """Phase 1 (CPU thread-pool safe): parse, guardrails, Node Superdough WAV render, DSP cut-sync."""
        rl_mod = str(meta.get("rl_modality") or "text")
        thinking, code = parse_gemma4_output(completion_text)
        if not code.strip():
            return {"idx": idx, "early_reward": 0.0, "rl_modality": rl_mod}
        if not evaluate_guardrails(thinking, complementary_text=None, enforce_non_visual=False).passed:
            return {"idx": idx, "early_reward": 0.0, "rl_modality": rl_mod}

        dur = min(
            float(self.rcfg.get("render_duration_sec", 20.0)),
            max(12.0, float(meta.get("duration_sec") or 20.0)),
        )
        wav_path = scratch_dir / f"rollout_{idx}.wav"
        try:
            r_res = render_strudel_wav(
                code,
                wav_path,
                self.asset_cache,
                seconds=dur,
                timeout_sec=float(self.rcfg.get("render_timeout_sec", 45.0)),
            )
        except Exception as exc:
            print(f"[grpo-reward] Warning: render_strudel_wav error on rollout {idx}: {exc}", flush=True)
            return {"idx": idx, "early_reward": 0.0, "rl_modality": rl_mod}
        if not r_res.valid or not wav_path.is_file():
            return {"idx": idx, "early_reward": 0.0, "rl_modality": rl_mod}
        if not self._is_audio_healthy(r_res):
            return {"idx": idx, "early_reward": 0.05, "rl_modality": rl_mod}

        ver = r_res.verification
        form_score = _structural_form_score(
            code,
            has_form_modifiers=bool(ver and ver.has_form_modifiers),
            sound_count=len(ver.sounds) if ver else 0,
        )
        prompt_text = str(meta.get("prompt_text") or "")
        cuts_raw = [c for c in (meta.get("scene_cuts") or []) if isinstance(c, dict) and "cut_sec" in c]
        return {
            "idx": idx,
            "early_reward": None,
            "wav_path": wav_path,
            "thinking": thinking,
            "strudel_code": code,
            "completion_text": completion_text,
            "has_scene_cuts": bool(cuts_raw),
            "cut_score": self._compute_cut_score(wav_path, cuts_raw),
            "form_score": form_score,
            "rl_modality": rl_mod,
            "prompt_text": prompt_text,
            "skip_clap": rl_mod in ("image", "video") and is_minimal_visual_prompt(prompt_text),
            "visual_paths": self._resolve_visual_paths(meta.get("visual_rels") or []),
        }

    def _effective_weights(self, item: dict[str, Any], ns: dict[str, float | None]) -> dict[str, float]:
        weights = dict(self.rcfg["weights"].get(item["rl_modality"], self.rcfg["weights"]["text"]))
        if item["skip_clap"] and "clap_text" in weights:
            weights = _redistribute_weights(weights, drop_key="clap_text")
        if not item.get("has_scene_cuts") and "cut_sync" in weights:
            weights = _redistribute_weights(weights, drop_key="cut_sync")
        if not self.neural.enable_neural:
            return weights
        missing_checks = (
            ("clap_text", not item["skip_clap"] and ns.get("clap_text_sim") is None),
            ("audiobox", ns.get("audiobox_ce") is None or ns.get("audiobox_pq") is None),
            ("visual_audio_sim", ns.get("visual_audio_sim") is None),
        )
        for key, is_missing in missing_checks:
            if is_missing and key in weights:
                weights = _redistribute_weights(weights, drop_key=key)
        return weights

    def _combine_reward(self, item: dict[str, Any], ns: dict[str, float | None]) -> float:
        weights = self._effective_weights(item, ns)
        clap_val, ce_val, pq_val, vis_val = (
            ns.get("clap_text_sim"),
            ns.get("audiobox_ce"),
            ns.get("audiobox_pq"),
            ns.get("visual_audio_sim"),
        )
        audiobox_norm = (
            _clamp01(((0.5 * ce_val + 0.5 * pq_val) - 4.5) / 4.5)
            if (ce_val is not None and pq_val is not None)
            else 0.5
        )
        components = {
            # Sharpened dynamic ranges matching empirical SFT2/RL distributions:
            # CLAP [0.15, 0.50] -> [0, 1] (1.7x sharper prompt fidelity) and
            # EmbeddingGemma-2 visual-audio [0.58, 0.74] -> [0, 1] (1.6x sharper visual grounding).
            "clap_text": _clamp01(((clap_val if clap_val is not None else 0.30) - 0.15) / 0.35),
            "audiobox": audiobox_norm,
            "visual_audio_sim": _clamp01(((vis_val if vis_val is not None else 0.65) - 0.58) / 0.16),
            "cut_sync": item["cut_score"],
            "form_structure": item["form_score"],
        }
        reward = sum(float(wt) * float(components[k]) for k, wt in weights.items() if k in components)
        if not item["thinking"].strip():
            reward *= 0.85
        penalty = _overlong_penalty(
            item["completion_text"],
            soft_chars=int(self.rcfg.get("overlong_soft_chars", 7500)),
            hard_chars=int(self.rcfg.get("overlong_hard_chars", 12000)),
        )
        rep_penalty = _repetition_loop_penalty(item.get("strudel_code") or "")
        return round(_clamp01(reward - penalty - rep_penalty), 4)

    @staticmethod
    def _extract_completion_text(comp: Any) -> str:
        if isinstance(comp, str):
            return comp
        if isinstance(comp, list) and comp:
            return str(comp[-1].get("content") or "")
        return str(comp)

    @staticmethod
    def _parse_json_list(raw: Any) -> list[Any]:
        if isinstance(raw, list):
            return raw
        if not isinstance(raw, str):
            return []
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, list) else []
        except Exception:
            return []

    def _build_rollout_metas(self, n: int, kwargs: dict[str, Any]) -> list[dict[str, Any]]:
        rl_mods = kwargs.get("rl_modality") or ["text"] * n
        prompt_texts = kwargs.get("prompt_text") or [""] * n
        durations = kwargs.get("duration_sec") or [20.0] * n
        visual_rels_list = kwargs.get("visual_rels_json") or ["[]"] * n
        cuts_list = kwargs.get("scene_cuts_json") or ["[]"] * n
        return [
            {
                "rl_modality": rl_mods[i],
                "prompt_text": prompt_texts[i],
                "duration_sec": durations[i],
                "visual_rels": self._parse_json_list(visual_rels_list[i]),
                "scene_cuts": self._parse_json_list(cuts_list[i]),
            }
            for i in range(n)
        ]

    @staticmethod
    def _log_batch_components(
        rendered: list[dict[str, Any]],
        valid_items: list[dict[str, Any]],
        neural_list: list[dict[str, float | None]],
        rewards: list[float],
    ) -> None:
        import statistics

        n = max(1, len(rendered))
        healthy_n = len(valid_items)
        render_ok = sum(1 for it in rendered if it["early_reward"] != 0.0)
        mod = valid_items[0]["rl_modality"] if valid_items else (rendered[0].get("rl_modality") or "?")

        def _mean(vals: list[float]) -> float | None:
            return round(float(statistics.mean(vals)), 4) if vals else None

        claps = [float(ns["clap_text_sim"]) for ns in neural_list if ns.get("clap_text_sim") is not None]
        ces = [float(ns["audiobox_ce"]) for ns in neural_list if ns.get("audiobox_ce") is not None]
        pqs = [float(ns["audiobox_pq"]) for ns in neural_list if ns.get("audiobox_pq") is not None]
        viss = [float(ns["visual_audio_sim"]) for ns in neural_list if ns.get("visual_audio_sim") is not None]
        cuts = [
            float(it["cut_score"])
            for it in valid_items
            if it.get("rl_modality") == "video" and it.get("has_scene_cuts")
        ]
        forms = [float(it["form_score"]) for it in valid_items]
        rep_pens = [_repetition_loop_penalty(it.get("strudel_code") or "") for it in valid_items]

        metrics: dict[str, float] = {
            "reward_components/render_rate": round(render_ok / n, 4),
            "reward_components/healthy_rate": round(healthy_n / n, 4),
            "reward_components/reward_mean": round(float(statistics.mean(rewards)), 4),
            "reward_components/rep_penalty_mean": round(float(statistics.mean(rep_pens)), 4) if rep_pens else 0.0,
        }
        for k, vals in (
            ("reward_components/clap_text_sim", claps),
            ("reward_components/audiobox_ce", ces),
            ("reward_components/audiobox_pq", pqs),
            ("reward_components/visual_audio_sim", viss),
            ("reward_components/cut_sync", cuts),
            ("reward_components/form_structure", forms),
        ):
            m = _mean(vals)
            if m is not None:
                metrics[k] = m

        print(
            f"[grpo-reward] mod={mod} healthy={healthy_n}/{n} rew={metrics['reward_components/reward_mean']:.3f} "
            f"clap={metrics.get('reward_components/clap_text_sim')} "
            f"ce={metrics.get('reward_components/audiobox_ce')} "
            f"pq={metrics.get('reward_components/audiobox_pq')} "
            f"vis={metrics.get('reward_components/visual_audio_sim')}",
            flush=True,
        )
        try:
            import wandb

            if wandb.run is not None:
                wandb.log(metrics, commit=False)
        except Exception:
            pass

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
        texts = [self._extract_completion_text(c) for c in completions]
        metas = self._build_rollout_metas(n, kwargs)
        workers = max(1, int(self.rcfg.get("render_workers", 6)))
        rewards = [0.0] * n
        scratch = Path(tempfile.mkdtemp(prefix="tunevlm-grpo-"))
        try:
            with ThreadPoolExecutor(max_workers=min(workers, n)) as pool:
                futs = [pool.submit(self._render_and_dsp_one, i, texts[i], metas[i], scratch) for i in range(n)]
                rendered = [fut.result() for fut in as_completed(futs)]
            valid_items = []
            for it in rendered:
                if it["early_reward"] is not None:
                    rewards[it["idx"]] = float(it["early_reward"])
                else:
                    valid_items.append(it)
            neural_list: list[dict[str, float | None]] = []
            if valid_items:
                neural_list = self.neural.score_batch_neural(valid_items)
                for it, ns in zip(valid_items, neural_list):
                    rewards[it["idx"]] = self._combine_reward(it, ns)
            self._log_batch_components(rendered, valid_items, neural_list, rewards)
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
        return rewards
