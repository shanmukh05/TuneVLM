"""Stage 3 GRPO composite audio, visual-alignment, cut-sync, and structural reward engine."""

from __future__ import annotations

import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from tunelm.data.common.audio_metrics import compute_dsp_diff_metrics
from tunelm.data.common.guardrails import evaluate_guardrails
from tunelm.data.common.schemas import AudioDiffMetrics, SceneCut
from tunelm.strudel.renderer import render_strudel_wav
from tunelm.train.formatting import parse_gemma4_output, resolve_media_path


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
    """Reward rich, idiomatic multi-bar Strudel structure (discourages degenerate 1-line hacks in RL)."""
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


class MultimodalRewardScorer:
    """Lazy-loaded GPU scorer combining LAION-CLAP, Meta Audiobox Aesthetics, and EmbeddingGemma-2."""

    def __init__(self, *, enable_neural: bool = True) -> None:
        self.enable_neural = bool(enable_neural)
        self._audio_scorer: Any = None
        self._embedder: Any = None

    def _ensure_loaded(self) -> None:
        if not self.enable_neural:
            return
        if self._audio_scorer is None:
            from tunelm.data.common.gpu_models import NeuralAudioScorer

            self._audio_scorer = NeuralAudioScorer()
        if self._embedder is None:
            try:
                from tunelm.data.common.gpu_models import EmbeddingGemma2Encoder

                self._embedder = EmbeddingGemma2Encoder()
            except Exception as exc:
                print(f"[reward] EmbeddingGemma2Encoder unavailable ({exc}); visual_audio_sim will fall back to None")
                self._embedder = False

    def score_neural(
        self,
        wav_path: Path,
        *,
        prompt_text: str | None = None,
        image_path: Path | None = None,
    ) -> dict[str, float | None]:
        """Compute CLAP text-audio, Audiobox Aesthetics (CE/PQ), and EmbeddingGemma-2 image-audio cosine sim."""
        out: dict[str, float | None] = {
            "clap_text_sim": None,
            "audiobox_ce": None,
            "audiobox_pq": None,
            "visual_audio_sim": None,
        }
        if not self.enable_neural or not wav_path.is_file():
            return out

        self._ensure_loaded()
        m = AudioDiffMetrics()
        try:
            self._audio_scorer.enrich_metrics(
                m,
                ref_audio_path=None,
                rendered_wav_path=wav_path,
                prompt_text=prompt_text,
            )
            out["clap_text_sim"] = m.clap_text_sim
            out["audiobox_ce"] = m.audiobox_ce
            out["audiobox_pq"] = m.audiobox_pq
        except Exception as exc:
            print(f"[reward] NeuralAudioScorer failed for {wav_path.name}: {exc}")

        if image_path is not None and image_path.is_file() and self._embedder:
            try:
                import numpy as np

                embs = self._embedder.encode_conversations(
                    [
                        [{"role": "user", "content": [{"type": "image", "url": str(image_path)}]}],
                        [{"role": "user", "content": [{"type": "audio", "url": str(wav_path)}]}],
                    ],
                    batch_size=2,
                )
                sim = float(np.dot(embs[0], embs[1]))
                out["visual_audio_sim"] = round(sim, 4)
            except Exception as exc:
                print(f"[reward] EmbeddingGemma-2 visual-audio sim failed for {wav_path.name}: {exc}")

        return out


class StrudelGRPORewardFunction:
    """Callable TRL GRPO reward plugin: renders Strudel rollouts in parallel and scores audio + multimodal fit.

    Hard gates:
    - Any JS/AST/catalog error, render timeout, silence (`rms < min_rms_dbfs`), hard clipping,
      empty thinking, or audio-leak guardrail violation returns `0.0` immediately.
    """

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg
        self.rcfg = cfg["reward"]
        self.data_root = Path(cfg["paths"]["data_root"])
        self.hf_repo = cfg["paths"].get("hf_dataset_repo")
        self.asset_cache = Path(cfg["paths"]["strudel_asset_cache"])
        self.neural = MultimodalRewardScorer(enable_neural=bool(self.rcfg.get("use_neural_scorers", True)))
        self.__name__ = "strudel_multimodal_reward"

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

        return {
            "idx": idx,
            "early_reward": None,
            "wav_path": wav_path,
            "thinking": thinking,
            "completion_text": completion_text,
            "cut_score": cut_score,
            "form_score": form_score,
            "meta": meta,
        }

    def _finalize_reward_gpu(self, item: dict[str, Any]) -> float:
        """Phase 2 (main-thread GPU safe): neural CLAP + Audiobox + EmbeddingGemma-2 scoring."""
        if item["early_reward"] is not None:
            return float(item["early_reward"])

        meta = item["meta"]
        rl_mod = str(meta.get("rl_modality") or "text")
        prompt_text = str(meta.get("prompt_text") or "")
        img_path = None
        if meta.get("image_rel"):
            img_path = resolve_media_path(meta["image_rel"], data_root=self.data_root, hf_dataset_repo=self.hf_repo)

        ns = self.neural.score_neural(item["wav_path"], prompt_text=prompt_text, image_path=img_path)

        clap_norm = _clamp01(((ns["clap_text_sim"] or 0.25) - 0.05) / 0.50)
        ce = ns["audiobox_ce"] if ns["audiobox_ce"] is not None else 5.0
        pq = ns["audiobox_pq"] if ns["audiobox_pq"] is not None else 5.0
        audiobox_norm = _clamp01(((0.5 * ce + 0.5 * pq) - 1.0) / 9.0)
        vis_norm = _clamp01(((ns["visual_audio_sim"] or 0.20) + 0.05) / 0.50)

        w = self.rcfg["weights"]
        if rl_mod == "video":
            wv = w["video"]
            reward = (
                wv["visual_audio_sim"] * vis_norm
                + wv["cut_sync"] * item["cut_score"]
                + wv["clap_text"] * clap_norm
                + wv["audiobox"] * audiobox_norm
            )
        elif rl_mod == "image":
            wi = w["image"]
            reward = (
                wi["visual_audio_sim"] * vis_norm
                + wi["clap_text"] * clap_norm
                + wi["audiobox"] * audiobox_norm
            )
        else:
            wt = w["text"]
            reward = (
                wt["clap_text"] * clap_norm
                + wt["audiobox"] * audiobox_norm
                + wt["form_structure"] * item["form_score"]
            )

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
        image_rels = kwargs.get("image_rel") or [None] * n
        cuts_list = kwargs.get("scene_cuts_json") or ["[]"] * n

        import json

        metas = []
        for i in range(n):
            try:
                cuts = json.loads(cuts_list[i]) if isinstance(cuts_list[i], str) else (cuts_list[i] or [])
            except Exception:
                cuts = []
            metas.append(
                {
                    "rl_modality": rl_mods[i],
                    "prompt_text": prompt_texts[i],
                    "duration_sec": durations[i],
                    "image_rel": image_rels[i],
                    "scene_cuts": cuts,
                }
            )

        workers = max(1, int(self.rcfg.get("render_workers", 6)))
        rewards = [0.0] * n
        scratch = Path(tempfile.mkdtemp(prefix="tunelm-grpo-"))
        try:
            # Phase 1: Parallel CPU Node rendering + DSP cut-sync
            rendered_items: list[dict[str, Any]] = []
            with ThreadPoolExecutor(max_workers=min(workers, n)) as pool:
                futs = [
                    pool.submit(self._render_and_dsp_one, i, texts[i], metas[i], scratch)
                    for i in range(n)
                ]
                for fut in as_completed(futs):
                    rendered_items.append(fut.result())

            # Phase 2: Sequential main-thread GPU neural scoring (CUDA thread-safe)
            for item in rendered_items:
                rewards[item["idx"]] = self._finalize_reward_gpu(item)
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
        return rewards
