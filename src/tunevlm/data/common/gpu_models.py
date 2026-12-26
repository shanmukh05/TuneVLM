"""Shared GPU model wrappers for Demucs, EmbeddingGemma 2, Open VLM, MiniMax-Music3 / ACE-Step 1.5, and neural scorers."""

from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any

import numpy as np


def _cleanup_gpu() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def l2_normalize(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.clip(norms, 1e-9, None)


# ==============================================================================
# 1. Demucs (htdemucs) Vocal Stripper & Music-to-Vocal Ratio Checker
# ==============================================================================
class DemucsVocalFilter:
    def __init__(self, model_name: str = "htdemucs") -> None:
        import torch
        from demucs.pretrained import get_model

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = get_model(model_name).to(self.device).eval()
        self.sr = int(self.model.samplerate)
        self.vocal_idx = self.model.sources.index("vocals")

    def separate_and_score(
        self,
        audio_path: Path,
        *,
        out_clean_wav: Path | None = None,
    ) -> dict[str, Any]:
        import soundfile as sf
        import torch
        from demucs.apply import apply_model

        from tunevlm.data.common.media_utils import decode_audio_ffmpeg

        stereo = decode_audio_ffmpeg(audio_path, sample_rate=self.sr, mono=False)
        wav = torch.from_numpy(stereo.T.copy()).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            orig_rms = float(torch.sqrt(torch.mean(wav[0] ** 2)).item())
            sources = apply_model(self.model, wav, shifts=0, split=True, progress=False)[0]
            vocals = sources[self.vocal_idx]
            no_vocals = sources.sum(dim=0) - vocals
            music_rms = float(torch.sqrt(torch.mean(no_vocals**2)).item())
            vocal_rms = float(torch.sqrt(torch.mean(vocals**2)).item())

        music_dbfs = round(20.0 * float(np.log10(max(music_rms, 1e-8))), 2)
        ratio = round(music_rms / (vocal_rms + 1e-6), 3)
        clean_energy_retention = round(min(1.0, music_rms / max(orig_rms, 1e-8)), 4)

        mono_music = no_vocals.mean(dim=0).cpu().numpy()
        # Measure fraction of 1-second windows that drop into silence/dialogue holes (< -34 dBFS)
        win_len = self.sr
        n_wins = max(1, len(mono_music) // win_len)
        quiet_wins = 0
        for w in range(n_wins):
            seg = mono_music[w * win_len : (w + 1) * win_len]
            seg_rms = float(np.sqrt(np.mean(seg**2) + 1e-12))
            if 20.0 * float(np.log10(max(seg_rms, 1e-8))) < -34.0:
                quiet_wins += 1
        quiet_frame_fraction = round(quiet_wins / float(n_wins), 4)

        if out_clean_wav is not None:
            out_clean_wav.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(out_clean_wav), mono_music, self.sr, subtype="PCM_16")

        return {
            "music_dbfs": music_dbfs,
            "music_to_vocal_ratio": ratio,
            "clean_energy_retention": clean_energy_retention,
            "quiet_frame_fraction": quiet_frame_fraction,
        }

    def close(self) -> None:
        del self.model
        _cleanup_gpu()


# ==============================================================================
# 2. Unified google/embeddinggemma-2 Encoder (Image / Audio / Video / Joint)
# ==============================================================================
class EmbeddingGemma2Encoder:
    """Selective-tower EmbeddingGemma 2 encoder via transformers (no sentence-transformers)."""

    def __init__(
        self,
        model_id: str = "google/embeddinggemma-2",
        *,
        mode: str = "image",
        truncate_dim: int = 256,
        device: str | None = None,
    ) -> None:
        import torch
        from transformers import AutoModel, AutoProcessor

        load_kwargs: dict[str, Any] = {}
        if device is None:
            load_kwargs["device_map"] = "auto"
        else:
            load_kwargs["dtype"] = torch.bfloat16 if device != "cpu" else torch.float32
        if mode in {"image", "video"}:
            load_kwargs["audio_config"] = None
        elif mode == "audio":
            load_kwargs["vision_config"] = None
        elif mode == "text":
            load_kwargs["vision_config"] = None
            load_kwargs["audio_config"] = None
        # mode == "all" keeps both vision and audio towers for cross-modal visual<->audio similarity

        self.model = AutoModel.from_pretrained(model_id, **load_kwargs).eval()
        if device is not None:
            self.model = self.model.to(device)
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.truncate_dim = truncate_dim

    def encode_conversations(
        self,
        conversations: list[list[dict[str, Any]]],
        *,
        batch_size: int = 8,
        max_soft_tokens: int = 70,
        fps: float | None = None,
        max_frames: int | None = None,
    ) -> np.ndarray:
        import torch
        import torch.nn.functional as F

        vecs: list[np.ndarray] = []
        for start in range(0, len(conversations), batch_size):
            batch = conversations[start : start + batch_size]
            kwargs: dict[str, Any] = {
                "tokenize": True,
                "return_dict": True,
                "return_tensors": "pt",
                "max_soft_tokens": max_soft_tokens,
            }
            if fps is not None:
                kwargs["fps"] = fps
            if max_frames is not None:
                kwargs["max_frames"] = max_frames
                kwargs["overflow_strategy"] = "uniform"

            inputs = self.processor.apply_chat_template(batch, **kwargs).to(self.model.device)
            with torch.inference_mode():
                hidden = self.model(**inputs).last_hidden_state
                mask = inputs["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
                normed = (
                    F.normalize(pooled[:, : self.truncate_dim].float(), p=2, dim=-1).cpu().numpy()
                )
            vecs.append(normed)
        return np.vstack(vecs).astype(np.float32)

    def close(self) -> None:
        del self.model
        del self.processor
        _cleanup_gpu()


def cluster_and_select_diverse(
    embeddings: np.ndarray,
    scores: np.ndarray,
    *,
    target_n: int,
    num_clusters: int = 150,
    min_dedup_dist: float = 0.08,
    group_labels: list[str] | None = None,
    group_quotas: dict[str, int] | None = None,
) -> tuple[list[int], np.ndarray]:
    """MiniBatchKMeans clustering + stratified intra-cluster deduplication."""
    from sklearn.cluster import MiniBatchKMeans

    n = len(embeddings)
    if n == 0:
        return [], np.array([], dtype=np.int32)
    k = min(num_clusters, max(2, n // 10))
    km = MiniBatchKMeans(n_clusters=k, batch_size=2048, random_state=42, n_init="auto")
    cluster_ids = km.fit_predict(embeddings)

    # Combine cluster centrality with item quality scores
    centroids = l2_normalize(km.cluster_centers_)
    centroid_sim = np.sum(embeddings * centroids[cluster_ids], axis=1)
    rank_score = 0.6 * scores + 0.4 * centroid_sim

    unique_clusters = np.unique(cluster_ids)
    per_cluster_quota = max(1, int(np.ceil(target_n / max(1, len(unique_clusters)))))
    selected: list[int] = []
    leftovers: list[tuple[float, int]] = []
    group_counts: dict[str, int] = {}

    def _can_take(idx: int) -> bool:
        if group_labels is None or group_quotas is None:
            return True
        g = group_labels[idx]
        cap = group_quotas.get(g)
        return cap is None or group_counts.get(g, 0) < cap

    for cid in unique_clusters:
        idxs = np.where(cluster_ids == cid)[0]
        order = idxs[np.argsort(-rank_score[idxs])]
        chosen: list[int] = []
        for idx in order:
            idx_i = int(idx)
            if len(chosen) >= per_cluster_quota or not _can_take(idx_i):
                leftovers.append((float(rank_score[idx_i]), idx_i))
                continue
            if not chosen or float(np.max(embeddings[chosen] @ embeddings[idx_i])) <= (
                1.0 - min_dedup_dist
            ):
                chosen.append(idx_i)
                if group_labels is not None:
                    g = group_labels[idx_i]
                    group_counts[g] = group_counts.get(g, 0) + 1
            else:
                leftovers.append((float(rank_score[idx_i]) * 0.5, idx_i))
        selected.extend(chosen)

    if len(selected) < target_n and leftovers:
        leftovers.sort(key=lambda x: -x[0])
        for _, idx_i in leftovers:
            if len(selected) >= target_n:
                break
            if idx_i not in selected and _can_take(idx_i):
                selected.append(idx_i)
                if group_labels is not None:
                    g = group_labels[idx_i]
                    group_counts[g] = group_counts.get(g, 0) + 1
    if len(selected) > target_n:
        selected.sort(key=lambda i: -rank_score[i])
        selected = selected[:target_n]
    return selected, cluster_ids


# ==============================================================================
# 3. Open-Weight VLM Image-to-Music Brief Captioner (Phase A, $0 API)
# ==============================================================================
class OpenVLMCaptioner:
    def __init__(self, model_id: str = "Qwen/Qwen2.5-VL-7B-Instruct") -> None:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.model_id = model_id
        self.processor = AutoProcessor.from_pretrained(model_id)
        if hasattr(self.processor, "tokenizer") and self.processor.tokenizer is not None:
            self.processor.tokenizer.padding_side = "left"
            if self.processor.tokenizer.pad_token_id is None:
                self.processor.tokenizer.pad_token_id = self.processor.tokenizer.eos_token_id
        load_kwargs: dict[str, Any] = {
            "dtype": torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            "device_map": "auto",
        }
        if torch.cuda.is_available():
            load_kwargs["attn_implementation"] = "sdpa"
        try:
            self.model = AutoModelForImageTextToText.from_pretrained(
                model_id, **load_kwargs
            ).eval()
        except Exception:
            load_kwargs.pop("attn_implementation", None)
            self.model = AutoModelForImageTextToText.from_pretrained(
                model_id, **load_kwargs
            ).eval()

    def _generate_batch(
        self,
        batch_messages: list[list[dict[str, Any]]],
        *,
        max_new_tokens: int = 384,
    ) -> list[dict[str, Any]]:
        import torch

        if not batch_messages:
            return []
        try:
            inputs = self.processor.apply_chat_template(
                batch_messages,
                tokenize=True,
                add_generation_prompt=True,
                padding=True,
                return_dict=True,
                return_tensors="pt",
            ).to(self.model.device)
            with torch.inference_mode():
                out_ids = self.model.generate(
                    **inputs, max_new_tokens=max_new_tokens, do_sample=True, temperature=0.7
                )
            gen_ids = out_ids[:, inputs["input_ids"].shape[1] :]
            decoded = self.processor.batch_decode(gen_ids, skip_special_tokens=True)
            return [_parse_json_lenient(raw.strip()) for raw in decoded]
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if len(batch_messages) == 1:
                raise
            mid = len(batch_messages) // 2
            return self._generate_batch(
                batch_messages[:mid], max_new_tokens=max_new_tokens
            ) + self._generate_batch(batch_messages[mid:], max_new_tokens=max_new_tokens)

    def caption_images_batch(
        self,
        items: list[tuple[Path, str]],
        *,
        max_side_px: int = 512,
        max_new_tokens: int = 384,
    ) -> list[dict[str, Any]]:
        """Caption a batch of (image_path, prompt_text) pairs in one GPU forward pass."""
        from PIL import Image

        batch_messages: list[list[dict[str, Any]]] = []
        for image_path, prompt_text in items:
            img = Image.open(image_path).convert("RGB")
            w, h = img.size
            if max(w, h) > max_side_px:
                scale = max_side_px / float(max(w, h))
                img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))))
            batch_messages.append(
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": img},
                            {"type": "text", "text": prompt_text},
                        ],
                    }
                ]
            )
        return self._generate_batch(batch_messages, max_new_tokens=max_new_tokens)

    def caption_image(
        self, image_path: Path, prompt_text: str, *, max_new_tokens: int = 384
    ) -> dict[str, Any]:
        return self.caption_images_batch(
            [(image_path, prompt_text)], max_new_tokens=max_new_tokens
        )[0]

    def caption_video_frames_batch(
        self,
        items: list[tuple[list[Path], str]],
        *,
        max_frames: int = 6,
        max_side_px: int = 384,
        max_new_tokens: int = 384,
    ) -> list[dict[str, Any]]:
        """Caption a batch of (frame_paths, prompt_text) video items in one GPU forward pass."""
        from PIL import Image

        results: list[dict[str, Any] | None] = [None] * len(items)
        active_indices: list[int] = []
        batch_messages: list[list[dict[str, Any]]] = []

        for idx, (frame_paths, prompt_text) in enumerate(items):
            if not frame_paths:
                results[idx] = {
                    "music_prompt": "Pure instrumental cinematic music.",
                    "genre": "instrumental",
                }
                continue
            if len(frame_paths) > max_frames:
                sel = np.linspace(0, len(frame_paths) - 1, max_frames, dtype=int)
                chosen = [frame_paths[int(i)] for i in sel]
            else:
                chosen = list(frame_paths)

            content: list[dict[str, Any]] = []
            for fp in chosen:
                img = Image.open(fp).convert("RGB")
                w, h = img.size
                if max(w, h) > max_side_px:
                    scale = max_side_px / float(max(w, h))
                    img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))))
                content.append({"type": "image", "image": img})
            content.append({"type": "text", "text": prompt_text})
            batch_messages.append([{"role": "user", "content": content}])
            active_indices.append(idx)

        if batch_messages:
            parsed = self._generate_batch(batch_messages, max_new_tokens=max_new_tokens)
            for idx, brief in zip(active_indices, parsed, strict=True):
                results[idx] = brief

        return [
            r or {"music_prompt": "Pure instrumental cinematic music.", "genre": "instrumental"}
            for r in results
        ]

    def caption_video_frames(
        self,
        frame_paths: list[Path],
        prompt_text: str,
        *,
        max_frames: int = 6,
        max_side_px: int = 384,
        max_new_tokens: int = 384,
    ) -> dict[str, Any]:
        """Caption a sequential list of video keyframes into a structured instrumental music brief."""
        return self.caption_video_frames_batch(
            [(frame_paths, prompt_text)],
            max_frames=max_frames,
            max_side_px=max_side_px,
            max_new_tokens=max_new_tokens,
        )[0]

    def close(self) -> None:
        del self.model
        del self.processor
        _cleanup_gpu()


def _parse_json_lenient(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            return json.loads(cleaned[start : end + 1])
        except ValueError:
            pass
    return {"music_prompt": cleaned, "genre": "instrumental"}


# ==============================================================================
# 4. Pluggable Open-Weight T2M Synthesizer (Stable Audio 3 Medium | ACE-Step 1.5 | MiniMax-Music3)
# ==============================================================================
class OpenT2MSynthesizer:
    """Supports batched Stable Audio 3 Medium/Small (default), batched ACE-Step 1.5, and MiniMax-Music3."""

    def __init__(
        self,
        *,
        backend: str = "stable_audio_3_medium",
        model_id: str | None = None,
        acestep_config: str = "acestep-v15-xl-turbo",
        acestep_infer_steps: int = 8,
        sa3_steps: int = 8,
        sa3_cfg_scale: float = 1.0,
    ) -> None:
        import os

        import torch

        self.backend = backend
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.pipe: Any = None
        self.handler: Any = None
        self.sa3_model: Any = None
        self.sample_rate = 48000 if backend == "ace_step_1_5" else 44100
        self.acestep_config = acestep_config
        self.acestep_infer_steps = int(acestep_infer_steps)
        self.sa3_steps = int(sa3_steps)
        self.sa3_cfg_scale = float(sa3_cfg_scale)

        if backend in {"stable_audio_3_medium", "stable_audio_3_small"}:
            from stable_audio_3 import StableAudioModel

            sa3_name = "medium" if backend == "stable_audio_3_medium" else "small-music"
            self.model_id = model_id or (
                "stabilityai/stable-audio-3-medium"
                if sa3_name == "medium"
                else "stabilityai/stable-audio-3-small-music"
            )
            self.sa3_model = StableAudioModel.from_pretrained(
                sa3_name,
                device=self.device,
                model_half=(self.device == "cuda"),
            )
            self.sample_rate = int(getattr(self.sa3_model.model, "sample_rate", 44100))
        elif backend == "ace_step_1_5":
            # transformers>=5 initializes models under torch.device("meta"), where
            # vector_quantize_pytorch.ResidualFSQ asserts (levels_tensor > 1).all().
            # Scope FSQ/ResidualFSQ init to CPU so weights load cleanly under transformers v5.
            try:
                from vector_quantize_pytorch import FSQ, ResidualFSQ

                for _cls in (FSQ, ResidualFSQ):
                    if not getattr(_cls, "_tunevlm_meta_safe", False):
                        _orig_init = _cls.__init__

                        def _make_safe(fn: Any) -> Any:
                            def _wrapped(this: Any, *args: Any, **kwargs: Any) -> Any:
                                with torch.device("cpu"):
                                    return fn(this, *args, **kwargs)

                            return _wrapped

                        _cls.__init__ = _make_safe(_orig_init)
                        _cls._tunevlm_meta_safe = True
            except ImportError:
                pass

            from acestep.handler import AceStepHandler

            self.model_id = model_id or acestep_config
            hf_cache = os.environ.get("HF_HUB_CACHE")
            project_root = (
                str(Path(hf_cache).parent / "acestep")
                if hf_cache
                else str(Path(".cache/acestep").resolve())
            )
            Path(project_root).mkdir(parents=True, exist_ok=True)
            self.handler = AceStepHandler()
            status_msg, ok = self.handler.initialize_service(
                project_root=project_root,
                config_path=acestep_config,
                device=self.device,
                use_flash_attention=False,
                compile_model=False,
                offload_to_cpu=False,
                prefer_source="huggingface",
            )
            if not ok:
                raise RuntimeError(f"ACE-Step 1.5 initialization failed: {status_msg}")
            self.sample_rate = int(getattr(self.handler, "sample_rate", 48000))
        elif backend == "minimax_music3":
            self.model_id = model_id or "MiniMaxAI/MiniMax-Music3"
            from diffusers import ModularPipeline

            self.pipe = ModularPipeline.from_pretrained(self.model_id)
            self.pipe.load_components(
                dtype=torch.bfloat16 if self.device == "cuda" else torch.float32
            )
            if self.device == "cuda":
                self.pipe.to("cuda")
            self.sample_rate = int(getattr(self.pipe, "sampling_rate", 44100))
        else:
            raise ValueError(
                f"Unsupported T2M backend '{backend}'. "
                "Use 'stable_audio_3_medium', 'stable_audio_3_small', 'ace_step_1_5', or 'minimax_music3'."
            )

    @staticmethod
    def _enforce_no_vocal_prompt(music_prompt: str) -> str:
        clean_prompt = " ".join(music_prompt.split())
        no_vocal_rule = (
            "Vocals: STRICTLY NONE. 100% pure instrumental music only — NO vocals, NO singing, "
            "NO human voice, NO humming, NO vocal chops, NO choir, NO ad-libs, NO speech at any cost."
        )
        return f"{no_vocal_rule} {clean_prompt} {no_vocal_rule}"

    @staticmethod
    def _clean_sa3_prompt(
        music_prompt: str, *, bpm: float | int | None = None, key: str | None = None
    ) -> str:
        """Format natural-language instrumental caption for Stable Audio 3's T5Gemma encoder.

        Strips MiniMax/ACE-Step [section] brackets and verbose negative vocal lists (which can
        prime vocal tokens when cfg_scale=1.0) while preserving genre, instruments, mood, BPM & key.
        """
        import re

        txt = " ".join(str(music_prompt).split())
        txt = re.sub(r"Vocals:\s*(?:STRICTLY\s+)?NONE[^.]*\.\s*", "", txt, flags=re.IGNORECASE)
        txt = re.sub(
            r"Purely instrumental studio recording,\s*zero vocals[^.]*\.\s*",
            "Pure instrumental studio music. ",
            txt,
            flags=re.IGNORECASE,
        )
        txt = re.sub(r"\[(?:intro|instrumental|bridge|solo|outro|verse|chorus|break)\]\s*", "", txt, flags=re.IGNORECASE)
        txt = " ".join(txt.split()).strip(" ,.-")
        extras: list[str] = []
        if "instrumental" not in txt.lower():
            extras.append("pure instrumental music")
        if isinstance(bpm, (int, float)) and 30 <= float(bpm) <= 300 and "bpm" not in txt.lower():
            extras.append(f"{int(round(float(bpm)))} BPM")
        if key and str(key).strip() and str(key).strip().lower() not in txt.lower():
            extras.append(str(key).strip())
        if extras:
            txt = f"{txt}. {', '.join(extras)}."
        return txt

    def synthesize_batch(self, batch_specs: list[dict[str, Any]]) -> list[Path]:
        """Generate multiple distinct instrumental tracks in a single batched GPU forward pass.

        Each spec dict must contain:
            - music_prompt: str
            - duration_sec: float
            - out_wav: Path
        Optional keys:
            - bpm: float | int | None
            - key: str | None
            - seed: int (default 42 + i)
        """
        import soundfile as sf
        import torch

        if not batch_specs:
            return []

        if self.backend in {"stable_audio_3_medium", "stable_audio_3_small"}:
            written: list[Path] = []
            # Batch up to 8 distinct prompts per forward pass
            for start in range(0, len(batch_specs), 8):
                chunk = batch_specs[start : start + 8]
                prompts: list[str] = []
                gen_durs: list[float] = []
                for spec in chunk:
                    prompts.append(
                        self._clean_sa3_prompt(
                            str(spec["music_prompt"]),
                            bpm=spec.get("bpm"),
                            key=spec.get("key"),
                        )
                    )
                    dur = float(max(20.0, min(60.0, float(spec["duration_sec"]))))
                    gen_durs.append(float(min(60.0, dur + 4.0)))

                neg = (
                    ["vocals, singing, human voice, speech, choir, humming, rap, distortion"]
                    * len(chunk)
                    if self.sa3_cfg_scale > 1.0
                    else None
                )
                seed = int(chunk[0].get("seed", 42 + start))
                with torch.inference_mode():
                    audio_batch = self.sa3_model.generate(
                        prompt=prompts,
                        negative_prompt=neg,
                        duration=gen_durs,
                        steps=self.sa3_steps,
                        cfg_scale=self.sa3_cfg_scale,
                        batch_size=len(chunk),
                        truncate_output_to_duration=False,
                        chunked_decode=True,
                        seed=seed,
                    )

                for i, spec in enumerate(chunk):
                    out_wav = Path(spec["out_wav"])
                    out_wav.parent.mkdir(parents=True, exist_ok=True)
                    wav_t = audio_batch[i]
                    n_samples = min(wav_t.shape[-1], int(round(gen_durs[i] * self.sample_rate)))
                    audio_np = wav_t[..., :n_samples].detach().float().cpu().numpy()
                    if (
                        audio_np.ndim == 2
                        and audio_np.shape[0] <= 2
                        and audio_np.shape[1] > audio_np.shape[0]
                    ):
                        audio_np = audio_np.T
                    sf.write(str(out_wav), audio_np, self.sample_rate, subtype="PCM_16")
                    written.append(out_wav)
            return written

        if self.backend == "ace_step_1_5":
            # ACE-Step service_generate supports up to 8 distinct prompts per forward pass
            written: list[Path] = []
            for start in range(0, len(batch_specs), 8):
                chunk = batch_specs[start : start + 8]
                bsz = len(chunk)
                captions: list[str] = []
                metas: list[dict[str, Any]] = []
                seeds: list[int] = []
                durs: list[float] = []

                for i, spec in enumerate(chunk):
                    clean = " ".join(str(spec["music_prompt"]).split())
                    captions.append(
                        f"pure instrumental, no vocals, no singing, no human voice, no choir, {clean}"
                    )
                    dur = float(max(20.0, min(60.0, float(spec["duration_sec"]))))
                    # Add a small 4s margin so smart_slice can pick the cleanest bar-aligned window
                    gen_dur = float(min(60.0, dur + 4.0))
                    durs.append(gen_dur)
                    bpm_val = spec.get("bpm")
                    bpm_clean: Any = (
                        int(round(float(bpm_val)))
                        if isinstance(bpm_val, (int, float)) and 30 <= float(bpm_val) <= 300
                        else "N/A"
                    )
                    key_clean = str(spec.get("key") or "").strip() or "N/A"
                    metas.append(
                        {
                            "bpm": bpm_clean,
                            "keyscale": key_clean,
                            "timesignature": "4",
                            "duration": int(round(gen_dur)),
                        }
                    )
                    seeds.append(int(spec.get("seed", 42 + start + i)))

                max_dur = max(durs)
                target_wavs = torch.stack(
                    [self.handler.create_target_wavs(max_dur) for _ in range(bsz)], dim=0
                )
                is_turbo = "turbo" in self.acestep_config.lower()
                with torch.inference_mode():
                    outputs = self.handler.service_generate(
                        captions=captions,
                        lyrics=["[Instrumental]"] * bsz,
                        target_wavs=target_wavs,
                        metas=metas,
                        vocal_languages=["unknown"] * bsz,
                        infer_steps=self.acestep_infer_steps,
                        guidance_scale=1.0 if is_turbo else 7.0,
                        shift=3.0 if is_turbo else 1.0,
                        seed=seeds,
                        task_type="text2music",
                    )
                    pred_latents, time_costs = self.handler._prepare_generate_music_decode_state(
                        outputs=outputs,
                        infer_steps_for_progress=self.acestep_infer_steps,
                        actual_batch_size=bsz,
                        audio_duration=max_dur,
                        latent_shift=0.0,
                        latent_rescale=1.0,
                    )
                    pred_wavs, _, _ = self.handler._decode_generate_music_pred_latents(
                        pred_latents=pred_latents,
                        progress=lambda *a, **kw: None,
                        use_tiled_decode=True,
                        time_costs=time_costs,
                    )

                for i, spec in enumerate(chunk):
                    out_wav = Path(spec["out_wav"])
                    out_wav.parent.mkdir(parents=True, exist_ok=True)
                    wav_t = pred_wavs[i]
                    n_samples = min(wav_t.shape[-1], int(round(durs[i] * self.sample_rate)))
                    audio_np = wav_t[..., :n_samples].detach().float().cpu().numpy()
                    if (
                        audio_np.ndim == 2
                        and audio_np.shape[0] <= 2
                        and audio_np.shape[1] > audio_np.shape[0]
                    ):
                        audio_np = audio_np.T
                    sf.write(str(out_wav), audio_np, self.sample_rate, subtype="PCM_16")
                    written.append(out_wav)
            return written

        # MiniMax-Music3 fallback: sequential per item (ModularPipeline runs single prompt)
        return [
            self.synthesize(
                music_prompt=str(spec["music_prompt"]),
                duration_sec=float(spec["duration_sec"]),
                out_wav=Path(spec["out_wav"]),
                bpm=spec.get("bpm"),
                key=spec.get("key"),
                seed=int(spec.get("seed", 42 + i)),
            )
            for i, spec in enumerate(batch_specs)
        ]

    def synthesize(
        self,
        *,
        music_prompt: str,
        duration_sec: float,
        out_wav: Path,
        bpm: float | None = None,
        key: str | None = None,
        seed: int = 42,
    ) -> Path:
        if self.backend in {"stable_audio_3_medium", "stable_audio_3_small", "ace_step_1_5"}:
            return self.synthesize_batch(
                [
                    {
                        "music_prompt": music_prompt,
                        "duration_sec": duration_sec,
                        "out_wav": out_wav,
                        "bpm": bpm,
                        "key": key,
                        "seed": seed,
                    }
                ]
            )[0]

        import soundfile as sf
        import torch

        out_wav.parent.mkdir(parents=True, exist_ok=True)
        generator = torch.Generator(device=self.device).manual_seed(seed)
        full_prompt = self._enforce_no_vocal_prompt(music_prompt)

        with torch.inference_mode():
            target_bound = float(min(60.0, max(35.0, duration_sec + 15.0)))
            inst_lyrics = "[intro]\n[instrumental]\n[bridge]\n[solo]\n[outro]"
            audios = self.pipe(
                prompt=full_prompt,
                lyrics=inst_lyrics,
                audio_duration=target_bound,
                generator=generator,
                output="audios",
            )
            audio = audios[0]
            sr = int(getattr(self.pipe, "sampling_rate", self.sample_rate))

        if hasattr(audio, "detach"):
            audio_np = audio.detach().float().cpu().numpy()
        else:
            audio_np = np.asarray(audio, dtype=np.float32)
        audio_np = np.squeeze(audio_np)
        if audio_np.ndim == 2 and audio_np.shape[0] <= 2 and audio_np.shape[1] > audio_np.shape[0]:
            audio_np = audio_np.T
        sf.write(str(out_wav), audio_np, sr, subtype="PCM_16")
        return out_wav

    def close(self) -> None:
        if self.pipe is not None:
            del self.pipe
            self.pipe = None
        if self.handler is not None:
            del self.handler
            self.handler = None
        if self.sa3_model is not None:
            del self.sa3_model
            self.sa3_model = None
        _cleanup_gpu()


# ==============================================================================
# 5. Neural Audio Similarity & Aesthetics Scorer (CLAP + MERT + Audiobox)
# ==============================================================================
class NeuralAudioScorer:
    """Lazy-loading GPU scorer enriching AudioDiffMetrics with CLAP, MERT, and Audiobox Aesthetics."""

    def __init__(
        self,
        *,
        enable_clap: bool = True,
        enable_mert: bool = True,
        enable_audiobox: bool = True,
        device: str | None = None,
    ) -> None:
        import torch

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.enable_clap = enable_clap
        self.enable_mert = enable_mert
        self.enable_audiobox = enable_audiobox
        self._clap: Any = None
        self._mert: Any = None
        self._mert_proc: Any = None
        self._audiobox: Any = None
        self._warned_scorers: set[str] = set()

    def _warn_once(self, scorer_name: str, exc: Exception) -> None:
        if scorer_name not in self._warned_scorers:
            self._warned_scorers.add(scorer_name)
            import sys

            print(
                f"[neural-scorer] WARNING: {scorer_name} scoring failed ({type(exc).__name__}: {exc})",
                file=sys.stderr,
                flush=True,
            )

    def _load_clap(self) -> None:
        if self._clap is None and self.enable_clap:
            import laion_clap
            from huggingface_hub import hf_hub_download

            model = laion_clap.CLAP_Module(enable_fusion=False, device=self.device)
            try:
                ckpt_path = hf_hub_download(
                    repo_id="lukewys/laion_clap",
                    filename="630k-audioset-best.pt",
                )
                model.load_ckpt(ckpt=ckpt_path)
            except Exception:
                model.load_ckpt()
            self._clap = model

    def _load_mert(self) -> None:
        if self._mert is None and self.enable_mert:
            from transformers import AutoModel, Wav2Vec2FeatureExtractor

            repo = "m-a-p/MERT-v1-330M"
            self._mert_proc = Wav2Vec2FeatureExtractor.from_pretrained(repo, trust_remote_code=True)
            self._mert = (
                AutoModel.from_pretrained(repo, trust_remote_code=True).to(self.device).eval()
            )

    def _load_audiobox(self) -> None:
        if self._audiobox is None and self.enable_audiobox:
            from audiobox_aesthetics.infer import initialize_predictor

            self._audiobox = initialize_predictor()

    def enrich_metrics(
        self,
        metrics: Any,
        *,
        ref_audio_path: Path | None,
        rendered_wav_path: Path,
        prompt_text: str | None = None,
    ) -> None:
        import torch

        from tunevlm.data.common.media_utils import decode_audio_ffmpeg

        if self.enable_clap and (ref_audio_path is not None or prompt_text):
            try:
                self._load_clap()
                files = [str(rendered_wav_path)] + ([str(ref_audio_path)] if ref_audio_path else [])
                emb = self._clap.get_audio_embedding_from_filelist(x=files, use_tensor=False)
                rend_e = emb[0]
                if ref_audio_path and len(emb) > 1:
                    ref_e = emb[1]
                    cos = float(
                        np.dot(rend_e, ref_e)
                        / max(np.linalg.norm(rend_e) * np.linalg.norm(ref_e), 1e-8)
                    )
                    metrics.clap_audio_sim = round(cos, 4)
                if prompt_text:
                    txt_e = self._clap.get_text_embedding([prompt_text], use_tensor=False)[0]
                    cos_t = float(
                        np.dot(rend_e, txt_e)
                        / max(np.linalg.norm(rend_e) * np.linalg.norm(txt_e), 1e-8)
                    )
                    metrics.clap_text_sim = round(cos_t, 4)
            except Exception as exc:
                self._warn_once("clap", exc)

        if self.enable_mert and ref_audio_path and ref_audio_path.is_file():
            try:
                self._load_mert()
                vecs = []
                for p in (ref_audio_path, rendered_wav_path):
                    wav = decode_audio_ffmpeg(p, sample_rate=24000, mono=True)
                    inputs = self._mert_proc(wav, sampling_rate=24000, return_tensors="pt").to(
                        self.device
                    )
                    with torch.inference_mode():
                        hidden = self._mert(**inputs, output_hidden_states=True).hidden_states[-1]
                    vecs.append(hidden.mean(dim=1).squeeze(0).float().cpu().numpy())
                cos_m = float(
                    np.dot(vecs[0], vecs[1])
                    / max(np.linalg.norm(vecs[0]) * np.linalg.norm(vecs[1]), 1e-8)
                )
                metrics.mert_audio_sim = round(cos_m, 4)
            except Exception as exc:
                self._warn_once("mert", exc)

        if self.enable_audiobox:
            try:
                import soundfile as sf

                self._load_audiobox()
                arr, sr = sf.read(str(rendered_wav_path), dtype="float32", always_2d=True)
                wav_tensor = torch.from_numpy(arr.T.copy())
                scores = self._audiobox.forward([{"path": wav_tensor, "sample_rate": int(sr)}])[0]
                metrics.audiobox_pq = round(float(scores.get("PQ", 0.0)), 4)
                metrics.audiobox_ce = round(float(scores.get("CE", 0.0)), 4)
                metrics.audiobox_pc = round(float(scores.get("PC", 0.0)), 4)
                metrics.audiobox_cu = round(float(scores.get("CU", 0.0)), 4)
            except Exception as exc:
                self._warn_once("audiobox", exc)
