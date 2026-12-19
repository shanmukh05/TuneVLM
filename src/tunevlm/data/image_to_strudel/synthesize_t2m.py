"""Pluggable Open-Weight Text-to-Music synthesis (MiniMax-Music3 | ACE-Step 1.5) + Demucs & EmbeddingGemma filter."""

from __future__ import annotations

from typing import Any

import numpy as np
from tqdm import tqdm

from tunevlm.data.common.config import data_root_path, resolve_tier_value, stage_dir
from tunevlm.data.common.gpu_models import (
    DemucsVocalFilter,
    EmbeddingGemma2Encoder,
    OpenT2MSynthesizer,
)
from tunevlm.data.common.media_utils import read_manifest_parquet, write_manifest_parquet
from tunevlm.data.common.schemas import SourceItem
from tunevlm.data.text_to_strudel.smart_slice import smart_slice_audio_file


def synthesize_image_music(
    cfg: dict[str, Any], *, refresh_t2m: bool = False, on_checkpoint: Any | None = None
) -> dict[str, Any]:
    """Synthesize 20-40s instrumental audio from VLM image briefs in mini-batches, verify no vocals, and filter by alignment."""
    root = data_root_path(cfg)
    sdir = stage_dir(cfg)
    tier = cfg["tier"]
    prep = cfg["sample_prep"]
    t2m_cfg = prep["t2m_synthesis"]
    target_n = resolve_tier_value(prep["target_pairs"], tier)

    manifest_path = sdir / "manifest.parquet"
    items = read_manifest_parquet(manifest_path, SourceItem)
    if not items:
        raise FileNotFoundError(f"Missing captioned manifest at {manifest_path}")

    backend = str(t2m_cfg.get("backend", "stable_audio_3_medium"))
    batch_size = max(1, min(8, int(t2m_cfg.get("batch_size", 4))))
    acestep_config = str(t2m_cfg.get("acestep_config", "acestep-v15-xl-turbo"))
    acestep_steps = int(t2m_cfg.get("acestep_infer_steps", 8))
    sa3_steps = int(t2m_cfg.get("sa3_steps", 8))
    sa3_cfg_scale = float(t2m_cfg.get("sa3_cfg_scale", 1.0))
    model_id = (
        t2m_cfg.get("minimax_model_id")
        if backend == "minimax_music3"
        else (acestep_config if backend == "ace_step_1_5" else None)
    )
    raw_dir = sdir / "_tmp_raw" / "t2m"
    out_dir = sdir / "media" / "audio"
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    synth = OpenT2MSynthesizer(
        backend=backend,
        model_id=model_id,
        acestep_config=acestep_config,
        acestep_infer_steps=acestep_steps,
        sa3_steps=sa3_steps,
        sa3_cfg_scale=sa3_cfg_scale,
    )
    demucs = (
        DemucsVocalFilter(cfg["audio"].get("demucs_model", "htdemucs"))
        if bool(t2m_cfg.get("run_demucs_vocal_check", True))
        else None
    )

    slice_cfg = {
        "min_duration_sec": float(cfg["audio"].get("min_duration_sec", 20.0)),
        "max_duration_sec": float(cfg["audio"].get("max_duration_sec", 40.0)),
        "snap_bar_counts": [8, 12, 16, 20],
        "min_active_rms_dbfs": float(t2m_cfg.get("min_rms_dbfs", -38.0)),
        "skip_intro_max_sec": 6.0,
        "run_demucs_vocal_check": bool(t2m_cfg.get("run_demucs_vocal_check", True)),
        "min_music_to_vocal_ratio": float(t2m_cfg.get("min_music_to_vocal_ratio", 2.2)),
    }

    surviving: list[SourceItem] = []
    pending: list[tuple[int, SourceItem]] = []
    for idx, item in enumerate(items):
        clean_wav = out_dir / f"{item.sample_id}.wav"
        if not refresh_t2m and clean_wav.exists() and item.audio_path:
            surviving.append(item)
        else:
            if refresh_t2m and clean_wav.exists():
                clean_wav.unlink(missing_ok=True)
            pending.append((idx, item))

    try:
        pbar = tqdm(total=len(pending), desc=f"2A T2M Synthesis ({backend}, bs={batch_size})")
        for start in range(0, len(pending), batch_size):
            chunk = pending[start : start + batch_size]
            batch_specs: list[dict[str, Any]] = []
            chunk_meta: list[tuple[SourceItem, Any, Any]] = []

            for idx, item in chunk:
                brief = item.music_brief or {}
                prompt = str(
                    brief.get("music_prompt")
                    or f"Purely instrumental {item.genre_hint} music, no vocals."
                )
                dur = float(brief.get("target_duration_sec") or item.duration_sec or 30.0)
                raw_wav = raw_dir / f"{item.sample_id}_raw.wav"
                clean_wav = out_dir / f"{item.sample_id}.wav"
                batch_specs.append(
                    {
                        "music_prompt": prompt,
                        "duration_sec": dur,
                        "out_wav": raw_wav,
                        "bpm": item.est_bpm,
                        "key": brief.get("key"),
                        "seed": 2000 + idx,
                    }
                )
                chunk_meta.append((item, raw_wav, clean_wav))

            try:
                synth.synthesize_batch(batch_specs)
            except Exception as exc:
                print(f"[2a-t2m] Batch synthesis error ({exc}); skipping batch.")
                for _, rw, _ in chunk_meta:
                    rw.unlink(missing_ok=True)
                pbar.update(len(chunk))
                continue

            for item, raw_wav, clean_wav in chunk_meta:
                try:
                    win, metrics = smart_slice_audio_file(
                        raw_wav,
                        clean_wav,
                        slice_cfg=slice_cfg,
                        demucs_filter=demucs,
                    )
                except Exception as exc:
                    print(f"[2a-t2m] Skipped {item.sample_id}: {exc}")
                    raw_wav.unlink(missing_ok=True)
                    pbar.update(1)
                    continue
                raw_wav.unlink(missing_ok=True)
                if win is None:
                    pbar.update(1)
                    continue

                item.audio_path = str(clean_wav.relative_to(root))
                item.duration_sec = win.duration_sec
                item.est_bpm = win.est_bpm
                item.prep_metrics.update(
                    {**metrics, "t2m_backend": backend, "t2m_batch_size": batch_size}
                )
                surviving.append(item)
                pbar.update(1)
            write_manifest_parquet(manifest_path, items)
            if on_checkpoint is not None and (start // batch_size) % 10 == 9:
                on_checkpoint()
        pbar.close()
    finally:
        synth.close()
        if demucs is not None:
            demucs.close()

    # Cross-modal EmbeddingGemma 2 image-audio alignment filter (drop bottom 15%)
    drop_q = float(t2m_cfg.get("drop_bottom_alignment_quantile", 0.15))
    if surviving and drop_q > 0 and len(surviving) > 5:
        try:
            emb_model = prep["clustering"].get("embedding_model", "google/embeddinggemma-2")
            dim = int(prep["clustering"].get("truncate_dim", 256))
            img_enc = EmbeddingGemma2Encoder(emb_model, mode="image", truncate_dim=dim)
            try:
                img_vecs = img_enc.encode_conversations(
                    [
                        [
                            {"role": "system", "content": "task: retrieval | query: "},
                            {
                                "role": "user",
                                "content": [{"type": "image", "url": str(root / x.image_path)}],
                            },
                        ]
                        for x in surviving
                    ],
                    batch_size=16,
                )
            finally:
                img_enc.close()

            aud_enc = EmbeddingGemma2Encoder(emb_model, mode="audio", truncate_dim=dim)
            try:
                aud_vecs = aud_enc.encode_conversations(
                    [
                        [
                            {"role": "system", "content": "task: retrieval | document: "},
                            {
                                "role": "user",
                                "content": [{"type": "audio", "url": str(root / x.audio_path)}],
                            },
                        ]
                        for x in surviving
                    ],
                    batch_size=8,
                )
            finally:
                aud_enc.close()

            sims = np.sum(img_vecs * aud_vecs, axis=1)
            cutoff = float(np.quantile(sims, drop_q))
            kept_aligned: list[SourceItem] = []
            for item, sim in zip(surviving, sims, strict=True):
                item.prep_metrics["image_audio_sim"] = round(float(sim), 4)
                if float(sim) >= cutoff:
                    kept_aligned.append(item)
                elif item.audio_path:
                    (root / item.audio_path).unlink(missing_ok=True)
            kept_aligned.sort(key=lambda x: -float(x.prep_metrics.get("image_audio_sim", 0.0)))
            surviving = kept_aligned[:target_n]
        except Exception as exc:
            print(f"[2a-align] Warning: EmbeddingGemma audio alignment skipped ({exc}); keeping surviving clips.")
            surviving = surviving[:target_n]

    write_manifest_parquet(manifest_path, surviving)
    return {
        "stage_id": "03_image_to_strudel",
        "backend": backend,
        "final_pairs": len(surviving),
    }
