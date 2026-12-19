"""Open-weight Text-to-Music supplement (30% of Stage 1A) grounded in MidiCaps + MusicCaps + MusicBench captions."""

from __future__ import annotations

from typing import Any

from tqdm import tqdm

from tunevlm.data.common.config import data_root_path, resolve_tier_value, stage_dir
from tunevlm.data.common.gpu_models import DemucsVocalFilter, OpenT2MSynthesizer
from tunevlm.data.common.media_utils import read_manifest_parquet, write_manifest_parquet
from tunevlm.data.common.schemas import SourceItem
from tunevlm.data.text_to_strudel.prompt_pool import sample_open_t2m_briefs
from tunevlm.data.text_to_strudel.smart_slice import smart_slice_audio_file


def synthesize_text_t2m_supplement(
    cfg: dict[str, Any], *, refresh_t2m: bool = False, on_checkpoint: Any | None = None
) -> dict[str, Any]:
    """Generate the 30% Open T2M slice for Stage 1A using real 40/30/30 MidiCaps/MusicCaps/MusicBench prompts."""
    root = data_root_path(cfg)
    sdir = stage_dir(cfg)
    tier = cfg["tier"]
    prep = cfg["sample_prep"]
    total_target = resolve_tier_value(prep["target_tracks"], tier)
    t2m_share = float(prep["source_shares"].get("open_t2m", 0.30))
    target_t2m = max(1, round(total_target * t2m_share)) if t2m_share > 0 else 0
    if target_t2m == 0:
        return {"synthesized": 0}

    t2m_cfg = prep["open_t2m"]
    slice_cfg = {
        **prep["smart_slice"],
        "skip_intro_max_sec": min(5.0, float(prep["smart_slice"].get("skip_intro_max_sec", 5.0))),
    }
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

    manifest_path = sdir / "manifest.parquet"
    existing = read_manifest_parquet(manifest_path, SourceItem)

    if refresh_t2m:
        kept_real: list[SourceItem] = []
        for item in existing:
            if item.source.startswith("open_t2m"):
                if item.audio_path:
                    (root / item.audio_path).unlink(missing_ok=True)
            else:
                kept_real.append(item)
        existing = kept_real
        write_manifest_parquet(manifest_path, existing)

    existing_seeds = {item.seed_id for item in existing}
    already_t2m = sum(1 for item in existing if item.source.startswith("open_t2m"))
    remaining = max(0, target_t2m - already_t2m)
    if remaining == 0:
        return {"synthesized": 0, "existing_t2m": already_t2m}

    # Over-sample 1.5x prompts in case Demucs vocal check rejects any track
    candidate_briefs = sample_open_t2m_briefs(
        count=max(remaining + 3, int(round(remaining * 1.5))),
        t2m_cfg=t2m_cfg,
        min_duration_sec=float(slice_cfg.get("min_duration_sec", 20.0)),
        max_duration_sec=float(slice_cfg.get("max_duration_sec", 40.0)),
    )
    filtered_briefs = [b for b in candidate_briefs if str(b["source_seed_id"]) not in existing_seeds]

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
        if slice_cfg.get("run_demucs_vocal_check")
        else None
    )

    raw_dir = sdir / "_tmp_raw" / "open_t2m"
    out_dir = sdir / "media" / "audio"
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    new_items: list[SourceItem] = []
    source_counts: dict[str, int] = {}
    try:
        pbar = tqdm(total=remaining, desc=f"1A Open T2M ({backend}, bs={batch_size})")
        cursor = 0
        while len(new_items) < remaining and cursor < len(filtered_briefs):
            need = remaining - len(new_items)
            take = min(batch_size, need, len(filtered_briefs) - cursor)
            chunk_briefs = filtered_briefs[cursor : cursor + take]
            batch_specs: list[dict[str, Any]] = []
            meta_rows: list[tuple[dict[str, Any], str, str, Any, Any]] = []

            for offset, brief in enumerate(chunk_briefs):
                idx = cursor + offset
                psrc = str(brief["prompt_source"])
                tmp_id = f"1a_t2m_tmp_{idx:05d}"
                raw_wav = raw_dir / f"{tmp_id}_raw.wav"
                batch_specs.append(
                    {
                        "music_prompt": brief["music_prompt"],
                        "duration_sec": float(brief["target_duration_sec"]),
                        "out_wav": raw_wav,
                        "bpm": brief.get("bpm"),
                        "key": brief.get("key") or None,
                        "seed": 3000 + idx,
                    }
                )
                meta_rows.append((brief, psrc, str(brief["source_seed_id"]), raw_wav, idx))
            cursor += take

            try:
                synth.synthesize_batch(batch_specs)
            except Exception as exc:
                print(f"[t2m-1a] Batch synthesis error ({exc}); skipping batch.")
                for _, _, _, rw, _ in meta_rows:
                    rw.unlink(missing_ok=True)
                continue

            for brief, psrc, seed_id, raw_wav, _ in meta_rows:
                if len(new_items) >= remaining:
                    raw_wav.unlink(missing_ok=True)
                    continue
                sample_id = f"1a_t2m_{psrc}_{already_t2m + len(new_items):05d}"
                clean_wav = out_dir / f"{sample_id}.wav"
                try:
                    win, metrics = smart_slice_audio_file(
                        raw_wav,
                        clean_wav,
                        slice_cfg=slice_cfg,
                        demucs_filter=demucs,
                    )
                except Exception as exc:
                    print(f"[t2m-1a] Skipped {sample_id}: {exc}")
                    raw_wav.unlink(missing_ok=True)
                    continue
                raw_wav.unlink(missing_ok=True)
                if win is None:
                    continue

                existing_seeds.add(seed_id)
                source_counts[psrc] = source_counts.get(psrc, 0) + 1
                new_items.append(
                    SourceItem(
                        sample_id=sample_id,
                        stage_id="01_text_to_strudel",
                        source=f"open_t2m_{psrc}",
                        seed_id=seed_id,
                        artist_id=f"open_t2m_{seed_id}",
                        license=(
                            "Stable-Audio-Community"
                            if backend.startswith("stable_audio_3")
                            else ("MiniMax-Community" if backend == "minimax_music3" else "MIT")
                        ),
                        modality="text",
                        duration_sec=win.duration_sec,
                        est_bpm=win.est_bpm,
                        genre_hint=str(brief.get("genre") or psrc),
                        mood_tags=[
                            m.strip() for m in str(brief.get("mood") or "").split(",") if m.strip()
                        ][:5],
                        audio_path=str(clean_wav.relative_to(root)),
                        music_brief=brief,
                        prep_metrics={
                            **metrics,
                            "t2m_backend": backend,
                            "t2m_batch_size": batch_size,
                            "prompt_source": psrc,
                        },
                    )
                )
                pbar.update(1)
            if new_items and len(new_items) % 20 == 0:
                write_manifest_parquet(manifest_path, existing + new_items)
                if on_checkpoint is not None:
                    on_checkpoint()
        pbar.close()
    finally:
        synth.close()
        if demucs is not None:
            demucs.close()

    merged = existing + new_items
    write_manifest_parquet(manifest_path, merged)
    return {
        "synthesized": len(new_items),
        "by_prompt_source": source_counts,
        "total_stage_1a_manifest": len(merged),
        "backend": backend,
    }
