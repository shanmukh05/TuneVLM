"""60% Stage 2B Real-World Video Pipeline: Pexels-400k + ITOCJ/pexelvideos -> Scenario Clustering -> Qwen2.5-VL -> Stable Audio 3 Medium."""

from __future__ import annotations

import random
import re
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import requests
from tqdm import tqdm

from tunevlm.data.common.config import data_root_path, load_prompt_template, resolve_tier_value, stage_dir
from tunevlm.data.common.gpu_models import (
    DemucsVocalFilter,
    EmbeddingGemma2Encoder,
    OpenT2MSynthesizer,
    OpenVLMCaptioner,
    cluster_and_select_diverse,
)
from tunevlm.data.common.media_utils import (
    export_clean_audio_slice,
    extract_video_frames_1fps,
    probe_media_duration,
    read_manifest_parquet,
    write_manifest_parquet,
)
from tunevlm.data.common.schemas import SceneCut, SourceItem
from tunevlm.data.text_to_strudel.smart_slice import smart_slice_audio_file
from tunevlm.data.video_to_strudel.smart_clip import detect_video_scene_boundaries

_PEXELS_ID_RE = re.compile(r"(\d{4,12})(?:/?$|\?)")
_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Referer": "https://www.pexels.com/",
}


def _clean_pexels_text(title: str, desc: str = "") -> str:
    t = re.sub(r"\s*[·•|-]\s*Free Stock Video.*$", "", str(title or ""), flags=re.IGNORECASE).strip()
    d = re.sub(
        r"One of many great free stock videos from Pexels\.\s*",
        "",
        str(desc or ""),
        flags=re.IGNORECASE,
    ).strip()
    if d and d.lower() not in t.lower():
        return f"{t}. {d}".strip(" .")
    return t


def _extract_video_id(url_or_loc: str) -> str | None:
    m = _PEXELS_ID_RE.search(str(url_or_loc or "").strip())
    return m.group(1) if m else None


def _load_pexels_metadata_pool(
    px_cfg: dict[str, Any],
    *,
    pool_size: int,
    seed: int = 42,
    exclude_video_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Stream metadata rows from jovianzm/Pexels-400k + ITOCJ/pexelvideos filtered to 20-65s SFW clips."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    min_dur = float(px_cfg.get("min_duration_sec", 20.0))
    max_dur = float(px_cfg.get("source_max_duration_sec", 65.0))
    repos = px_cfg["hf_repos"]
    rng = random.Random(seed)
    excluded = exclude_video_ids or set()

    by_id: dict[str, dict[str, Any]] = {}

    for src_name, rcfg in repos.items():
        share = float(rcfg.get("share", 0.5))
        src_quota = max(50, int(round(pool_size * share * 1.5)))
        local_pq = hf_hub_download(
            repo_id=rcfg["repo_id"],
            filename=rcfg["filename"],
            repo_type="dataset",
        )
        pf = pq.ParquetFile(local_pq)
        avail_cols = set(pf.schema_arrow.names)
        want_cols = [
            c
            for c in (
                "title",
                "description",
                "video",
                "loc",
                "duration",
                "view_count",
                "sfw",
                "family_friendly",
            )
            if c in avail_cols
        ]
        # Reservoir sample across the parquet file so we span all topics/years
        reservoir: list[dict[str, Any]] = []
        seen_valid = 0
        for batch in pf.iter_batches(batch_size=4096, columns=want_cols):
            cols = batch.to_pydict()
            n_rows = len(next(iter(cols.values()))) if cols else 0
            for i in range(n_rows):
                raw_dur = cols.get("duration", [None] * n_rows)[i]
                try:
                    dur = float(raw_dur)
                except (TypeError, ValueError):
                    continue
                if not (min_dur <= dur <= max_dur):
                    continue

                if "sfw" in cols:
                    sfw_val = str(cols["sfw"][i]).strip().lower()
                    if sfw_val not in {"true", "1", "yes"}:
                        continue
                if "family_friendly" in cols:
                    ff_val = str(cols["family_friendly"][i]).strip().lower()
                    if ff_val not in {"yes", "true", "1"}:
                        continue

                url_field = (
                    cols["video"][i]
                    if "video" in cols and cols["video"][i]
                    else (cols["loc"][i] if "loc" in cols else "")
                )
                vid = _extract_video_id(str(url_field or ""))
                if not vid or vid in excluded:
                    continue

                title = str(cols.get("title", [""] * n_rows)[i] or "").strip()
                desc = str(cols.get("description", [""] * n_rows)[i] or "").strip()
                scenario = _clean_pexels_text(title, desc)
                if len(scenario) < 8:
                    continue

                raw_views = cols.get("view_count", [0] * n_rows)[i]
                try:
                    views = float(raw_views or 0.0)
                except (TypeError, ValueError):
                    views = 0.0

                rec = {
                    "video_id": vid,
                    "source": src_name,
                    "title": title,
                    "description": desc,
                    "scenario_text": scenario,
                    "duration": dur,
                    "views": views,
                    "download_url": f"https://pexels.com/download/video/{vid}",
                }
                seen_valid += 1
                if len(reservoir) < src_quota:
                    reservoir.append(rec)
                else:
                    j = rng.randint(0, seen_valid - 1)
                    if j < src_quota:
                        reservoir[j] = rec
            if seen_valid >= src_quota * 8:
                break

        for rec in reservoir:
            vid = rec["video_id"]
            if vid not in by_id or len(rec["scenario_text"]) > len(by_id[vid]["scenario_text"]):
                by_id[vid] = rec

    pool = list(by_id.values())
    rng.shuffle(pool)
    return pool[:pool_size]


def _download_pexels_mp4(rec: dict[str, Any], out_mp4: Path) -> Path | None:
    if out_mp4.exists() and out_mp4.stat().st_size > 100_000:
        return out_mp4
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    try:
        with requests.get(
            rec["download_url"],
            headers=_HEADERS,
            stream=True,
            timeout=30,
            allow_redirects=True,
        ) as resp:
            if resp.status_code != 200:
                return None
            ctype = (resp.headers.get("content-type") or "").lower()
            if "html" in ctype:
                return None
            with out_mp4.open("wb") as fh:
                total = 0
                for chunk in resp.iter_content(chunk_size=131072):
                    if not chunk:
                        continue
                    fh.write(chunk)
                    total += len(chunk)
                    # Cap individual file download at 120 MB to avoid massive 4K raw files
                    if total > 120_000_000:
                        break
        if out_mp4.stat().st_size < 100_000:
            out_mp4.unlink(missing_ok=True)
            return None
        return out_mp4
    except Exception:
        out_mp4.unlink(missing_ok=True)
        return None


def prepare_pexels_real_videos(
    cfg: dict[str, Any],
    *,
    target_n: int,
    t2m_backend_override: str | None = None,
    on_checkpoint: Callable[[], None] | None = None,
) -> tuple[list[SourceItem], dict[str, Any]]:
    """End-to-end 60% real-world Pexels video pipeline:
    1) Metadata pool from Pexels-400k + ITOCJ/pexelvideos (20-65s SFW)
    2) EmbeddingGemma 2 text clustering over title+description for scenario diversity
    3) Download only selected diverse MP4s -> PySceneDetect cuts + 1 FPS 512px frames
    4) Qwen2.5-VL-7B multi-frame video -> structured instrumental brief (checkpointed every 25)
    5) Batched Stable Audio 3 Medium synthesis + Demucs vocal gate (checkpointed every 40)
    6) EmbeddingGemma 2 Video(frames)-Audio alignment filter (drop bottom 15%)
    """
    if target_n <= 0:
        return [], {"selected_pexels": 0}

    root = data_root_path(cfg)
    sdir = stage_dir(cfg)
    tier = cfg["tier"]
    prep = cfg["sample_prep"]
    px_cfg = prep["pexels_real"]
    clip_cfg = prep["smart_clip"]
    sc_cfg = px_cfg["scenario_clustering"]

    raw_dir = sdir / "_tmp_raw" / "pexels_mp4"
    frames_root = sdir / "media" / "frames"
    audio_dir = sdir / "media" / "clean_audio"
    raw_dir.mkdir(parents=True, exist_ok=True)
    frames_root.mkdir(parents=True, exist_ok=True)
    audio_dir.mkdir(parents=True, exist_ok=True)

    min_dur = float(px_cfg.get("min_duration_sec", 20.0))
    max_dur = float(px_cfg.get("max_duration_sec", 40.0))

    ckpt_path = sdir / "_pexels_checkpoint.parquet"

    def _save_ckpt(items_list: list[SourceItem]) -> None:
        write_manifest_parquet(ckpt_path, items_list)
        if on_checkpoint is not None:
            on_checkpoint()

    meta_pool_len = 0
    downloaded_len = 0
    staged_items: list[SourceItem] = []

    if ckpt_path.is_file():
        staged_items = read_manifest_parquet(ckpt_path, SourceItem)
        print(
            f"[2b-pexels] Resumed {len(staged_items)} staged Pexels clips from checkpoint "
            f"({sum(1 for x in staged_items if x.music_brief)} captioned, "
            f"{sum(1 for x in staged_items if x.audio_path and (root / x.audio_path).is_file())} synthesized)."
        )

    if not staged_items:
        pool_size = resolve_tier_value(px_cfg["metadata_pool_size"], tier)
        oversample = float(px_cfg.get("download_oversample_factor", 1.45))
        select_n = max(target_n + 3, int(round(target_n * oversample)))

        # 1. Load metadata pool
        meta_pool = _load_pexels_metadata_pool(px_cfg, pool_size=pool_size)
        if not meta_pool:
            raise RuntimeError("No valid 20-65s Pexels video metadata found from HF repos.")
        meta_pool_len = len(meta_pool)

        # 2. Cluster by title + description using EmbeddingGemma 2 text tower
        txt_enc = EmbeddingGemma2Encoder(
            sc_cfg.get("embedding_model", "google/embeddinggemma-2"),
            mode="text",
            truncate_dim=int(sc_cfg.get("truncate_dim", 256)),
        )
        try:
            convs = [
                [
                    {"role": "system", "content": "task: clustering | query: "},
                    {"role": "user", "content": [{"type": "text", "text": r["scenario_text"]}]},
                ]
                for r in meta_pool
            ]
            txt_embs = txt_enc.encode_conversations(
                convs,
                batch_size=int(sc_cfg.get("batch_size", 64)),
            )
        finally:
            txt_enc.close()

        # Mild quality score favoring higher view counts & richer descriptions
        views_arr = np.array([np.log1p(max(0.0, r["views"])) for r in meta_pool], dtype=np.float32)
        if views_arr.max() > 0:
            views_arr = views_arr / float(views_arr.max())
        desc_arr = np.array(
            [min(1.0, len(r["scenario_text"]) / 120.0) for r in meta_pool], dtype=np.float32
        )
        scores = 0.5 * views_arr + 0.5 * desc_arr

        group_labels = [r["source"] for r in meta_pool]
        group_quotas = {
            src: max(1, int(round(select_n * float(rcfg.get("share", 0.5)) * 1.1)))
            for src, rcfg in px_cfg["hf_repos"].items()
        }
        chosen_idxs, cluster_ids = cluster_and_select_diverse(
            txt_embs,
            scores,
            target_n=min(select_n, len(meta_pool)),
            num_clusters=int(sc_cfg.get("num_clusters", 120)),
            min_dedup_dist=float(sc_cfg.get("min_dedup_dist", 0.10)),
            group_labels=group_labels,
            group_quotas=group_quotas,
        )
        selected_meta = [
            {**meta_pool[idx], "scenario_cluster_id": int(cluster_ids[idx])} for idx in chosen_idxs
        ]

        # 3. Parallel download + 1 FPS frame extraction (6x faster; reuses any existing frames on disk)
        prune_mp4 = bool(px_cfg.get("prune_raw_mp4_after_extract", True))
        extract_fps = float(clip_cfg.get("extract_fps", 1.0))
        frame_max_side = int(clip_cfg.get("frame_max_side_px", 512))
        frame_jpeg_q = int(clip_cfg.get("frame_jpeg_quality", 85))
        scene_thresh = float(clip_cfg.get("scenedetect_threshold", 27.0))

        def _prepare_one_pexels(rec: dict[str, Any]) -> SourceItem | None:
            vid = str(rec["video_id"])
            sample_id = f"2b_px_{vid}"
            f_dir = frames_root / sample_id
            existing_frames = sorted(f_dir.glob("frame_*.jpg")) if f_dir.is_dir() else []
            if len(existing_frames) >= int(min_dur) - 1:
                est_dur = round(min(max_dur, float(len(existing_frames)) / max(0.1, extract_fps)), 2)
                return SourceItem(
                    sample_id=sample_id,
                    stage_id="04_video_to_strudel",
                    source=f"pexels_{rec['source']}",
                    seed_id=f"pexels_{vid}",
                    artist_id=f"pexels_{vid}",
                    license="Pexels-Free",
                    modality="video",
                    duration_sec=est_dur,
                    cluster_id=int(rec["scenario_cluster_id"]),
                    frames_dir=str(f_dir.relative_to(root)),
                    frame_paths=[str(p.relative_to(root)) for p in existing_frames],
                    scene_cuts=[],
                    prep_metrics={
                        "scenario_text": rec["scenario_text"],
                        "scenario_cluster_id": int(rec["scenario_cluster_id"]),
                        "num_cuts": 0,
                        "clip_start_sec": 0.0,
                        "reused_frames": True,
                    },
                )

            mp4_path = _download_pexels_mp4(rec, raw_dir / f"{vid}.mp4")
            if mp4_path is None:
                return None
            try:
                actual_dur = probe_media_duration(mp4_path)
                if actual_dur < min_dur:
                    return None
                local_rng = random.Random(int(vid) if vid.isdigit() else 101)
                target_dur = round(min(actual_dur, local_rng.uniform(min_dur + 2.0, max_dur)), 2)
                start_sec = 0.0
                if actual_dur > target_dur + 4.0:
                    start_sec = round(local_rng.uniform(0.0, min(6.0, actual_dur - target_dur)), 2)

                try:
                    boundaries, _ = detect_video_scene_boundaries(mp4_path, threshold=scene_thresh)
                    rel_cuts = [
                        SceneCut(cut_sec=round(t - start_sec, 3), cut_type="hard_cut")
                        for t in boundaries
                        if (start_sec + 1.0) < t < (start_sec + target_dur - 1.0)
                    ][:10]
                except Exception:
                    rel_cuts = []

                frame_files = extract_video_frames_1fps(
                    mp4_path,
                    f_dir,
                    start_sec=start_sec,
                    duration_sec=target_dur,
                    fps=extract_fps,
                    max_side_px=frame_max_side,
                    jpeg_quality=frame_jpeg_q,
                )
                if len(frame_files) < int(min_dur) - 1:
                    return None

                return SourceItem(
                    sample_id=sample_id,
                    stage_id="04_video_to_strudel",
                    source=f"pexels_{rec['source']}",
                    seed_id=f"pexels_{vid}",
                    artist_id=f"pexels_{vid}",
                    license="Pexels-Free",
                    modality="video",
                    duration_sec=target_dur,
                    cluster_id=int(rec["scenario_cluster_id"]),
                    frames_dir=str(f_dir.relative_to(root)),
                    frame_paths=[str(p.relative_to(root)) for p in frame_files],
                    scene_cuts=rel_cuts,
                    prep_metrics={
                        "scenario_text": rec["scenario_text"],
                        "scenario_cluster_id": int(rec["scenario_cluster_id"]),
                        "num_cuts": len(rel_cuts),
                        "clip_start_sec": start_sec,
                    },
                )
            except Exception as exc:
                print(f"[2b-pexels] Skipped {vid}: {exc}")
                return None
            finally:
                if prune_mp4:
                    mp4_path.unlink(missing_ok=True)

        workers = max(2, min(6, int(px_cfg.get("download_workers", 6))))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_prepare_one_pexels, rec) for rec in selected_meta]
            for fut in tqdm(
                as_completed(futs),
                total=len(futs),
                desc=f"Download + 1 FPS Frames (Pexels, {workers} workers)",
            ):
                item = fut.result()
                if item is not None:
                    staged_items.append(item)
                    if on_checkpoint is not None and len(staged_items) % 100 == 0:
                        on_checkpoint()
        downloaded_len = len(staged_items)

        if not staged_items:
            raise RuntimeError("No Pexels videos survived download + 1 FPS frame extraction.")
        staged_items.sort(key=lambda x: x.sample_id)
        _save_ckpt(staged_items)

    # 4. Qwen2.5-VL-7B batched multi-frame Video -> Music Brief (checkpointed every ~24 clips)
    pending_vlm = [it for it in staged_items if not it.music_brief]
    if pending_vlm:
        vcfg = px_cfg["vlm_captioner"]
        tmpl = load_prompt_template(cfg, vcfg.get("prompt_file", "vlm_video_to_music_brief.md"))
        vlm_bs = max(1, int(vcfg.get("batch_size", 4)))
        max_kf = int(vcfg.get("max_keyframes", 6))
        max_tok = int(vcfg.get("max_new_tokens", 384))
        captioner = OpenVLMCaptioner(vcfg.get("model_id", "Qwen/Qwen2.5-VL-7B-Instruct"))
        captioned_now = 0
        since_ckpt = 0
        try:
            pbar = tqdm(total=len(pending_vlm), desc=f"VLM Video->Music Brief (bs={vlm_bs})")
            for start in range(0, len(pending_vlm), vlm_bs):
                chunk = pending_vlm[start : start + vlm_bs]
                batch_inputs: list[tuple[list[Path], str]] = []
                for item in chunk:
                    cuts_str = (
                        ", ".join(f"{c.cut_sec:.1f}s" for c in item.scene_cuts)
                        if item.scene_cuts
                        else "continuous shot / smooth camera motion"
                    )
                    prompt = (
                        tmpl.replace("{duration_sec:.0f}", f"{item.duration_sec:.0f}")
                        .replace("{video_hint}", str(item.prep_metrics.get("scenario_text", "")))
                        .replace("{cuts_str}", cuts_str)
                    )
                    batch_inputs.append(([root / p for p in item.frame_paths], prompt))

                briefs = captioner.caption_video_frames_batch(
                    batch_inputs,
                    max_frames=max_kf,
                    max_new_tokens=max_tok,
                )
                for item, brief in zip(chunk, briefs, strict=True):
                    brief["target_duration_sec"] = item.duration_sec
                    item.music_brief = brief
                    item.genre_hint = str(brief.get("genre", "instrumental"))
                    item.est_bpm = None
                captioned_now += len(chunk)
                since_ckpt += len(chunk)
                pbar.update(len(chunk))
                if since_ckpt >= 24:
                    _save_ckpt(staged_items)
                    since_ckpt = 0
            pbar.close()
        finally:
            captioner.close()
            if captioned_now > 0:
                _save_ckpt(staged_items)

    # 5. Batched Stable Audio 3 Medium synthesis + Demucs vocal check (checkpointed every 40 tracks)
    t2m_cfg = px_cfg["t2m_synthesis"]
    backend = str(t2m_backend_override or t2m_cfg.get("backend", "stable_audio_3_medium"))
    batch_size = max(1, min(8, int(t2m_cfg.get("batch_size", 4))))

    scored_items: list[SourceItem] = []
    pending_t2m: list[SourceItem] = []
    for item in staged_items:
        if item.audio_path and (root / item.audio_path).is_file():
            scored_items.append(item)
        else:
            pending_t2m.append(item)

    if pending_t2m:
        synth = OpenT2MSynthesizer(
            backend=backend,
            sa3_steps=int(t2m_cfg.get("sa3_steps", 8)),
            sa3_cfg_scale=float(t2m_cfg.get("sa3_cfg_scale", 1.0)),
        )
        demucs = (
            DemucsVocalFilter(cfg["audio"].get("demucs_model", "htdemucs"))
            if bool(t2m_cfg.get("run_demucs_vocal_check", True))
            else None
        )
        raw_aud_dir = sdir / "_tmp_raw" / "pexels_t2m"
        raw_aud_dir.mkdir(parents=True, exist_ok=True)

        slice_cfg = {
            "min_duration_sec": min_dur,
            "max_duration_sec": max_dur,
            "snap_bar_counts": [8, 12, 16, 20],
            "min_active_rms_dbfs": float(t2m_cfg.get("min_rms_dbfs", -34.0)),
            "skip_intro_max_sec": 4.0,
            "run_demucs_vocal_check": bool(t2m_cfg.get("run_demucs_vocal_check", True)),
            "min_music_to_vocal_ratio": float(t2m_cfg.get("min_music_to_vocal_ratio", 2.2)),
        }

        synthesized_now = 0
        try:
            pbar = tqdm(total=len(pending_t2m), desc=f"2B Pexels T2M ({backend}, bs={batch_size})")
            for start in range(0, len(pending_t2m), batch_size):
                chunk = pending_t2m[start : start + batch_size]
                specs: list[dict[str, Any]] = []
                meta_rows: list[tuple[SourceItem, Path, Path]] = []
                for offset, item in enumerate(chunk):
                    brief = item.music_brief or {}
                    raw_wav = raw_aud_dir / f"{item.sample_id}_raw.wav"
                    clean_wav = audio_dir / f"{item.sample_id}.wav"
                    specs.append(
                        {
                            "music_prompt": str(
                                brief.get("music_prompt")
                                or f"Pure instrumental {item.genre_hint} soundtrack."
                            ),
                            "duration_sec": float(item.duration_sec),
                            "out_wav": raw_wav,
                            "bpm": None,
                            "key": None,
                            "seed": 4000 + start + offset,
                        }
                    )
                    meta_rows.append((item, raw_wav, clean_wav))

                try:
                    synth.synthesize_batch(specs)
                except Exception as exc:
                    print(f"[2b-pexels-t2m] Batch error ({exc}); skipping batch.")
                    for _, rw, _ in meta_rows:
                        rw.unlink(missing_ok=True)
                    pbar.update(len(chunk))
                    continue

                for item, raw_wav, clean_wav in meta_rows:
                    try:
                        win, metrics = smart_slice_audio_file(
                            raw_wav,
                            clean_wav,
                            slice_cfg=slice_cfg,
                            demucs_filter=demucs,
                        )
                    except Exception as exc:
                        print(f"[2b-pexels-t2m] Skipped {item.sample_id}: {exc}")
                        raw_wav.unlink(missing_ok=True)
                        pbar.update(1)
                        continue
                    raw_wav.unlink(missing_ok=True)
                    if win is None:
                        pbar.update(1)
                        continue

                    # Sync final clip duration between audio and 1 FPS frames
                    final_dur = round(min(float(item.duration_sec), float(win.duration_sec)), 3)
                    if final_dur < win.duration_sec - 0.5:
                        tmp_trim = raw_aud_dir / f"{item.sample_id}_trim.wav"
                        export_clean_audio_slice(
                            clean_wav, tmp_trim, start_sec=0.0, duration_sec=final_dur
                        )
                        tmp_trim.replace(clean_wav)

                    keep_n_frames = max(
                        int(min_dur), min(len(item.frame_paths), int(round(final_dur)))
                    )
                    for extra_fp in item.frame_paths[keep_n_frames:]:
                        (root / extra_fp).unlink(missing_ok=True)
                    item.frame_paths = item.frame_paths[:keep_n_frames]
                    item.scene_cuts = [c for c in item.scene_cuts if c.cut_sec < final_dur - 0.5]
                    item.duration_sec = final_dur
                    item.est_bpm = win.est_bpm
                    item.audio_path = str(clean_wav.relative_to(root))
                    item.prep_metrics.update(
                        {
                            **metrics,
                            "t2m_backend": backend,
                            "t2m_batch_size": batch_size,
                            "num_cuts": len(item.scene_cuts),
                        }
                    )
                    scored_items.append(item)
                    synthesized_now += 1
                    pbar.update(1)
                if synthesized_now > 0 and synthesized_now % 40 < batch_size:
                    _save_ckpt(staged_items)
            pbar.close()
        finally:
            synth.close()
            if demucs is not None:
                demucs.close()
            if synthesized_now > 0:
                _save_ckpt(staged_items)

    # 6. Cross-modal EmbeddingGemma 2 Video(frames) <-> Audio alignment filter
    drop_q = float(t2m_cfg.get("drop_bottom_alignment_quantile", 0.15))
    if scored_items and drop_q > 0 and len(scored_items) > 4:
        try:
            emb_model = sc_cfg.get("embedding_model", "google/embeddinggemma-2")
            dim = int(sc_cfg.get("truncate_dim", 256))
            vis_enc = EmbeddingGemma2Encoder(emb_model, mode="image", truncate_dim=dim)
            try:
                vis_convs = []
                for it in scored_items:
                    fps_p = it.frame_paths
                    idxs = np.linspace(0, len(fps_p) - 1, min(6, len(fps_p)), dtype=int)
                    vis_convs.append(
                        [
                            {"role": "system", "content": "task: retrieval | query: "},
                            {
                                "role": "user",
                                "content": [
                                    {"type": "image", "url": str(root / fps_p[int(k)])}
                                    for k in idxs
                                ],
                            },
                        ]
                    )
                vis_vecs = vis_enc.encode_conversations(vis_convs, batch_size=4, max_soft_tokens=70)
            finally:
                vis_enc.close()

            aud_enc = EmbeddingGemma2Encoder(emb_model, mode="audio", truncate_dim=dim)
            try:
                aud_vecs = aud_enc.encode_conversations(
                    [
                        [
                            {"role": "system", "content": "task: retrieval | document: "},
                            {
                                "role": "user",
                                "content": [{"type": "audio", "url": str(root / it.audio_path)}],
                            },
                        ]
                        for it in scored_items
                    ],
                    batch_size=8,
                )
            finally:
                aud_enc.close()

            sims = np.sum(vis_vecs * aud_vecs, axis=1)
            cutoff = float(np.quantile(sims, drop_q))
            kept: list[SourceItem] = []
            for it, sim in zip(scored_items, sims, strict=True):
                it.prep_metrics["video_audio_sim"] = round(float(sim), 4)
                if float(sim) >= cutoff:
                    kept.append(it)
                else:
                    if it.audio_path:
                        (root / it.audio_path).unlink(missing_ok=True)
                    if it.frames_dir:
                        for p in (root / it.frames_dir).glob("*"):
                            p.unlink(missing_ok=True)
            kept.sort(key=lambda x: -float(x.prep_metrics.get("video_audio_sim", 0.0)))
            # Clean up excess beyond target_n
            for dropped in kept[target_n:]:
                if dropped.audio_path:
                    (root / dropped.audio_path).unlink(missing_ok=True)
                if dropped.frames_dir:
                    for p in (root / dropped.frames_dir).glob("*"):
                        p.unlink(missing_ok=True)
            scored_items = kept[:target_n]
        except Exception as exc:
            print(f"[2b-pexels-align] Warning: alignment skipped ({exc}); keeping top clips.")
            scored_items = scored_items[:target_n]
    else:
        scored_items = scored_items[:target_n]

    return scored_items, {
        "pexels_metadata_pool": meta_pool_len,
        "pexels_downloaded": downloaded_len,
        "pexels_selected": len(scored_items),
        "pexels_unique_scenario_clusters": len({x.cluster_id for x in scored_items}),
        "pexels_t2m_backend": backend,
    }
