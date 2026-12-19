"""Phase A acquisition for Stage 3A: strictly disjoint unlabeled multimodal GRPO prompt pool.

Composition (configurable via configs/data/06_rl_pool.yaml):
  - 50% text_only      : Song Describer human captions
  - 30% image_and_text : Held-out realistic photography/scenes (disjoint from Stage 2A)
  - 20% video_and_text : Held-out silent 1 FPS Pexels clips + PySceneDetect cuts (disjoint from Stage 2B)

Runs 100% on CPU (zero GPU / zero Gemini API spend).
"""

from __future__ import annotations

import io
import random
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from tqdm import tqdm

from tunevlm.data.common.config import (
    data_root_path,
    load_stage_config,
    resolve_tier_value,
    stage_dir,
)
from tunevlm.data.common.media_utils import (
    check_image_quality,
    export_cropped_silent_video,
    extract_video_frames_1fps,
    probe_media_duration,
    read_manifest_parquet,
    write_manifest_parquet,
)
from tunevlm.data.common.schemas import SceneCut, SourceItem
from tunevlm.data.image_to_strudel.acquire_images import (
    _extract_pil_image,
    _extract_raw_id,
    _resize_and_save,
)
from tunevlm.data.video_to_strudel.acquire_pexels import (
    _download_pexels_mp4,
    _load_pexels_metadata_pool,
)
from tunevlm.data.video_to_strudel.smart_clip import detect_video_scene_boundaries

_IMAGE_RL_PROMPTS = (
    "<image>\nScore this scene as an original {dur:.0f}-second instrumental Strudel JS track.",
    "<image>\nCompose a {dur:.0f}s Strudel JS piece matching the atmosphere, texture, and lighting of this image.",
    "<image>\nCreate a {dur:.0f}s evocative instrumental Strudel pattern inspired by this image, with clear harmonic movement and dynamics.",
    "<image>\nWrite a {dur:.0f}-second Strudel JS soundtrack for this scene with a cohesive rhythmic groove and expressive instrumentation.",
    "<image>\nTurn the mood of this photograph into a {dur:.0f}s multi-layered instrumental Strudel JS arrangement.",
)

_VIDEO_RL_PROMPTS_WITH_CUTS = (
    "<video>\nScore this {dur:.1f}s silent video in Strudel JS, hitting visual transitions around [{cuts}].",
    "<video>\nCompose a {dur:.1f}s cut-aligned Strudel JS soundtrack matching the pacing and scene changes at [{cuts}].",
    "<video>\nCreate an evolving {dur:.1f}s instrumental Strudel arrangement synced to this clip's cuts ([{cuts}]).",
)

_VIDEO_RL_PROMPTS_NO_CUTS = (
    "<video>\nScore this {dur:.1f}s continuous silent video clip in Strudel JS, evolving naturally with the visual motion.",
    "<video>\nCompose a {dur:.1f}s instrumental Strudel JS soundtrack matching the flow and atmosphere of this video.",
)


def _collect_used_keys(
    cfg: dict[str, Any], stage_ids: list[str]
) -> tuple[set[str], set[str], set[str]]:
    """Collect every seed_id, artist_id, and Pexels video_id used across SFT stages."""
    seeds: set[str] = set()
    artists: set[str] = set()
    pexels_ids: set[str] = set()

    for sid in stage_ids:
        mpath = stage_dir(cfg, sid) / "manifest.parquet"
        for item in read_manifest_parquet(mpath, SourceItem):
            if item.seed_id:
                seeds.add(item.seed_id)
                if item.seed_id.startswith("pexels_"):
                    pexels_ids.add(item.seed_id[len("pexels_") :])
            if item.artist_id:
                artists.add(item.artist_id)
                if item.artist_id.startswith("pexels_"):
                    pexels_ids.add(item.artist_id[len("pexels_") :])
            px_id = str((item.extra or {}).get("pexels_video_id") or "").strip()
            if px_id:
                pexels_ids.add(px_id)

    return seeds, artists, pexels_ids


def _load_song_describer_df(prep: dict[str, Any]) -> pd.DataFrame:
    """Load Song Describer captions from fast HF parquet mirror with Zenodo CSV fallback."""
    hf_repo = prep.get("song_describer_hf_repo", "UGLabs/song_describer")
    hf_file = prep.get("song_describer_hf_file", "data/train-00000-of-00001.parquet")
    if hf_repo and hf_file:
        try:
            from huggingface_hub import hf_hub_download

            local_pq = hf_hub_download(repo_id=hf_repo, filename=hf_file, repo_type="dataset")
            return pd.read_parquet(local_pq)
        except Exception as exc:
            print(f"[3a-text] HF mirror {hf_repo} failed ({exc}); falling back to URL...")

    resp = requests.get(prep["song_describer_url"], timeout=60)
    resp.raise_for_status()
    return pd.read_csv(io.StringIO(resp.text))


def _acquire_rl_text_items(
    prep: dict[str, Any],
    *,
    target_n: int,
    used_seeds: set[str],
    used_artists: set[str],
    rng: random.Random,
) -> list[SourceItem]:
    if target_n <= 0:
        return []

    df = _load_song_describer_df(prep)
    caption_col = next(
        (c for c in ("caption", "text", "description") if c in df.columns), df.columns[0]
    )
    track_col = next((c for c in ("track_id", "id", "path") if c in df.columns), None)
    cap_id_col = "caption_id" if "caption_id" in df.columns else None
    artist_col = "artist_id" if "artist_id" in df.columns else None

    rows = df.dropna(subset=[caption_col]).to_dict(orient="records")
    rng.shuffle(rows)

    # Prioritize instrumental / non-vocal captions first, then top up if needed
    vocal_terms = ("vocal", "singing", "singer", "lyrics", "rap", "rapping", "choir", "voice")
    instr_rows = [
        r for r in rows if not any(vt in str(r[caption_col]).lower() for vt in vocal_terms)
    ]
    other_rows = [r for r in rows if any(vt in str(r[caption_col]).lower() for vt in vocal_terms)]
    ordered_rows = instr_rows + other_rows

    items: list[SourceItem] = []
    seen_tracks: set[str] = set()
    seen_sd_artists: set[str] = set()
    for pass_idx in (0, 1):
        for idx, row in enumerate(ordered_rows):
            if len(items) >= target_n:
                break
            tid = str(row.get(track_col) if track_col else f"sd_{idx:05d}")
            cid = str(row.get(cap_id_col) if cap_id_col else idx)
            # First pass prefers unique tracks & artists; second pass tops up if unique tracks < target_n
            if pass_idx == 0 and tid in seen_tracks:
                continue
            seed = f"song_describer_{tid}_{cid}" if pass_idx == 1 else f"song_describer_{tid}"
            raw_artist = str(row.get(artist_col)) if artist_col and pd.notna(row.get(artist_col)) else tid
            artist_key = f"song_describer_artist_{raw_artist}"
            if pass_idx == 0 and artist_key in seen_sd_artists:
                continue
            if (
                seed in used_seeds
                or f"jamendo_{tid}" in used_seeds
                or f"jamendo_artist_{raw_artist}" in used_artists
                or artist_key in used_artists
            ):
                continue
            caption = str(row[caption_col]).strip()
            if len(caption) < 10:
                continue
            used_seeds.add(seed)
            seen_tracks.add(tid)
            seen_sd_artists.add(artist_key)
            dur = round(rng.uniform(20.0, 40.0), 1)
            items.append(
                SourceItem(
                    sample_id=f"3a_sd_{len(items):05d}",
                    stage_id="06_rl_pool",
                    source="song_describer",
                    seed_id=seed,
                    artist_id=artist_key,
                    license="CC-BY-SA-4.0",
                    modality="rl",
                    duration_sec=dur,
                    extra={"prompt_text": caption, "rl_modality": "text"},
                )
            )
    used_artists.update(seen_sd_artists)
    return items


def _acquire_rl_image_items(
    cfg: dict[str, Any],
    *,
    target_n: int,
    used_seeds: set[str],
    used_artists: set[str],
    rng: random.Random,
    seed: int,
) -> list[SourceItem]:
    """Acquire strictly disjoint held-out realistic images (same 6 HF repos as Stage 2A, different seed)."""
    if target_n <= 0:
        return []

    from datasets import load_dataset

    root = data_root_path(cfg)
    sdir = stage_dir(cfg)
    prep = cfg["sample_prep"]
    img_stage_id = prep.get("image_source_stage", "03_image_to_strudel")
    img_cfg = load_stage_config(img_stage_id, tier=cfg["tier"], data_root=root)["sample_prep"]
    qcfg = img_cfg["image_quality"]
    sources = img_cfg["image_sources"]

    out_dir = sdir / "media" / "images"
    out_dir.mkdir(parents=True, exist_ok=True)

    session = requests.Session()
    session.headers.update({"User-Agent": "TuneVLM-RLPool/2.0"})

    # Allocate proportional quotas across sources, ensuring total >= target_n
    active_sources = [(k, v) for k, v in sources.items() if float(v.get("share", 0.0)) > 0]
    quotas: dict[str, int] = {}
    assigned = 0
    for src_name, scfg in active_sources:
        q = max(1, int(round(target_n * float(scfg["share"]))))
        quotas[src_name] = q
        assigned += q
    # Trim or pad quotas to match target_n exactly
    src_names = [k for k, _ in active_sources]
    idx_q = 0
    while assigned > target_n and src_names:
        cand = src_names[idx_q % len(src_names)]
        if quotas[cand] > 0:
            quotas[cand] -= 1
            assigned -= 1
        idx_q += 1
    while assigned < target_n and src_names:
        cand = src_names[idx_q % len(src_names)]
        quotas[cand] += 1
        assigned += 1
        idx_q += 1

    items: list[SourceItem] = []

    def _pull_from_source(src_name: str, src_cfg: dict[str, Any], quota: int, buf_seed: int) -> int:
        if quota <= 0:
            return 0
        try:
            ds = load_dataset(
                src_cfg["hf_repo_id"],
                split=src_cfg.get("split", "train"),
                streaming=bool(src_cfg.get("streaming", True)),
            )
            # Small shuffle buffer shuffles HF parquet shard order immediately (jumping to disjoint shards
            # vs. Stage 2A) without pre-fetching hundreds of large embedded images.
            buf_sz = min(32, max(4, quota * 2)) if src_name in {"sun397", "emoset_118k", "wikiart"} else min(8, max(2, quota))
            ds = ds.shuffle(seed=buf_seed, buffer_size=buf_sz)
        except Exception as exc:
            print(f"[3a-images] Warning: failed to open {src_name}: {exc}")
            return 0

        emotions = src_cfg.get("emotions")
        per_bucket_cap = (
            max(2, int((quota / len(emotions)) * 1.4))
            if emotions
            else (max(2, int((quota / 397.0) * 2.0)) if src_name == "sun397" else quota)
        )
        bucket_counts: dict[str, int] = defaultdict(int)
        kept = 0
        max_scan = max(quota * 20, 200)
        pbar = tqdm(total=quota, desc=f"RL Images ({src_name})")

        try:
            for idx, row in enumerate(ds):
                if kept >= quota or idx >= max_scan:
                    break
                raw_id = _extract_raw_id(row, idx)
                seed_id = f"{src_name}_{raw_id}"
                if seed_id in used_seeds or seed_id in used_artists:
                    continue

                emotion = str(row.get("emotion") or "")
                scene = str(row.get("scene") or row.get("label") or row.get("category") or "")
                bucket_key = emotion if emotions else (scene if src_name == "sun397" else "all")
                if bucket_key != "all" and bucket_counts[bucket_key] >= per_bucket_cap:
                    continue

                img = _extract_pil_image(row, session, src_name)
                if img is None:
                    continue

                ok, qmetrics = check_image_quality(
                    img,
                    min_side_px=int(qcfg.get("min_side_px", 300)),
                    min_aspect=float(qcfg.get("min_aspect_ratio", 0.4)),
                    max_aspect=float(qcfg.get("max_aspect_ratio", 2.5)),
                    min_laplacian_var=float(qcfg.get("min_laplacian_var", 35.0)),
                )
                if not ok:
                    continue

                sample_id = f"3a_img_{src_name}_{raw_id}"
                out_jpg = out_dir / f"{sample_id}.jpg"
                _resize_and_save(
                    img,
                    out_jpg,
                    max_side=int(qcfg.get("save_max_side_px", 512)),
                    quality=int(qcfg.get("jpeg_quality", 88)),
                )

                used_seeds.add(seed_id)
                used_artists.add(seed_id)
                bucket_counts[bucket_key] += 1
                kept += 1
                pbar.update(1)

                dur = round(rng.uniform(20.0, 40.0), 1)
                prompt_tmpl = rng.choice(_IMAGE_RL_PROMPTS)
                prompt_text = prompt_tmpl.format(dur=dur)
                items.append(
                    SourceItem(
                        sample_id=sample_id,
                        stage_id="06_rl_pool",
                        source=f"rl_{src_name}",
                        seed_id=seed_id,
                        artist_id=seed_id,
                        license="CC-BY-4.0" if src_name == "coco_candid" else src_name,
                        modality="rl",
                        duration_sec=dur,
                        image_path=str(out_jpg.relative_to(root)),
                        emotion_label=emotion,
                        scene_category=scene,
                        prep_metrics=qmetrics,
                        extra={"prompt_text": prompt_text, "rl_modality": "image"},
                    )
                )
        except Exception as exc:
            print(f"[3a-images] Stream interrupted for {src_name} after {kept}/{quota}: {exc}")
        pbar.close()
        return kept

    for i, (src_name, scfg) in enumerate(active_sources):
        q = quotas.get(src_name, 0)
        if q > 0:
            _pull_from_source(src_name, scfg, q, seed + i * 37)

    # Top up from reliable HF-hosted sources if any URL source fell short
    shortfall = target_n - len(items)
    if shortfall > 0:
        for src_name in ("sun397", "emoset_118k", "coco_candid"):
            if shortfall <= 0:
                break
            if src_name in sources:
                got = _pull_from_source(src_name, sources[src_name], shortfall, seed + 777)
                shortfall -= got

    return items[:target_n]


def _acquire_rl_video_items(
    cfg: dict[str, Any],
    *,
    target_n: int,
    used_seeds: set[str],
    used_artists: set[str],
    used_pexels_ids: set[str],
    rng: random.Random,
    seed: int,
    on_checkpoint: Callable[[], None] | None = None,
) -> list[SourceItem]:
    """Acquire strictly disjoint held-out silent Pexels 1 FPS videos + PySceneDetect cuts."""
    if target_n <= 0:
        return []

    root = data_root_path(cfg)
    sdir = stage_dir(cfg)
    prep = cfg["sample_prep"]
    vid_stage_id = prep.get("video_source_stage", "04_video_to_strudel")
    vid_prep = load_stage_config(vid_stage_id, tier=cfg["tier"], data_root=root)["sample_prep"]
    px_cfg = vid_prep["pexels_real"]
    clip_cfg = vid_prep["smart_clip"]

    min_dur = float(px_cfg.get("min_duration_sec", 20.0))
    max_dur = float(px_cfg.get("max_duration_sec", 40.0))
    workers = int(prep.get("video_download_workers", px_cfg.get("download_workers", 6)))

    # Request 2.2x metadata candidates so failed downloads or short files still hit target_n
    pool_size = max(target_n * 4, 60)
    meta_pool = _load_pexels_metadata_pool(
        px_cfg,
        pool_size=pool_size,
        seed=seed,
        exclude_video_ids=used_pexels_ids,
    )
    if not meta_pool:
        print("[3a-videos] Warning: empty Pexels metadata pool.")
        return []

    raw_dir = sdir / "_raw_rl_pexels"
    frames_root = sdir / "media" / "frames"
    videos_root = sdir / "media" / "videos"
    raw_dir.mkdir(parents=True, exist_ok=True)
    frames_root.mkdir(parents=True, exist_ok=True)
    videos_root.mkdir(parents=True, exist_ok=True)

    cand_limit = min(len(meta_pool), max(target_n * 2 + 4, target_n + 6))
    selected_meta = meta_pool[:cand_limit]

    # Concurrent MP4 downloads
    downloaded: list[tuple[dict[str, Any], Path]] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {
            pool.submit(_download_pexels_mp4, rec, raw_dir / f"rl_px_{rec['video_id']}.mp4"): rec
            for rec in selected_meta
        }
        pbar = tqdm(total=len(futs), desc="RL Pexels MP4 Download")
        for fut in as_completed(futs):
            rec = futs[fut]
            pbar.update(1)
            mp4 = fut.result()
            if mp4 is not None:
                downloaded.append((rec, mp4))
        pbar.close()

    items: list[SourceItem] = []
    pbar = tqdm(total=target_n, desc="RL Video 1 FPS Frames")
    for rec, mp4_path in downloaded:
        if len(items) >= target_n:
            mp4_path.unlink(missing_ok=True)
            continue

        vid = rec["video_id"]
        seed_id = f"pexels_{vid}"
        if seed_id in used_seeds or seed_id in used_artists or vid in used_pexels_ids:
            mp4_path.unlink(missing_ok=True)
            continue

        try:
            real_dur = probe_media_duration(mp4_path)
            if real_dur < min_dur:
                continue
            target_dur = round(min(max_dur, real_dur), 2)
            start_sec = round(max(0.0, (real_dur - target_dur) * 0.25), 2)

            try:
                boundaries, _ = detect_video_scene_boundaries(
                    mp4_path, threshold=float(clip_cfg.get("scenedetect_threshold", 27.0))
                )
                rel_cuts = [
                    SceneCut(cut_sec=round(t - start_sec, 3), cut_type="hard_cut")
                    for t in boundaries
                    if (start_sec + 1.0) < t < (start_sec + target_dur - 1.0)
                ][:10]
            except Exception:
                rel_cuts = []

            sample_id = f"3a_vid_px_{vid}"
            f_dir = frames_root / sample_id
            cropped_mp4 = videos_root / f"{sample_id}.mp4"
            export_cropped_silent_video(
                mp4_path,
                cropped_mp4,
                start_sec=start_sec,
                duration_sec=target_dur,
                max_side_px=int(clip_cfg.get("frame_max_side_px", 512)),
            )
            frame_files = extract_video_frames_1fps(
                mp4_path,
                f_dir,
                start_sec=start_sec,
                duration_sec=target_dur,
                fps=float(clip_cfg.get("extract_fps", 1.0)),
                max_side_px=int(clip_cfg.get("frame_max_side_px", 512)),
                jpeg_quality=int(clip_cfg.get("frame_jpeg_quality", 85)),
            )
            if len(frame_files) < int(min_dur) - 1:
                cropped_mp4.unlink(missing_ok=True)
                continue

            used_seeds.add(seed_id)
            used_artists.add(seed_id)
            used_pexels_ids.add(vid)

            if rel_cuts:
                cuts_str = ", ".join(f"{c.cut_sec:.1f}s" for c in rel_cuts)
                prompt_text = rng.choice(_VIDEO_RL_PROMPTS_WITH_CUTS).format(
                    dur=target_dur, cuts=cuts_str
                )
            else:
                prompt_text = rng.choice(_VIDEO_RL_PROMPTS_NO_CUTS).format(dur=target_dur)

            items.append(
                SourceItem(
                    sample_id=sample_id,
                    stage_id="06_rl_pool",
                    source=f"rl_pexels_{rec['source']}",
                    seed_id=seed_id,
                    artist_id=seed_id,
                    license="Pexels-Free",
                    modality="rl",
                    duration_sec=target_dur,
                    video_path=str(cropped_mp4.relative_to(root)),
                    frames_dir=str(f_dir.relative_to(root)),
                    frame_paths=[str(p.relative_to(root)) for p in frame_files],
                    scene_cuts=rel_cuts,
                    prep_metrics={
                        "num_cuts": len(rel_cuts),
                        "clip_start_sec": start_sec,
                    },
                    extra={
                        "prompt_text": prompt_text,
                        "rl_modality": "video",
                        "pexels_video_id": vid,
                        "video_scenario": rec.get("scenario_text", ""),
                    },
                )
            )
            pbar.update(1)
            if on_checkpoint and len(items) % 25 == 0:
                on_checkpoint()
        except Exception as exc:
            print(f"[3a-videos] Skipped {vid}: {exc}")
        finally:
            mp4_path.unlink(missing_ok=True)
    pbar.close()

    # Clean up temp MP4 dir
    try:
        for leftover in raw_dir.glob("*"):
            leftover.unlink(missing_ok=True)
        raw_dir.rmdir()
    except OSError:
        pass

    return items


def run_phase_a_rl_pool(
    cfg: dict[str, Any], *, on_checkpoint: Callable[[], None] | None = None
) -> dict[str, Any]:
    """Acquire strictly disjoint multimodal GRPO RL pool (50% text, 30% images, 20% silent videos)."""
    sdir = stage_dir(cfg)
    prep = cfg["sample_prep"]
    tier = cfg["tier"]
    target_n = resolve_tier_value(prep["target_items"], tier)
    shares = prep["modality_shares"]
    seed = int(prep.get("disjoint_seed", 9001))

    used_seeds, used_artists, used_pexels_ids = _collect_used_keys(
        cfg, prep.get("disjoint_from_stages", [])
    )

    n_text = int(round(target_n * float(shares.get("text_only", 0.50))))
    n_img = int(round(target_n * float(shares.get("image_and_text", 0.30))))
    n_vid = max(0, target_n - n_text - n_img)

    rng = random.Random(seed)
    text_items = _acquire_rl_text_items(
        prep,
        target_n=n_text,
        used_seeds=used_seeds,
        used_artists=used_artists,
        rng=rng,
    )
    img_items = _acquire_rl_image_items(
        cfg,
        target_n=n_img,
        used_seeds=used_seeds,
        used_artists=used_artists,
        rng=rng,
        seed=seed,
    )
    if on_checkpoint:
        write_manifest_parquet(sdir / "manifest.parquet", text_items + img_items)
        on_checkpoint()

    vid_items = _acquire_rl_video_items(
        cfg,
        target_n=n_vid,
        used_seeds=used_seeds,
        used_artists=used_artists,
        used_pexels_ids=used_pexels_ids,
        rng=rng,
        seed=seed,
        on_checkpoint=on_checkpoint,
    )

    all_items = text_items + img_items + vid_items
    write_manifest_parquet(sdir / "manifest.parquet", all_items)
    if on_checkpoint:
        on_checkpoint()

    return {
        "stage_id": "06_rl_pool",
        "rl_items": len(all_items),
        "by_modality": {
            "text": len(text_items),
            "image": len(img_items),
            "video": len(vid_items),
        },
        "excluded_sft_keys": len(used_seeds),
    }
