#!/usr/bin/env python3
"""Build (and optionally deploy) a FREE Hugging Face Static Space for Code2Music-Omni QA Studio.

Produces a self-contained pure HTML/CSS/JS + JSON + bundled MP3/JPEG showcase (~25-40 MB):
  - Full-corpus analytics & histograms across all finalized v2.1 stages
  - Curated stratified sample per dataset stage (1A Text, 1B Edits, 2A Image, 2B Video)
  - Curated TuneVLM Stage 3 GRPO showcase tab (Text, 4-Turn Edit, Unguided Image, Multi-Cut Video)
  - Pre-rendered 128k MP3 Strudel audio + 96k MP3 original audio for instant A/B playback
  - Live embedded strudel.cc REPL for browser live-coding
  - Works on Hugging Face Free Static Spaces (`sdk: static`, $0/mo) even while dataset is private!
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from huggingface_hub import HfApi, hf_hub_download

from tunevlm.strudel.renderer import render_strudel_wav
from tunevlm.viewer.analytics import (
    build_overview,
    build_stage_analytics,
    compute_code_diff,
    load_stage_unified_records,
)
from tunevlm.viewer.server import STATIC_DIR, _brief_search_text, _compact_sample_row, _sync_hf_metadata_only

REPO_ROOT = Path(__file__).resolve().parent.parent

# Pin our exact NIME paper case-study IDs in the GRPO Stage 3 showcase tab
PINNED_EVAL_IDS: tuple[str, ...] = (
    "1b_ast_00336_1a_fma_127037_e0",
    "2a_coco_candid_5689_i0",
    "2a_unsplash_lite_hnzijjZAgIg_i0",
    "2b_v2m_H7pIqHa1l6s_v0",
    "1a_t2m_musiccaps_00025_p2",
)

STATIC_SPACE_README = """---
title: Code2Music-Omni · Dataset QA Studio
emoji: 🎵
colorFrom: blue
colorTo: purple
sdk: static
app_file: index.html
pinned: false
short_description: Interactive Code2Music-Omni v2.1 & TuneVLM QA Studio
---

# Code2Music-Omni · Dataset QA Studio (Static Showcase)

Interactive read-only explorer for the **Code2Music-Omni v2.1** multimodal music-coding dataset and **TuneVLM Stage 3 GRPO** benchmark outputs.

- **Full-corpus analytics:** Top-bar counts, cumulative API spend, and interactive histograms reflect the full finalized v2.1 corpus.
- **Curated interactive showcase:** Stratified samples across **Text (1A)**, **4-Turn Edits (1B)**, **Images (2A)**, **1 FPS Silent Videos with Scene Cuts (2B)**, and **TuneVLM Stage 3 GRPO** frozen-benchmark outputs.
- **Instant A/B audio & Live Strudel REPL:** Every sample includes pre-rendered Strudel MP3 audio, synchronized dual-waveform playback, 1 FPS video cut filmstrips, code diffs, composer reasoning traces, and an embedded `strudel.cc` live-coding REPL.
"""


def _ffmpeg_to_mp3(src_audio: Path, dst_mp3: Path, *, bitrate: str = "128k", max_sec: float | None = None) -> bool:
    dst_mp3.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src_audio)]
    if max_sec is not None:
        cmd += ["-t", f"{max_sec:.1f}"]
    cmd += ["-vn", "-ac", "2", "-ar", "44100", "-b:a", bitrate, str(dst_mp3)]
    res = subprocess.run(cmd, check=False, capture_output=True)
    return res.returncode == 0 and dst_mp3.is_file()


def _download_hf_media(
    repo_id: str, rel_path: str, dst_path: Path, *, token: str | None
) -> Path | None:
    """Download a single media asset from HF dataset repo into dst_path (handles stages/ -> samples/)."""
    if not rel_path:
        return None
    candidates = []
    if rel_path.startswith("stages/"):
        suf = rel_path[len("stages/") :]
        candidates.append(f"samples/{suf}")
        candidates.append(f"strudel/{suf}")
    candidates.append(rel_path)

    for hf_rel in candidates:
        try:
            cached = Path(
                hf_hub_download(
                    repo_id=repo_id,
                    filename=hf_rel,
                    repo_type="dataset",
                    token=token,
                )
            )
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(cached, dst_path)
            return dst_path
        except Exception:
            continue
    return None


def _select_stratified_dataset_samples(
    recs: list[dict[str, Any]], *, count: int, stage_id: str
) -> list[dict[str, Any]]:
    """Select `count` diverse, high-scoring accepted samples spread across sources and tempos."""
    eligible = [
        r
        for r in recs
        if r.get("status") in ("accepted", "accepted_floor")
        and (r.get("attempt_history") or [])
        and (r["attempt_history"][-1].get("strudel_code") or "").strip()
    ]
    if not eligible:
        return recs[:count]

    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in eligible:
        by_source[str(r.get("source") or "other")].append(r)

    # Sort each source bucket by score descending, preferring multi-cut videos for 2B
    for src, bucket in by_source.items():
        if stage_id == "04_video_to_strudel":
            bucket.sort(
                key=lambda r: (
                    1 if (r.get("scene_cuts") or []) else 0,
                    float(r.get("best_composite_score") or 0.0),
                ),
                reverse=True,
            )
        else:
            bucket.sort(key=lambda r: float(r.get("best_composite_score") or 0.0), reverse=True)

    picked: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    used_bpms: dict[int, int] = defaultdict(int)
    sources = sorted(by_source.keys())

    # Round-robin across sources while encouraging tempo diversity (max 2 per exact BPM)
    for pass_i in range(count * 3):
        if len(picked) >= count:
            break
        src = sources[pass_i % len(sources)]
        bucket = by_source[src]
        for r in bucket:
            sid = r["sample_id"]
            if sid in seen_ids:
                continue
            bpm = round(float(r.get("est_bpm") or 0.0))
            if pass_i < count * 2 and bpm > 0 and used_bpms[bpm] >= 2:
                continue
            picked.append(r)
            seen_ids.add(sid)
            if bpm > 0:
                used_bpms[bpm] += 1
            break
    return picked[:count]


def _select_eval_showcase_samples(
    recs: list[dict[str, Any]], *, per_modality: int = 4
) -> list[dict[str, Any]]:
    """Pick pinned case studies + top healthy GRPO outputs balanced across text, edit, image, video."""
    by_id = {r["sample_id"]: r for r in recs}
    picked: list[dict[str, Any]] = []
    mod_counts: dict[str, int] = defaultdict(int)
    seen: set[str] = set()

    for pid in PINNED_EVAL_IDS:
        r = by_id.get(pid)
        if r and r.get("status") == "accepted":
            picked.append(r)
            seen.add(pid)
            mod_counts[r["modality"]] += 1

    for mod in ("text", "edit", "image", "video"):
        cands = [
            r
            for r in recs
            if r["modality"] == mod
            and r["sample_id"] not in seen
            and r.get("status") == "accepted"
            and (r.get("attempt_history") or [])
        ]
        cands.sort(key=lambda r: float(r.get("best_composite_score") or 0.0), reverse=True)
        for r in cands:
            if mod_counts[mod] >= per_modality:
                break
            picked.append(r)
            seen.add(r["sample_id"])
            mod_counts[mod] += 1
    return picked


def _subsample_frames(paths: list[str], max_frames: int) -> list[str]:
    if len(paths) <= max_frames:
        return paths
    idxs = [round(i * (len(paths) - 1) / (max_frames - 1)) for i in range(max_frames)]
    return [paths[i] for i in idxs]


def _process_one_sample(
    rec: dict[str, Any],
    *,
    stage_id: str,
    out_dir: Path,
    asset_cache: Path,
    hf_repo: str,
    hf_token: str | None,
    max_video_frames: int,
    render_seconds: float,
    include_ref_audio: bool,
) -> dict[str, Any]:
    """Bundle media (image/frames/ref MP3) + pre-rendered Strudel MP3 for one showcase sample."""
    sid = rec["sample_id"]
    rec_out = json.loads(json.dumps(rec))  # deep copy
    media_root = out_dir / "media"

    # 1. Image or 1 FPS video frames
    rec_out["image_url"] = None
    rec_out["frame_urls"] = []
    if rec_out.get("image_path"):
        dst = media_root / "images" / f"{sid}.jpg"
        if _download_hf_media(hf_repo, rec_out["image_path"], dst, token=hf_token):
            rec_out["image_url"] = f"./media/images/{sid}.jpg"
    elif rec_out.get("frame_paths"):
        chosen = _subsample_frames(list(rec_out["frame_paths"]), max_video_frames)
        urls: list[str] = []
        for idx, rel in enumerate(chosen):
            dst = media_root / "frames" / sid / f"f{idx:02d}.jpg"
            if _download_hf_media(hf_repo, rel, dst, token=hf_token):
                urls.append(f"./media/frames/{sid}/f{idx:02d}.jpg")
        rec_out["frame_urls"] = urls

    # 2. Optional original reference audio (transcoded to compact 96k MP3)
    rec_out["audio_url"] = None
    if include_ref_audio and rec_out.get("audio_path") and not stage_id.startswith("eval__"):
        with tempfile.TemporaryDirectory(prefix="qa-ref-") as tmp:
            raw_p = _download_hf_media(hf_repo, rec_out["audio_path"], Path(tmp) / "ref.wav", token=hf_token)
            if raw_p is not None:
                dst_mp3 = media_root / "audio" / f"{stage_id}__{sid}__ref.mp3"
                if _ffmpeg_to_mp3(raw_p, dst_mp3, bitrate="96k", max_sec=render_seconds):
                    rec_out["audio_url"] = f"./media/audio/{dst_mp3.name}"

    # 3. Pre-render best Strudel attempt via pure-Node Superdough -> crisp 128k MP3
    atts = rec_out.get("attempt_history") or []
    best_round = rec_out.get("best_round_idx")
    for idx, att in enumerate(atts):
        att["code_diff_vs_prev"] = (
            compute_code_diff(atts[idx - 1].get("strudel_code", ""), att.get("strudel_code", ""))
            if idx > 0
            else []
        )
        att["rendered_audio_url"] = None

    target_att = next((a for a in atts if a["round_idx"] == best_round), atts[-1] if atts else None)
    if target_att and (target_att.get("strudel_code") or "").strip():
        dur = min(render_seconds, max(12.0, float(rec_out.get("duration_sec") or render_seconds)))
        with tempfile.TemporaryDirectory(prefix="qa-rend-") as tmp:
            wav_p = Path(tmp) / "strudel.wav"
            res = render_strudel_wav(
                target_att["strudel_code"],
                wav_p,
                asset_cache,
                seconds=dur,
                timeout_sec=60.0,
            )
            if res.valid and wav_p.is_file():
                dst_mp3 = media_root / "audio" / f"{stage_id}__{sid}__strudel.mp3"
                if _ffmpeg_to_mp3(wav_p, dst_mp3, bitrate="128k"):
                    target_att["rendered_audio_url"] = f"./media/audio/{dst_mp3.name}"
                    # Also populate on last attempt if different so UI immediately finds it
                    if atts and not atts[-1].get("rendered_audio_url"):
                        atts[-1]["rendered_audio_url"] = target_att["rendered_audio_url"]

    if rec_out.get("modality") == "edit":
        ex = rec_out.get("extra") or {}
        rec_out["edit_diff"] = compute_code_diff(str(ex.get("v1_code", "")), str(ex.get("v2_code", "")))

    return rec_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Build & deploy free Static HF Space for Code2Music-Omni QA Studio")
    parser.add_argument("--out-dir", default="spaces/qa_studio_static", help="Output static site folder")
    parser.add_argument("--dataset-repo", default="tensorfiend/code2music-omni", help="HF dataset repo ID")
    parser.add_argument("--eval-run", default="grpo_stage3_v21_r2", help="Local eval run dir under datasets/eval_results/")
    parser.add_argument("--per-stage", type=int, default=15, help="Curated samples per dataset stage (default: 15)")
    parser.add_argument("--eval-per-mod", type=int, default=4, help="GRPO showcase samples per modality (default: 4)")
    parser.add_argument("--max-video-frames", type=int, default=16, help="Max 1 FPS frames bundled per video")
    parser.add_argument("--render-seconds", type=float, default=20.0, help="Pre-rendered Strudel clip duration (s)")
    parser.add_argument("--workers", type=int, default=6, help="Parallel Node Superdough render workers")
    parser.add_argument("--skip-ref-audio", action="store_true", help="Omit original reference audio (pure Strudel audio only)")
    parser.add_argument("--deploy", action="store_true", help="Upload built static site to HF Static Space")
    parser.add_argument("--space-id", default="tensorfiend/code2music-omni-qa-studio", help="Target HF Static Space ID")
    parser.add_argument("--private", action="store_true", help="Create HF Static Space as private")
    args = parser.parse_args()

    load_dotenv(REPO_ROOT / ".env.local")
    hf_token = os.environ.get("HF_GPU_TOKEN") or os.environ.get("HF_TOKEN")
    if not hf_token:
        raise RuntimeError("HF_GPU_TOKEN or HF_TOKEN not found in .env.local")
    os.environ["HF_TOKEN"] = hf_token

    out_dir = (REPO_ROOT / args.out_dir).resolve()
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    asset_cache = (REPO_ROOT / ".cache" / "strudel-assets").resolve()
    asset_cache.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="tunevlm-static-meta-") as tmp:
        meta_root = Path(tmp) / "meta"
        print(f"[static-space] Syncing lightweight metadata from hf://{args.dataset_repo} ...", flush=True)
        _sync_hf_metadata_only(args.dataset_repo, meta_root, token=hf_token)

        # Attach local eval_frozen.jsonl + GRPO Stage 3 predictions so the GRPO Showcase tab builds cleanly!
        eval_src = REPO_ROOT / "datasets" / "eval_results" / args.eval_run
        eval_frozen_src = REPO_ROOT / "datasets" / "packed" / "eval_frozen.jsonl"
        eval_stage_id = f"eval__{args.eval_run}"
        if eval_src.is_dir() and eval_frozen_src.is_file():
            (meta_root / "packed").mkdir(parents=True, exist_ok=True)
            shutil.copy2(eval_frozen_src, meta_root / "packed" / "eval_frozen.jsonl")
            shutil.copytree(eval_src, meta_root / "eval_results" / args.eval_run, dirs_exist_ok=True)

        # Build full-corpus overview + analytics
        overview = build_overview(meta_root)
        overview["data_root"] = f"Code2Music-Omni v2.1 · Curated Static Showcase ({args.per_stage}/stage + GRPO Stage 3)"
        overview["read_only"] = True
        overview["allow_render"] = False
        # Keep only the 4 curated dataset stages + GRPO Stage 3 showcase tab (hide unlabeled 06_rl_pool)
        active_stages = [
            s for s in overview["stages"]
            if s["stage_id"] in ("01_text_to_strudel", "02_strudel_edits", "03_image_to_strudel", "04_video_to_strudel", eval_stage_id)
        ]
        for s in active_stages:
            if s["stage_id"] == eval_stage_id:
                s["label"] = "★ TuneVLM GRPO-3"
        overview["stages"] = active_stages

        (out_dir / "data" / "analytics").mkdir(parents=True, exist_ok=True)
        (out_dir / "data" / "overview.json").write_text(json.dumps(overview, indent=2), encoding="utf-8")

        total_rendered = 0
        total_bundled = 0
        for st in active_stages:
            sid = st["stage_id"]
            analytics = build_stage_analytics(meta_root, sid)
            (out_dir / "data" / "analytics" / f"{sid}.json").write_text(json.dumps(analytics), encoding="utf-8")

            all_recs = load_stage_unified_records(meta_root, sid)
            if sid == eval_stage_id:
                picked = _select_eval_showcase_samples(all_recs, per_modality=args.eval_per_mod)
            else:
                picked = _select_stratified_dataset_samples(all_recs, count=args.per_stage, stage_id=sid)

            print(f"[static-space] Stage {sid}: full={len(all_recs)} -> bundling {len(picked)} samples (rendering MP3s)...", flush=True)
            processed: list[dict[str, Any]] = []
            with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
                futs = [
                    pool.submit(
                        _process_one_sample,
                        r,
                        stage_id=sid,
                        out_dir=out_dir,
                        asset_cache=asset_cache,
                        hf_repo=args.dataset_repo,
                        hf_token=hf_token,
                        max_video_frames=args.max_video_frames,
                        render_seconds=args.render_seconds,
                        include_ref_audio=not args.skip_ref_audio,
                    )
                    for r in picked
                ]
                for fut in as_completed(futs):
                    processed.append(fut.result())

            # Preserve deterministic selection order
            order = {r["sample_id"]: i for i, r in enumerate(picked)}
            processed.sort(key=lambda r: order.get(r["sample_id"], 9999))

            compact_rows: list[dict[str, Any]] = []
            details_map: dict[str, dict[str, Any]] = {}
            for r in processed:
                row = _compact_sample_row(r)
                row["thumb_url"] = r.get("image_url") or (r["frame_urls"][0] if r.get("frame_urls") else None)
                row["search_text"] = _brief_search_text(r.get("music_brief"))
                compact_rows.append(row)
                details_map[r["sample_id"]] = r
                if any(a.get("rendered_audio_url") for a in (r.get("attempt_history") or [])):
                    total_rendered += 1
            total_bundled += len(processed)

            st_dir = out_dir / "data" / "stages" / sid
            st_dir.mkdir(parents=True, exist_ok=True)
            (st_dir / "samples.json").write_text(json.dumps(compact_rows), encoding="utf-8")
            (st_dir / "details.json").write_text(json.dumps(details_map), encoding="utf-8")

    # Copy frontend assets with static-mode boot flag + relative ./static/ paths
    shutil.copytree(STATIC_DIR, out_dir / "static", dirs_exist_ok=True)
    idx_html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    idx_html = idx_html.replace('href="/static/studio.css"', 'href="./static/studio.css"')
    idx_html = idx_html.replace(
        '<script src="/static/studio.js" type="module"></script>',
        '<script>window.STATIC_STUDIO_MODE = true;</script>\n  <script src="./static/studio.js" type="module"></script>',
    )
    (out_dir / "index.html").write_text(idx_html, encoding="utf-8")
    (out_dir / "static" / "index.html").unlink(missing_ok=True)
    (out_dir / "README.md").write_text(STATIC_SPACE_README, encoding="utf-8")

    total_bytes = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file())
    n_files = sum(1 for p in out_dir.rglob("*") if p.is_file())
    print(
        f"[static-space] Built {out_dir} in {time.monotonic() - t0:.1f}s: "
        f"{total_bundled} samples ({total_rendered} MP3 rendered), {n_files} files, {total_bytes / (1024 * 1024):.1f} MB",
        flush=True,
    )

    if args.deploy:
        api = HfApi(token=hf_token)
        api.create_repo(
            repo_id=args.space_id,
            repo_type="space",
            space_sdk="static",
            private=args.private,
            exist_ok=True,
        )
        api.upload_folder(
            folder_path=str(out_dir),
            repo_id=args.space_id,
            repo_type="space",
            commit_message=f"Deploy Code2Music-Omni v2.1 Static QA Studio ({total_bundled} samples)",
            delete_patterns=["*"],
        )
        print(f"[static-space] LIVE FREE STATIC SPACE: https://huggingface.co/spaces/{args.space_id}", flush=True)


if __name__ == "__main__":
    main()
