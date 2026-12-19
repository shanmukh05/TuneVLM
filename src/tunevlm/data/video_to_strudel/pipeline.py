"""Stage 2B (Video-to-Strudel): VidMuse V2M-bench / V2M-20k Phase A + Phase B Gemini request builder."""

from __future__ import annotations

import json
import random
import re
import subprocess
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

from tunevlm.data.common.config import (
    data_root_path,
    load_enrich_system_prefix,
    load_prompt_template,
    load_transcribe_system_prefix,
    resolve_tier_value,
    stage_dir,
)
from tunevlm.data.common.gpu_models import (
    DemucsVocalFilter,
    EmbeddingGemma2Encoder,
    cluster_and_select_diverse,
)
from tunevlm.data.common.media_utils import (
    export_clean_audio_slice,
    extract_video_frames_1fps,
    read_manifest_parquet,
    write_manifest_parquet,
)
from tunevlm.data.common.midi_sheet import load_or_build_midi_sheet_block
from tunevlm.data.common.schemas import SampleRecord, SourceItem, WfCEnrichResponse
from tunevlm.data.video_to_strudel.smart_clip import select_best_scene_aligned_window


def _acquire_v2m_bench(hf_repo_id: str, raw_dir: Path, limit: int) -> list[tuple[str, Path, Path]]:
    """Pull pre-hosted V2M-bench silent MP4s paired with their matching music WAVs from Hugging Face."""
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    all_files = set(api.list_repo_files(repo_id=hf_repo_id, repo_type="dataset"))
    mp4s = [f for f in all_files if f.endswith(".mp4")]
    rng = random.Random(42)
    rng.shuffle(mp4s)
    mp4s = mp4s[:limit]
    out: list[tuple[str, Path, Path]] = []
    for rel in tqdm(mp4s, desc="VidMuse V2M-bench HF"):
        local_mp4 = Path(
            hf_hub_download(
                repo_id=hf_repo_id, filename=rel, repo_type="dataset", local_dir=str(raw_dir)
            )
        )
        # V2M-bench stores silent video in benchmark/video/<id>.mp4 and audio in benchmark/music/<id>.wav
        wav_rel = rel.replace("/video/", "/music/").rsplit(".", 1)[0] + ".wav"
        if wav_rel in all_files:
            local_aud = Path(
                hf_hub_download(
                    repo_id=hf_repo_id,
                    filename=wav_rel,
                    repo_type="dataset",
                    local_dir=str(raw_dir),
                )
            )
        else:
            local_aud = local_mp4
        out.append((local_mp4.stem, local_mp4, local_aud))
    return out


def _acquire_v2m_youtube(
    hf_repo_id: str,
    split_file: str,
    raw_dir: Path,
    limit: int,
    *,
    dl_cfg: dict[str, Any],
    cookies_path: Path | None = None,
) -> list[tuple[str, Path, Path]]:
    from huggingface_hub import hf_hub_download

    raw_dir.mkdir(parents=True, exist_ok=True)
    local_txt = hf_hub_download(repo_id=hf_repo_id, filename=split_file, repo_type="dataset")
    yt_re = re.compile(r"(?:v=|youtu\.be/|/)?([A-Za-z0-9_-]{11})(?:\b|$)")
    ids: list[str] = []
    seen: set[str] = set()
    for line in Path(local_txt).read_text(encoding="utf-8", errors="ignore").splitlines():
        m = yt_re.search(line.strip().split()[0].split(",")[0]) if line.strip() else None
        if m and m.group(1) not in seen:
            seen.add(m.group(1))
            ids.append(m.group(1))
    random.Random(42).shuffle(ids)
    ids = ids[:limit]

    start_t = dl_cfg.get("raw_window_start", "0:10")
    end_t = dl_cfg.get("raw_window_end", "1:30")
    max_h = int(dl_cfg.get("max_height", 480))

    def _dl(vid: str) -> tuple[str, Path, Path] | None:
        out_mp4 = raw_dir / f"{vid}.mp4"
        if out_mp4.exists():
            return vid, out_mp4, out_mp4
        cmd = [
            "yt-dlp",
            "--quiet",
            "--no-warnings",
            "--no-playlist",
            "-f",
            f"bv*[height<={max_h}][ext=mp4]+ba[ext=m4a]/b[height<={max_h}][ext=mp4]/b[height<={max_h}]",
            "--download-sections",
            f"*{start_t}-{end_t}",
            "--merge-output-format",
            "mp4",
            "-o",
            str(out_mp4),
        ]
        if cookies_path and cookies_path.is_file():
            cmd += ["--cookies", str(cookies_path)]
        cmd.append(f"https://www.youtube.com/watch?v={vid}")
        res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if res.returncode != 0 or not out_mp4.exists() or out_mp4.stat().st_size < 100_000:
            out_mp4.unlink(missing_ok=True)
            return None
        return vid, out_mp4, out_mp4

    out: list[tuple[str, Path, Path]] = []
    # Fast probe first 12 IDs so we fail fast if YouTube blocks cloud IPs without cookies.txt
    probe_ids = ids[:12]
    rest_ids = ids[12:]
    with ThreadPoolExecutor(max_workers=int(dl_cfg.get("workers", 6))) as pool:
        futs = [pool.submit(_dl, vid) for vid in probe_ids]
        for fut in as_completed(futs):
            pair = fut.result()
            if pair is not None:
                out.append(pair)
    if not out:
        print(
            "[2b-vidmuse] YouTube probe returned 0/12 videos (likely cloud IP bot-check without cookies.txt). "
            "Falling back to pre-hosted Hugging Face V2M-bench pairs."
        )
        return []
    with ThreadPoolExecutor(max_workers=int(dl_cfg.get("workers", 6))) as pool:
        futs = [pool.submit(_dl, vid) for vid in rest_ids]
        for fut in tqdm(as_completed(futs), total=len(futs), desc="VidMuse yt-dlp"):
            pair = fut.result()
            if pair is not None:
                out.append(pair)
    return out


def _compute_harmonic_ratio(wav_path: Path) -> float:
    """Measure harmonic energy share via librosa HPSS to filter out explosion/SFX-only trailers."""
    import librosa

    from tunevlm.data.common.media_utils import decode_audio_ffmpeg

    y = decode_audio_ffmpeg(wav_path, sample_rate=22050, mono=True)
    # Inspect middle 12s for speed
    sr = 22050
    if len(y) > sr * 12:
        mid = len(y) // 2
        y = y[max(0, mid - sr * 6) : mid + sr * 6]
    if len(y) < sr:
        return 0.0
    y_harm, y_perc = librosa.effects.hpss(y)
    h_e = float(np.mean(y_harm**2))
    p_e = float(np.mean(y_perc**2))
    return round(h_e / max(h_e + p_e, 1e-12), 4)


def run_phase_a_vidmuse(
    cfg: dict[str, Any],
    *,
    cookies_path: Path | None = None,
    t2m_backend_override: str | None = None,
    on_checkpoint: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Phase A (GPU): Hybrid 60% Diverse Pexels (VLM + Stable Audio 3 Medium) + 40% Strict Low-Demucs-Change VidMuse."""
    from tunevlm.data.video_to_strudel.acquire_pexels import prepare_pexels_real_videos

    root = data_root_path(cfg)
    sdir = stage_dir(cfg)
    tier = cfg["tier"]
    prep = cfg["sample_prep"]
    pool_n = resolve_tier_value(prep["candidate_pool_size"], tier)
    total_target = resolve_tier_value(prep["target_clips"], tier)
    shares = prep.get("source_shares", {"pexels_real": 0.60, "vidmuse_clean": 0.40})
    target_pexels = max(0, round(total_target * float(shares.get("pexels_real", 0.60))))
    target_vidmuse = max(0, total_target - target_pexels)
    split_spec = prep["split_by_tier"][tier]

    raw_dir = sdir / "_tmp_raw" / "mp4"
    tmp_clean_dir = sdir / "_tmp_raw" / "clean_full"
    audio_dir = sdir / "media" / "clean_audio"
    frames_root = sdir / "media" / "frames"
    audio_dir.mkdir(parents=True, exist_ok=True)
    frames_root.mkdir(parents=True, exist_ok=True)

    # ---- Source A (40%): Strictly Filtered VidMuse (minimal change after Demucs) ----
    vidmuse_ckpt = sdir / "_vidmuse_checkpoint.parquet"
    kept_vidmuse: list[SourceItem] = []
    vidmuse_passed_strict = 0
    vidmuse_rejected_demucs = 0
    vidmuse_rejected_harmonic = 0

    if target_vidmuse > 0 and vidmuse_ckpt.is_file():
        kept_vidmuse = read_manifest_parquet(vidmuse_ckpt, SourceItem)
        vidmuse_passed_strict = len(kept_vidmuse)
        print(f"[2b-vidmuse] Resumed {len(kept_vidmuse)} VidMuse clips from checkpoint.")
    elif target_vidmuse > 0:
        if split_spec == "V2M-bench":
            raw_videos = _acquire_v2m_bench(prep["hf_repo_id"], raw_dir, pool_n)
        else:
            raw_videos = _acquire_v2m_youtube(
                prep["hf_repo_id"],
                split_spec,
                raw_dir,
                pool_n,
                dl_cfg=prep["download"],
                cookies_path=cookies_path,
            )
            if not raw_videos:
                raw_videos = _acquire_v2m_bench(prep["hf_repo_id"], raw_dir, 300)

        demucs_cfg = prep["demucs"]
        clip_cfg = prep["smart_clip"]
        min_dbfs = float(demucs_cfg.get("min_music_dbfs", -28.0))
        min_mv = float(demucs_cfg.get("min_music_to_vocal_ratio", 3.0))
        min_ret = float(demucs_cfg.get("min_clean_energy_retention", 0.995))
        max_quiet = float(demucs_cfg.get("max_quiet_frame_fraction", 0.15))
        min_harm = float(demucs_cfg.get("min_harmonic_ratio", 0.30))

        demucs = DemucsVocalFilter(demucs_cfg.get("model_name", "htdemucs"))
        candidates: list[tuple[SourceItem, Path, Path]] = []

        try:
            for vid, mp4_path, audio_src_path in tqdm(
                raw_videos, desc="Strict Demucs + Smart Scene Clip (VidMuse)"
            ):
                full_clean = tmp_clean_dir / f"{vid}_no_vocals.wav"
                try:
                    dstats = demucs.separate_and_score(audio_src_path, out_clean_wav=full_clean)
                except Exception as exc:
                    print(f"[2b-vidmuse] Demucs skipped {vid}: {exc}")
                    continue

                if (
                    dstats["music_dbfs"] < min_dbfs
                    or dstats["music_to_vocal_ratio"] < min_mv
                    or dstats.get("clean_energy_retention", 0.0) < min_ret
                    or dstats.get("quiet_frame_fraction", 1.0) > max_quiet
                ):
                    vidmuse_rejected_demucs += 1
                    full_clean.unlink(missing_ok=True)
                    continue

                harm_ratio = _compute_harmonic_ratio(full_clean)
                if harm_ratio < min_harm:
                    vidmuse_rejected_harmonic += 1
                    full_clean.unlink(missing_ok=True)
                    continue

                try:
                    win = select_best_scene_aligned_window(
                        mp4_path,
                        full_clean,
                        min_duration_sec=float(clip_cfg.get("min_duration_sec", 20.0)),
                        max_duration_sec=float(clip_cfg.get("max_duration_sec", 40.0)),
                        min_internal_cuts=int(clip_cfg.get("min_internal_cuts", 2)),
                        max_internal_cuts=int(clip_cfg.get("max_internal_cuts", 10)),
                        threshold=float(clip_cfg.get("scenedetect_threshold", 27.0)),
                    )
                except Exception as exc:
                    print(f"[2b-vidmuse] Scene detect skipped {vid}: {exc}")
                    full_clean.unlink(missing_ok=True)
                    continue
                if win is None:
                    full_clean.unlink(missing_ok=True)
                    continue

                sample_id = f"2b_v2m_{vid}"
                clipped_wav = audio_dir / f"{sample_id}.wav"
                try:
                    export_clean_audio_slice(
                        full_clean,
                        clipped_wav,
                        start_sec=win.start_sec,
                        duration_sec=win.duration_sec,
                    )
                    full_clean.unlink(missing_ok=True)

                    f_dir = frames_root / sample_id
                    frame_files = extract_video_frames_1fps(
                        mp4_path,
                        f_dir,
                        start_sec=win.start_sec,
                        duration_sec=win.duration_sec,
                        fps=float(clip_cfg.get("extract_fps", 1.0)),
                        max_side_px=int(clip_cfg.get("frame_max_side_px", 512)),
                        jpeg_quality=int(clip_cfg.get("frame_jpeg_quality", 85)),
                    )
                except Exception as exc:
                    print(f"[2b-vidmuse] Clip/frame extract skipped {vid}: {exc}")
                    full_clean.unlink(missing_ok=True)
                    clipped_wav.unlink(missing_ok=True)
                    continue
                if not frame_files:
                    continue

                item = SourceItem(
                    sample_id=sample_id,
                    stage_id="04_video_to_strudel",
                    source=f"vidmuse_{split_spec}",
                    seed_id=f"vidmuse_{vid}",
                    artist_id=f"vidmuse_{vid}",
                    license="VidMuse-Research",
                    modality="video",
                    duration_sec=win.duration_sec,
                    est_bpm=win.est_bpm,
                    audio_path=str(clipped_wav.relative_to(root)),
                    frames_dir=str(f_dir.relative_to(root)),
                    frame_paths=[str(p.relative_to(root)) for p in frame_files],
                    scene_cuts=win.relative_cuts,
                    prep_metrics={
                        **dstats,
                        "harmonic_ratio": harm_ratio,
                        "clip_start_sec": win.start_sec,
                        "clip_end_sec": win.end_sec,
                        "num_cuts": len(win.relative_cuts),
                        "window_score": win.window_score,
                    },
                )
                candidates.append((item, mp4_path, audio_src_path))
        finally:
            demucs.close()

        vidmuse_passed_strict = len(candidates)
        if candidates:
            ccfg = prep["clustering"]
            mode = str(ccfg.get("embed_mode", "video"))
            encoder = EmbeddingGemma2Encoder(
                ccfg.get("embedding_model", "google/embeddinggemma-2"),
                mode="image" if mode == "video" else mode,
                truncate_dim=int(ccfg.get("truncate_dim", 256)),
            )
            max_frames = max(4, min(12, int(ccfg.get("video_max_frames", 8))))
            try:
                convs = []
                for item, _mp4_path, _ in candidates:
                    fps_paths = item.frame_paths
                    if len(fps_paths) > max_frames:
                        idxs = np.linspace(0, len(fps_paths) - 1, max_frames, dtype=int)
                        sampled_paths = [fps_paths[int(i)] for i in idxs]
                    else:
                        sampled_paths = list(fps_paths)
                    content: list[dict[str, Any]] = [
                        {"type": "image", "url": str(root / p)} for p in sampled_paths
                    ]
                    if mode == "joint" and item.audio_path:
                        content.append({"type": "audio", "url": str(root / item.audio_path)})
                    convs.append(
                        [
                            {"role": "system", "content": "task: clustering | query: "},
                            {"role": "user", "content": content},
                        ]
                    )
                emb = encoder.encode_conversations(
                    convs,
                    batch_size=int(ccfg.get("batch_size", 4)),
                    max_soft_tokens=int(ccfg.get("max_soft_tokens", 70)),
                )
            finally:
                encoder.close()

            # Rank by minimal Demucs change + harmonic continuity + music-to-vocal ratio
            music_scores = np.array(
                [
                    0.5 * float(item.prep_metrics.get("clean_energy_retention", 0.88))
                    + 0.3 * float(item.prep_metrics.get("harmonic_ratio", 0.5))
                    + 0.2 * min(1.0, float(item.prep_metrics.get("music_to_vocal_ratio", 3.0)) / 20.0)
                    for item, _, _ in candidates
                ],
                dtype=np.float32,
            )
            selected_idx, cluster_ids = cluster_and_select_diverse(
                emb,
                music_scores,
                target_n=min(target_vidmuse, len(candidates)),
                num_clusters=int(ccfg.get("num_clusters", 120)),
                min_dedup_dist=float(ccfg.get("min_dedup_dist", 0.08)),
            )
            selected_set = set(selected_idx)
            for idx, (item, mp4_path, audio_src_path) in enumerate(candidates):
                if idx in selected_set:
                    item.cluster_id = int(cluster_ids[idx])
                    kept_vidmuse.append(item)
                else:
                    if item.audio_path:
                        (root / item.audio_path).unlink(missing_ok=True)
                    if item.frames_dir:
                        for p in (root / item.frames_dir).glob("*"):
                            p.unlink(missing_ok=True)
                if bool(prep["download"].get("prune_raw_mp4_after_extract", True)):
                    mp4_path.unlink(missing_ok=True)
                    if audio_src_path != mp4_path:
                        audio_src_path.unlink(missing_ok=True)

        write_manifest_parquet(vidmuse_ckpt, kept_vidmuse)
        if on_checkpoint:
            on_checkpoint()

    # ---- Source B (60% + any strict-VidMuse shortfall): Diverse Real-World Pexels Videos -> Qwen2.5-VL -> Stable Audio 3 Medium ----
    effective_pexels_target = max(target_pexels, total_target - len(kept_vidmuse))
    kept_pexels, pexels_stats = prepare_pexels_real_videos(
        cfg,
        target_n=effective_pexels_target,
        t2m_backend_override=t2m_backend_override,
        on_checkpoint=on_checkpoint,
    )

    merged = kept_pexels + kept_vidmuse
    if not merged:
        raise RuntimeError("No clips survived Stage 2B hybrid preparation.")
    write_manifest_parquet(sdir / "manifest.parquet", merged)
    vidmuse_ckpt.unlink(missing_ok=True)
    (sdir / "_pexels_checkpoint.parquet").unlink(missing_ok=True)
    if on_checkpoint:
        on_checkpoint()
    return {
        "stage_id": "04_video_to_strudel",
        "total_selected": len(merged),
        "vidmuse_passed_strict": vidmuse_passed_strict,
        "vidmuse_rejected_demucs_or_holes": vidmuse_rejected_demucs,
        "vidmuse_rejected_low_harmonic": vidmuse_rejected_harmonic,
        "vidmuse_selected": len(kept_vidmuse),
        **pexels_stats,
    }


def _fmt_meta(val: Any) -> str:
    if isinstance(val, list):
        return ", ".join(str(x).strip() for x in val if str(x).strip())
    return str(val).strip() if val is not None else ""


def _build_video_metadata_block(record: SampleRecord) -> tuple[str, bool]:
    """Format rich Phase A Qwen2.5-VL video + musical metadata. Returns (block_text, has_visual_summary)."""
    mb = record.music_brief or {}
    pm = record.prep_metrics or {}
    lines: list[str] = []
    vis = _fmt_meta(mb.get("video_summary") or pm.get("scenario_text"))
    has_vis = bool(vis)
    if vis:
        lines.append(f"- **Visual Video Scene (what the student sees):** {vis}")
    genre = _fmt_meta(mb.get("genre") or record.extra.get("genre_hint"))
    if genre:
        lines.append(f"- **Genre / Style Hint:** {genre}")
    mood = _fmt_meta(mb.get("mood") or record.extra.get("emotion_label"))
    if mood:
        lines.append(f"- **Mood / Pacing:** {mood}")
    instruments = _fmt_meta(mb.get("instruments"))
    if instruments:
        lines.append(f"- **Expected Instruments:** {instruments}")
    key_hint = _fmt_meta(mb.get("key"))
    bpm_hint = mb.get("bpm") or record.extra.get("est_bpm")
    if key_hint or bpm_hint:
        lines.append(f"- **Key / BPM Hint:** key={key_hint or 'detect from audio'}, bpm~{bpm_hint or 'detect'}")
    mprompt = _fmt_meta(mb.get("music_prompt"))
    if mprompt:
        lines.append(f"- **Soundtrack Brief:** {mprompt}")
    if not lines:
        lines.append(
            "- **Visual Video Scene:** Multi-cut real-world silent video clip "
            "(up to 4 evenly spaced keyframes attached alongside the soundtrack)."
        )
    return "\n".join(lines), has_vis


def _sample_fallback_keyframes(record: SampleRecord, data_root: Path, max_frames: int = 4) -> list[Path]:
    """Attach up to 4 evenly spaced keyframes ONLY for clips lacking VLM text metadata (e.g. VidMuse 2%)."""
    fps = [data_root / p for p in (record.frame_paths or []) if (data_root / p).is_file()]
    if not fps:
        return []
    if len(fps) <= max_frames:
        return fps
    idxs = np.linspace(0, len(fps) - 1, max_frames, dtype=int)
    return [fps[int(i)] for i in idxs]


def build_stage_2b_request(
    record: SampleRecord,
    *,
    round_idx: int,
    cfg: dict[str, Any],
    data_root: Path,
) -> tuple[list[Path], str]:
    """Build Call-1 free-form Audio->Strudel request for Stage 2B (audio + PySceneDetect cuts)."""
    tcfg = cfg["teacher_gen"]
    assert record.audio_path, f"Missing audio on {record.sample_id}"
    orig_wav = data_root / record.audio_path
    cuts_payload = [c.model_dump() for c in record.scene_cuts]
    cuts_json = json.dumps(cuts_payload, indent=2)

    if round_idx == 0:
        tmpl = load_prompt_template(cfg, tcfg["task_prompt_file"])
        midi_sheet_block = (
            load_or_build_midi_sheet_block(record, data_root)
            if bool(cfg.get("teacher", {}).get("use_midi_guide", True))
            else ""
        )
        prompt = tmpl.format(
            duration_sec=record.duration_sec,
            est_bpm=record.extra.get("est_bpm") or 120.0,
            cuts_json=cuts_json,
            midi_sheet_block=midi_sheet_block,
        )
        return [orig_wav], prompt

    prev = record.attempt_history[-1]
    # Pure compile/syntax/AST failure: repair in text-only mode without resending audio
    if not prev.compile_valid:
        media: list[Path] = []
    else:
        media = [orig_wav]
        if prev.rendered_wav_path and (data_root / prev.rendered_wav_path).is_file():
            media.append(data_root / prev.rendered_wav_path)
    tmpl = load_prompt_template(cfg, tcfg["refine_prompt_file"])
    prompt = tmpl.format(
        round_idx=round_idx,
        max_rounds=int(tcfg.get("max_refinement_loops", 1)),
        prev_round_idx=prev.round_idx,
        duration_sec=record.duration_sec,
        cuts_json=cuts_json,
        previous_code=prev.strudel_code or "// (previous round failed before producing code)",
        diagnostics_block=prev.diagnostic_feedback,
    )
    return media, prompt


def stage_2b_schema_and_prefix(cfg: dict[str, Any]) -> tuple[None, str]:
    return None, load_transcribe_system_prefix(cfg)


def build_stage_2b_enrich_request(
    record: SampleRecord,
    *,
    cfg: dict[str, Any],
    data_root: Path,
) -> tuple[list[Path], str]:
    """Build Call-2 text-only request: Video Metadata + Cuts + Verified Strudel -> <think> + Director Text (ZERO audio)."""
    tcfg = cfg["teacher_gen"]
    best = record.best_attempt
    assert best and best.strudel_code, f"No verified strudel_code on {record.sample_id}"
    cuts_payload = [c.model_dump() for c in record.scene_cuts]
    cuts_json = json.dumps(cuts_payload, indent=2)
    first_cut = cuts_payload[0]["cut_sec"] if cuts_payload else round(record.duration_sec / 3.0, 1)
    video_metadata_block, has_vis = _build_video_metadata_block(record)
    cpm = float(best.cpm) if best.cpm and best.cpm > 0 else (float(record.extra.get("est_bpm") or 120.0) / 4.0)
    bpm = round(cpm * 4.0, 1)

    tmpl = load_prompt_template(cfg, tcfg.get("enrich_prompt_file", "wf_c_enrich.md"))
    prompt = tmpl.format(
        duration_sec=record.duration_sec,
        bpm=bpm,
        cpm=cpm,
        video_metadata_block=video_metadata_block,
        cuts_json=cuts_json,
        first_cut_sec=first_cut,
        strudel_code=best.strudel_code,
    )
    # Attach up to 4 fallback keyframes ONLY for clips lacking VLM visual summary (~2% VidMuse)
    media: list[Path] = []
    if not has_vis:
        media.extend(_sample_fallback_keyframes(record, data_root, max_frames=4))
    return media, prompt


def stage_2b_enrich_schema_and_prefix(cfg: dict[str, Any]) -> tuple[type[WfCEnrichResponse], str]:
    return WfCEnrichResponse, load_enrich_system_prefix(cfg)
