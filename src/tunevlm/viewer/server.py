"""FastAPI backend for the TuneVLM Advanced Multimodal Dataset Viewer & QA Studio."""

from __future__ import annotations

import mimetypes
import os
import random
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from tunevlm.data.common.media_utils import append_jsonl
from tunevlm.data.common.schemas import QAReviewRecord
from tunevlm.strudel.renderer import render_strudel_wav
from tunevlm.viewer.analytics import (
    build_overview,
    build_stage_analytics,
    compute_code_diff,
    load_stage_unified_records,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"


class ReviewPayload(BaseModel):
    verdict: str = Field(pattern="^(unreviewed|approved|flagged|rejected)$")
    tags: list[str] = Field(default_factory=list)
    notes: str = ""


class RenderPayload(BaseModel):
    round_idx: int | None = None
    code_override: str | None = None
    seconds: float | None = None


_HF_KNOWN_METADATA_FILES: tuple[tuple[str, str], ...] = (
    ("cost_ledger.jsonl", "cost_ledger.jsonl"),
    ("packed/dataset_summary.json", "packed/dataset_summary.json"),
    ("samples/01_text_to_strudel/manifest.parquet", "stages/01_text_to_strudel/manifest.parquet"),
    ("samples/02_strudel_edits/manifest.parquet", "stages/02_strudel_edits/manifest.parquet"),
    ("samples/03_image_to_strudel/manifest.parquet", "stages/03_image_to_strudel/manifest.parquet"),
    ("samples/04_video_to_strudel/manifest.parquet", "stages/04_video_to_strudel/manifest.parquet"),
    ("samples/06_rl_pool/manifest.parquet", "stages/06_rl_pool/manifest.parquet"),
    ("strudel/01_text_to_strudel/candidates.jsonl", "stages/01_text_to_strudel/candidates.jsonl"),
    ("strudel/01_text_to_strudel/batch_state.jsonl", "stages/01_text_to_strudel/batch_state.jsonl"),
    ("strudel/02_strudel_edits/candidates.jsonl", "stages/02_strudel_edits/candidates.jsonl"),
    ("strudel/02_strudel_edits/batch_state.jsonl", "stages/02_strudel_edits/batch_state.jsonl"),
    ("strudel/02_strudel_edits/manifest.parquet", "stages/02_strudel_edits/manifest.parquet"),
    ("strudel/03_image_to_strudel/candidates.jsonl", "stages/03_image_to_strudel/candidates.jsonl"),
    ("strudel/03_image_to_strudel/batch_state.jsonl", "stages/03_image_to_strudel/batch_state.jsonl"),
    ("strudel/04_video_to_strudel/candidates.jsonl", "stages/04_video_to_strudel/candidates.jsonl"),
    ("strudel/04_video_to_strudel/batch_state.jsonl", "stages/04_video_to_strudel/batch_state.jsonl"),
)


def _download_hf_meta_one(repo_id: str, rel: str, dst: Path, token: str | None) -> bool:
    from huggingface_hub import hf_hub_download

    try:
        cached = Path(
            hf_hub_download(
                repo_id=repo_id,
                filename=rel,
                repo_type="dataset",
                token=token,
            )
        )
    except Exception:
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp")
    shutil.copyfile(cached, tmp)
    os.chmod(tmp, 0o644)
    tmp.replace(dst)
    return True


def _sync_hf_metadata_only(hf_repo_id: str, meta_root: Path, *, token: str | None = None) -> str:
    """Sync ONLY lightweight metadata files (manifest.parquet, candidates/qa jsonl, cost_ledger) from HF.

    Zero media files (WAVs, images, frames) are downloaded — media streams on-demand over HTTPS.
    Fetches known stage files directly in parallel (~4s cold start vs ~40s listing 62k files).
    """
    hf_token = token or os.environ.get("HF_TOKEN")
    resolved = hf_repo_id.strip()
    if "/" not in resolved:
        from tunevlm.data.pack.publish_hf import resolve_hf_repo_id

        resolved = resolve_hf_repo_id(resolved, token=hf_token)

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(
            pool.map(
                lambda pair: _download_hf_meta_one(resolved, pair[0], meta_root / pair[1], hf_token),
                _HF_KNOWN_METADATA_FILES,
            )
        )
    if any(results):
        return resolved

    # Fallback for non-standard repo layouts: discover files via list_repo_files
    from huggingface_hub import HfApi

    api = HfApi(token=hf_token)
    files = api.list_repo_files(repo_id=resolved, repo_type="dataset")
    for rel in files:
        dst: Path | None = None
        if rel == "cost_ledger.jsonl":
            dst = meta_root / "cost_ledger.jsonl"
        elif rel.startswith("samples/") and rel.endswith("/manifest.parquet"):
            parts = rel.split("/")
            if len(parts) == 3:
                dst = meta_root / "stages" / parts[1] / "manifest.parquet"
        elif rel.startswith("strudel/") and rel.endswith((".jsonl", ".parquet")):
            parts = rel.split("/")
            if len(parts) == 3:
                dst = meta_root / "stages" / parts[1] / parts[2]
        elif rel == "packed/dataset_summary.json":
            dst = meta_root / "packed" / "dataset_summary.json"
        if dst is not None:
            _download_hf_meta_one(resolved, rel, dst, hf_token)

    return resolved


_SAMPLE_SORT_KEYS: dict[str, Any] = {
    "score_asc": lambda r: (r["best_composite_score"] is None, r["best_composite_score"] or 99.0),
    "score_desc": lambda r: (r["best_composite_score"] is None, -(r["best_composite_score"] or -1.0)),
    "cost_desc": lambda r: -float(r.get("total_cost_usd", 0.0)),
    "rounds_desc": lambda r: -len(r.get("attempt_history") or []),
    "dur_desc": lambda r: -float(r.get("duration_sec") or 0.0),
    "dur_asc": lambda r: float(r.get("duration_sec") or 0.0),
}


def _brief_search_text(brief: Any) -> str:
    if isinstance(brief, dict):
        return str(brief.get("music_prompt", ""))
    return str(brief or "")


def _matches_sample_filters(
    r: dict[str, Any],
    *,
    ql: str,
    status: str,
    source: str,
    qa: str,
    emotion: str,
    min_score: float | None,
    max_score: float | None,
    min_dur: float | None,
    max_dur: float | None,
) -> bool:
    if status and r["status"] != status:
        return False
    if source and r["source"] != source:
        return False
    if qa and r["qa"]["verdict"] != qa:
        return False
    if emotion and r.get("emotion_label") != emotion:
        return False
    sc = r.get("best_composite_score")
    if min_score is not None and (sc is None or sc < min_score):
        return False
    if max_score is not None and (sc is None or sc > max_score):
        return False
    dur = float(r.get("duration_sec") or 0.0)
    if min_dur is not None and dur < min_dur:
        return False
    if max_dur is not None and dur > max_dur:
        return False
    if not ql:
        return True
    hay = " ".join(
        [
            r["sample_id"],
            r["source"],
            str(r.get("genre_hint", "")),
            str(r.get("emotion_label", "")),
            str(r.get("scene_category", "")),
            _brief_search_text(r.get("music_brief")),
        ]
    ).lower()
    return ql in hay


def _compact_sample_row(r: dict[str, Any]) -> dict[str, Any]:
    thumb = (
        f"/api/media/{r['image_path']}"
        if r.get("image_path")
        else (f"/api/media/{r['frame_paths'][0]}" if r.get("frame_paths") else None)
    )
    return {
        "sample_id": r["sample_id"],
        "stage_id": r["stage_id"],
        "phase": r["phase"],
        "modality": r["modality"],
        "source": r["source"],
        "status": r["status"],
        "duration_sec": r["duration_sec"],
        "est_bpm": r.get("est_bpm"),
        "genre_hint": r.get("genre_hint", ""),
        "emotion_label": r.get("emotion_label", ""),
        "best_composite_score": r.get("best_composite_score"),
        "rounds": len(r.get("attempt_history") or []),
        "total_cost_usd": r.get("total_cost_usd", 0.0),
        "has_audio": bool(r.get("audio_path")),
        "has_image": bool(r.get("image_path")),
        "num_frames": len(r.get("frame_paths") or []),
        "num_cuts": len(r.get("scene_cuts") or []),
        "qa": r["qa"],
        "thumb_url": thumb,
    }


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _evict_oldest_files(cache_dir: Path, max_files: int) -> None:
    if max_files <= 0 or not cache_dir.is_dir():
        return
    wavs = sorted(
        (p for p in cache_dir.glob("*.wav") if p.is_file()),
        key=lambda p: p.stat().st_mtime,
    )
    for stale in wavs[: max(0, len(wavs) - max_files)]:
        stale.unlink(missing_ok=True)


def create_viewer_app(
    data_root: Path,
    *,
    asset_cache_dir: Path | None = None,
    modal_volume_name: str | None = None,
    modal_subdir: str | None = None,
    hf_repo_id: str | None = None,
    read_only: bool | None = None,
    allow_render: bool | None = None,
    max_render_cache_files: int = 120,
) -> FastAPI:
    root = Path(data_root).resolve()
    is_read_only = _env_flag("TUNEVLM_VIEWER_READ_ONLY", False) if read_only is None else bool(read_only)
    can_render = _env_flag("TUNEVLM_VIEWER_ALLOW_RENDER", True) if allow_render is None else bool(allow_render)
    hf_token = os.environ.get("HF_TOKEN")
    resolved_hf_repo: str | None = None
    hf_session = None
    if hf_repo_id:
        import requests

        resolved_hf_repo = _sync_hf_metadata_only(hf_repo_id, root, token=hf_token)
        hf_session = requests.Session()
        if hf_token:
            hf_session.headers.update({"Authorization": f"Bearer {hf_token}"})

    cache_base = Path(os.environ.get("TUNEVLM_VIEWER_CACHE_DIR", str(Path.cwd() / ".cache"))).resolve()
    cache_dir = (asset_cache_dir or (cache_base / "strudel-assets")).resolve()
    render_cache = (cache_base / "viewer-renders").resolve()
    render_cache.mkdir(parents=True, exist_ok=True)
    modal_lru = (cache_base / "viewer-modal-media").resolve()

    # In read-only public deployments (e.g. HF Spaces), cache parsed stage records in RAM for <5ms responses
    stage_cache: dict[str, list[dict[str, Any]]] = {}
    stage_cache_lock = threading.Lock()
    render_sem = threading.BoundedSemaphore(value=2)

    def _get_stage_records(stage_id: str) -> list[dict[str, Any]]:
        if not is_read_only:
            return load_stage_unified_records(root, stage_id)
        with stage_cache_lock:
            cached = stage_cache.get(stage_id)
            if cached is None:
                cached = load_stage_unified_records(root, stage_id)
                stage_cache[stage_id] = cached
            return cached

    app = FastAPI(title="TuneVLM Dataset QA Studio", docs_url="/api/docs")
    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "read_only": is_read_only,
            "allow_render": can_render,
            "hf_repo": resolved_hf_repo,
        }

    @app.get("/", response_class=HTMLResponse)
    def index():
        idx = STATIC_DIR / "index.html"
        if not idx.is_file():
            raise HTTPException(404, "Viewer UI assets not found")
        return idx.read_text(encoding="utf-8")

    @app.get("/api/overview")
    def get_overview():
        ov = build_overview(root)
        if resolved_hf_repo:
            ov["data_root"] = f"hf://{resolved_hf_repo} (live stream)"
        ov["read_only"] = is_read_only
        ov["allow_render"] = can_render
        return ov

    @app.get("/api/stages/{stage_id}/analytics")
    def get_analytics(stage_id: str):
        return build_stage_analytics(root, stage_id)

    @app.get("/api/stages/{stage_id}/samples")
    def list_samples(
        stage_id: str,
        q: str = "",
        status: str = "",
        source: str = "",
        qa: str = "",
        emotion: str = "",
        min_score: float | None = None,
        max_score: float | None = None,
        min_dur: float | None = None,
        max_dur: float | None = None,
        sort: str = "id_asc",
        seed: int = 42,
        offset: int = Query(0, ge=0),
        limit: int = Query(50, ge=1, le=200),
    ):
        recs = _get_stage_records(stage_id)
        ql = q.strip().lower()
        filtered = [
            r
            for r in recs
            if _matches_sample_filters(
                r,
                ql=ql,
                status=status,
                source=source,
                qa=qa,
                emotion=emotion,
                min_score=min_score,
                max_score=max_score,
                min_dur=min_dur,
                max_dur=max_dur,
            )
        ]
        if sort == "random":
            random.Random(seed).shuffle(filtered)
        elif sort in _SAMPLE_SORT_KEYS:
            filtered.sort(key=_SAMPLE_SORT_KEYS[sort])

        page = filtered[offset : offset + limit]
        return {
            "total": len(filtered),
            "offset": offset,
            "limit": limit,
            "items": [_compact_sample_row(r) for r in page],
        }

    @app.get("/api/stages/{stage_id}/samples/{sample_id}")
    def get_sample_detail(stage_id: str, sample_id: str):
        recs = _get_stage_records(stage_id)
        rec = next((r for r in recs if r["sample_id"] == sample_id), None)
        if rec is None:
            raise HTTPException(404, f"Sample {sample_id} not found in {stage_id}")

        # Attach round-to-round code diffs + edit v1/v2 diff
        atts = rec.get("attempt_history") or []
        for idx, att in enumerate(atts):
            if idx > 0:
                att["code_diff_vs_prev"] = compute_code_diff(
                    atts[idx - 1].get("strudel_code", ""),
                    att.get("strudel_code", ""),
                )
            else:
                att["code_diff_vs_prev"] = []
            # Check if viewer already has an on-demand rendered WAV cached
            cached_wav = render_cache / f"{stage_id}__{sample_id}__r{att['round_idx']}.wav"
            if att.get("rendered_wav_path") and (root / att["rendered_wav_path"]).is_file():
                att["rendered_audio_url"] = f"/api/media/{att['rendered_wav_path']}"
            elif cached_wav.is_file():
                att["rendered_audio_url"] = f"/api/rendered/{cached_wav.name}"
            else:
                att["rendered_audio_url"] = None

        if rec["modality"] == "edit":
            ex = rec.get("extra") or {}
            rec["edit_diff"] = compute_code_diff(
                str(ex.get("v1_code", "")), str(ex.get("v2_code", ""))
            )

        rec["audio_url"] = f"/api/media/{rec['audio_path']}" if rec.get("audio_path") else None
        rec["image_url"] = f"/api/media/{rec['image_path']}" if rec.get("image_path") else None
        rec["frame_urls"] = [f"/api/media/{p}" for p in (rec.get("frame_paths") or [])]
        return rec

    @app.post("/api/stages/{stage_id}/samples/{sample_id}/render")
    def render_sample_on_demand(stage_id: str, sample_id: str, body: RenderPayload):
        if not can_render:
            raise HTTPException(403, "On-demand Strudel rendering is disabled in this deployment")
        recs = _get_stage_records(stage_id)
        rec = next((r for r in recs if r["sample_id"] == sample_id), None)
        if rec is None:
            raise HTTPException(404, f"Sample {sample_id} not found")

        atts = rec.get("attempt_history") or []
        target_round = body.round_idx if body.round_idx is not None else rec.get("best_round_idx")
        code = body.code_override
        if not code:
            att = next(
                (a for a in atts if a["round_idx"] == target_round), atts[-1] if atts else None
            )
            if not att or not att.get("strudel_code"):
                raise HTTPException(400, "No Strudel code available for this sample/round")
            code = att["strudel_code"]
            target_round = att["round_idx"]

        seconds = min(45.0, max(5.0, float(body.seconds or rec.get("duration_sec") or 30.0)))
        suffix = "custom" if body.code_override else f"r{target_round}"
        out_wav = render_cache / f"{stage_id}__{sample_id}__{suffix}.wav"
        if out_wav.is_file() and not body.code_override:
            return {"audio_url": f"/api/rendered/{out_wav.name}", "stats": {"cached": True}}
        with render_sem:
            res = render_strudel_wav(code, out_wav, cache_dir, seconds=seconds)
        if not res.valid:
            raise HTTPException(422, res.error or "Strudel render failed")
        _evict_oldest_files(render_cache, max_render_cache_files)
        return {
            "audio_url": f"/api/rendered/{out_wav.name}",
            "stats": res.to_dict(),
        }

    @app.post("/api/stages/{stage_id}/samples/{sample_id}/review")
    def save_qa_review(stage_id: str, sample_id: str, body: ReviewPayload):
        if is_read_only:
            raise HTTPException(403, "QA Studio is running in public read-only mode")
        review = QAReviewRecord(
            sample_id=sample_id,
            stage_id=stage_id,
            verdict=body.verdict,  # type: ignore[arg-type]
            tags=body.tags,
            notes=body.notes,
        )
        if stage_id.startswith("eval__"):
            rev_path = root / "eval_results" / stage_id[len("eval__") :] / "qa_reviews.jsonl"
        else:
            rev_path = root / "stages" / stage_id / "qa_reviews.jsonl"
        append_jsonl(rev_path, [review])
        return review.model_dump()

    @app.get("/api/rendered/{filename}")
    def serve_rendered_wav(filename: str):
        safe = (render_cache / Path(filename).name).resolve()
        if not safe.is_file() or safe.parent != render_cache:
            raise HTTPException(404, "Rendered WAV not found")
        return FileResponse(safe, media_type="audio/wav")

    @app.get("/api/media/{rel_path:path}")
    def serve_media(rel_path: str, request: Request):
        target = (root / rel_path).resolve()
        if root not in target.parents and target != root:
            raise HTTPException(403, "Invalid media path")
        if target.is_file():
            return FileResponse(target)
        # Transparently map samples/<stage>/... <-> stages/<stage>/... for local eval media
        if rel_path.startswith("samples/"):
            alt = (root / rel_path.replace("samples/", "stages/", 1)).resolve()
            if root in alt.parents and alt.is_file():
                return FileResponse(alt)
        elif rel_path.startswith("stages/"):
            alt = (root / rel_path.replace("stages/", "samples/", 1)).resolve()
            if root in alt.parents and alt.is_file():
                return FileResponse(alt)

        # Direct zero-disk HTTPS streaming from Private Hugging Face Dataset repo
        if resolved_hf_repo and hf_session is not None:
            # Map stages/<stage_id>/media/... -> samples/<stage_id>/media/... (or strudel/<stage_id>/...)
            hf_candidates = []
            if rel_path.startswith("stages/"):
                suffix = rel_path[len("stages/") :]
                hf_candidates.append(f"samples/{suffix}")
                hf_candidates.append(f"strudel/{suffix}")
            hf_candidates.append(rel_path)

            req_headers: dict[str, str] = {}
            if request.headers.get("range"):
                req_headers["Range"] = request.headers["range"]

            for hf_rel in hf_candidates:
                url = f"https://huggingface.co/datasets/{resolved_hf_repo}/resolve/main/{hf_rel}"
                resp = hf_session.get(url, headers=req_headers, stream=True, timeout=30)
                if resp.status_code in (200, 206):
                    ctype = (
                        mimetypes.guess_type(hf_rel)[0]
                        or resp.headers.get("content-type")
                        or "application/octet-stream"
                    )
                    out_headers = {
                        "Cache-Control": "private, max-age=3600",
                        "Accept-Ranges": "bytes",
                    }
                    for h in ("content-length", "content-range"):
                        if resp.headers.get(h):
                            out_headers[h.title()] = resp.headers[h]

                    def _iter_bytes(r=resp):
                        try:
                            for chunk in r.iter_content(chunk_size=131072):
                                if chunk:
                                    yield chunk
                        finally:
                            r.close()

                    return StreamingResponse(
                        _iter_bytes(),
                        status_code=resp.status_code,
                        media_type=ctype,
                        headers=out_headers,
                    )
                resp.close()

        # Optional lazy pull from Modal Volume when viewing Modal datasets locally
        if modal_volume_name:
            remote_rel = (
                f"{modal_subdir.strip('/')}/{rel_path}"
                if (modal_subdir and modal_subdir.strip("/"))
                else rel_path
            )
            cached = (modal_lru / remote_rel).resolve()
            if cached.is_file():
                return FileResponse(cached)
            try:
                import modal

                vol = modal.Volume.from_name(modal_volume_name)
                cached.parent.mkdir(parents=True, exist_ok=True)
                with cached.open("wb") as fh:
                    for chunk in vol.read_file(remote_rel):
                        fh.write(chunk)
                return FileResponse(cached)
            except Exception as exc:
                raise HTTPException(
                    404, f"Media not found locally or on Modal Volume ({remote_rel}): {exc}"
                ) from exc

        raise HTTPException(404, f"Media file not found: {rel_path}")

    return app


def launch_viewer(
    data_root: Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8420,
    asset_cache_dir: Path | None = None,
    modal_volume_name: str | None = None,
    modal_subdir: str | None = None,
    hf_repo_id: str | None = None,
) -> None:
    import uvicorn

    app = create_viewer_app(
        data_root,
        asset_cache_dir=asset_cache_dir,
        modal_volume_name=modal_volume_name,
        modal_subdir=modal_subdir,
        hf_repo_id=hf_repo_id,
    )
    uvicorn.run(app, host=host, port=port, log_level="info")
