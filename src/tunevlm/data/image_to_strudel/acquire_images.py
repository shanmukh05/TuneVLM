"""Acquire 95% realistic photography/scene images + optional 5% WikiArt directly from Hugging Face."""

from __future__ import annotations

import io
from collections import defaultdict
from pathlib import Path
from typing import Any

import requests
from PIL import Image
from tqdm import tqdm

from tunevlm.data.common.config import data_root_path, resolve_tier_value, stage_dir
from tunevlm.data.common.media_utils import check_image_quality, write_manifest_parquet
from tunevlm.data.common.schemas import SourceItem


def _extract_pil_image(row: dict[str, Any], session: requests.Session, src_name: str) -> Image.Image | None:
    # 1. Direct PIL image columns (SUN397, COCO, EmoSet-118K, WikiArt)
    for key in ("image", "img", "jpg", "png"):
        val = row.get(key)
        if isinstance(val, Image.Image):
            return val.convert("RGB")
        if isinstance(val, dict) and val.get("bytes"):
            try:
                return Image.open(io.BytesIO(val["bytes"])).convert("RGB")
            except Exception:
                return None

    # 2. URL-backed datasets (Unsplash Lite: row['photo']['image_url']; Pexels Sharp: row['url'])
    url = None
    photo_obj = row.get("photo")
    if isinstance(photo_obj, dict) and photo_obj.get("image_url"):
        base = str(photo_obj["image_url"]).strip()
        url = f"{base}?w=512&auto=format&fit=crop" if "?" not in base else base
    elif isinstance(row.get("url"), str) and row["url"].startswith("http"):
        base = str(row["url"]).strip()
        if "pexels.com" in base and "?" not in base:
            url = f"{base}?auto=compress&cs=tinysrgb&w=512"
        else:
            url = base

    if url:
        try:
            resp = session.get(url, timeout=15)
            resp.raise_for_status()
            return Image.open(io.BytesIO(resp.content)).convert("RGB")
        except Exception:
            return None
    return None


def _extract_raw_id(row: dict[str, Any], idx: int) -> str:
    photo_obj = row.get("photo")
    if isinstance(photo_obj, dict) and photo_obj.get("id"):
        raw = str(photo_obj["id"])
    else:
        raw = str(row.get("photo_id") or row.get("image_id") or row.get("id") or f"{idx:06d}")
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in raw)[:48]


def _resize_and_save(img: Image.Image, out_path: Path, *, max_side: int, quality: int) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    w, h = img.size
    if max(w, h) > max_side:
        scale = max_side / float(max(w, h))
        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
    img.save(out_path, format="JPEG", quality=quality, optimize=True)


def acquire_candidate_images(cfg: dict[str, Any]) -> dict[str, Any]:
    """Stream sharp, high-diversity realistic images from Unsplash/Pexels/SUN397/COCO/EmoSet (+5% WikiArt)."""
    from datasets import load_dataset

    root = data_root_path(cfg)
    sdir = stage_dir(cfg)
    tier = cfg["tier"]
    prep = cfg["sample_prep"]
    target_pairs = resolve_tier_value(prep["target_pairs"], tier)
    manifest_path = sdir / "manifest.parquet"
    if manifest_path.is_file():
        from tunevlm.data.common.media_utils import read_manifest_parquet

        existing = read_manifest_parquet(manifest_path, SourceItem)
        if len(existing) >= target_pairs:
            return {
                "stage_id": "03_image_to_strudel",
                "reused_clustered_manifest": len(existing),
            }
    pool_target = resolve_tier_value(prep["candidate_pool_size"], tier)
    cand_manifest = sdir / "_candidates" / "candidates_manifest.parquet"
    if cand_manifest.is_file():
        from tunevlm.data.common.media_utils import read_manifest_parquet

        existing_cands = read_manifest_parquet(cand_manifest, SourceItem)
        if len(existing_cands) >= int(pool_target * 0.75):
            return {
                "stage_id": "03_image_to_strudel",
                "reused_candidates_manifest": len(existing_cands),
            }
    qcfg = prep["image_quality"]

    cand_dir = sdir / "_candidates" / "images"
    cand_dir.mkdir(parents=True, exist_ok=True)

    session = requests.Session()
    session.headers.update({"User-Agent": "TuneVLM-DatasetPrep/2.0"})

    items: list[SourceItem] = []
    source_stats: dict[str, int] = {}

    for src_name, src_cfg in prep["image_sources"].items():
        share = float(src_cfg.get("share", 0.0))
        quota = max(1, round(pool_target * share)) if share > 0 else 0
        if quota == 0:
            continue

        print(f"[2a-images] Streaming {quota} candidates from {src_name} ({src_cfg['hf_repo_id']})...")
        try:
            ds = load_dataset(
                src_cfg["hf_repo_id"],
                split=src_cfg.get("split", "train"),
                streaming=bool(src_cfg.get("streaming", True)),
            )
            if src_name in {"sun397", "emoset_118k", "wikiart"}:
                ds = ds.shuffle(seed=42, buffer_size=500)
        except Exception as exc:
            print(f"[2a-images] Warning: failed to open {src_name}: {exc}")
            source_stats[src_name] = 0
            continue

        # Balance evenly across emotions (EmoSet) or scene categories (SUN397)
        emotions = src_cfg.get("emotions")
        per_bucket_cap = (
            max(2, int((quota / len(emotions)) * 1.25))
            if emotions
            else (max(2, int((quota / 397.0) * 1.5)) if src_name == "sun397" else quota)
        )
        bucket_counts: dict[str, int] = defaultdict(int)
        kept = 0
        max_scan = max(quota * 15, 250)
        pbar = tqdm(total=quota, desc=f"Images ({src_name})")

        for idx, row in enumerate(ds):
            if kept >= quota or idx >= max_scan:
                break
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
                min_side_px=int(qcfg.get("min_side_px", 384)),
                min_aspect=float(qcfg.get("min_aspect_ratio", 0.4)),
                max_aspect=float(qcfg.get("max_aspect_ratio", 2.5)),
                min_laplacian_var=float(qcfg.get("min_laplacian_var", 35.0)),
            )
            if not ok:
                continue

            raw_id = _extract_raw_id(row, idx)
            sample_id = f"2a_{src_name}_{raw_id}"
            out_jpg = cand_dir / f"{sample_id}.jpg"
            _resize_and_save(
                img,
                out_jpg,
                max_side=int(qcfg.get("save_max_side_px", 512)),
                quality=int(qcfg.get("jpeg_quality", 88)),
            )

            bucket_counts[bucket_key] += 1
            kept += 1
            pbar.update(1)
            caption = (
                row.get("llava38b")
                or row.get("description")
                or row.get("text")
                or (row.get("photo", {}).get("description") if isinstance(row.get("photo"), dict) else "")
                or ""
            )
            items.append(
                SourceItem(
                    sample_id=sample_id,
                    stage_id="03_image_to_strudel",
                    source=src_name,
                    seed_id=f"{src_name}_{raw_id}",
                    artist_id=f"{src_name}_{raw_id}",
                    license="CC-BY-4.0" if src_name == "coco_candid" else src_name,
                    modality="image",
                    image_path=str(out_jpg.relative_to(root)),
                    emotion_label=emotion,
                    scene_category=scene,
                    prep_metrics=qmetrics,
                    extra={"source_caption": str(caption)[:400]},
                )
            )
        pbar.close()
        source_stats[src_name] = kept

    cand_manifest = sdir / "_candidates" / "candidates_manifest.parquet"
    write_manifest_parquet(cand_manifest, items)
    return {
        "stage_id": "03_image_to_strudel",
        "total_candidates": len(items),
        "by_source": source_stats,
        "manifest": str(cand_manifest),
    }
