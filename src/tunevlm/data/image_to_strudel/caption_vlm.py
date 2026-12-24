"""Open-weight VLM Image -> Structured 20-40s Instrumental Music Brief captioner (Phase A, $0 API)."""

from __future__ import annotations

import random
from typing import Any

from tqdm import tqdm

from tunevlm.data.common.config import data_root_path, load_prompt_template, stage_dir
from tunevlm.data.common.gpu_models import OpenVLMCaptioner
from tunevlm.data.common.media_utils import read_manifest_parquet, write_manifest_parquet
from tunevlm.data.common.schemas import SourceItem


def caption_selected_images(
    cfg: dict[str, Any], *, on_checkpoint: Any | None = None
) -> dict[str, Any]:
    """Generate structured purely-instrumental music briefs for every clustered image on Modal GPU."""
    root = data_root_path(cfg)
    sdir = stage_dir(cfg)
    vcfg = cfg["sample_prep"]["vlm_captioner"]
    manifest_path = sdir / "manifest.parquet"
    items = read_manifest_parquet(manifest_path, SourceItem)
    if not items:
        raise FileNotFoundError(f"Missing clustered image manifest at {manifest_path}")

    tmpl = load_prompt_template(cfg, "vlm_image_to_music_brief.md")
    min_s = float(vcfg.get("min_duration_sec", 20.0))
    max_s = float(vcfg.get("max_duration_sec", 40.0))
    max_tok = int(vcfg.get("max_new_tokens", 384))
    batch_size = max(1, int(vcfg.get("batch_size", 8)))
    rng = random.Random(42)

    pending: list[tuple[SourceItem, float, str]] = []
    for item in items:
        target_dur = round(rng.uniform(min_s, max_s), 1)
        if (
            item.music_brief
            and item.music_brief.get("music_prompt")
            and item.music_brief.get("image_summary")
        ):
            continue
        assert item.image_path
        prompt = tmpl.replace("{target_duration_sec:.0f}", f"{target_dur:.0f}")
        pending.append((item, target_dur, prompt))

    if not pending:
        return {"stage_id": "03_image_to_strudel", "captioned": 0, "total": len(items)}

    captioner = OpenVLMCaptioner(vcfg.get("model_id", "Qwen/Qwen2.5-VL-7B-Instruct"))
    captioned = 0
    since_ckpt = 0
    try:
        pbar = tqdm(total=len(pending), desc=f"VLM Image->Music Brief (bs={batch_size})")
        for start in range(0, len(pending), batch_size):
            chunk = pending[start : start + batch_size]
            batch_inputs = [(root / it.image_path, prompt) for it, _, prompt in chunk]
            briefs = captioner.caption_images_batch(batch_inputs, max_new_tokens=max_tok)
            for (item, target_dur, _), brief in zip(chunk, briefs, strict=True):
                brief["target_duration_sec"] = target_dur
                item.music_brief = brief
                item.duration_sec = target_dur
                item.genre_hint = str(brief.get("genre", "instrumental"))
                item.est_bpm = None
            captioned += len(chunk)
            since_ckpt += len(chunk)
            pbar.update(len(chunk))
            if since_ckpt >= 32:
                write_manifest_parquet(manifest_path, items)
                if on_checkpoint is not None:
                    on_checkpoint()
                since_ckpt = 0
        pbar.close()
    finally:
        captioner.close()
        if captioned > 0:
            write_manifest_parquet(manifest_path, items)
            if on_checkpoint is not None:
                on_checkpoint()

    return {"stage_id": "03_image_to_strudel", "captioned": captioned, "total": len(items)}
