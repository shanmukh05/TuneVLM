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
    rng = random.Random(42)

    captioner = OpenVLMCaptioner(vcfg.get("model_id", "Qwen/Qwen2.5-VL-7B-Instruct"))
    captioned = 0
    try:
        for item in tqdm(items, desc="VLM Image->Music Brief"):
            if (
                item.music_brief
                and item.music_brief.get("music_prompt")
                and item.music_brief.get("image_summary")
            ):
                continue
            assert item.image_path
            target_dur = round(rng.uniform(min_s, max_s), 1)
            prompt = tmpl.replace("{target_duration_sec:.0f}", f"{target_dur:.0f}")
            brief = captioner.caption_image(root / item.image_path, prompt, max_new_tokens=max_tok)
            brief["target_duration_sec"] = target_dur
            item.music_brief = brief
            item.duration_sec = target_dur
            item.genre_hint = str(brief.get("genre", "instrumental"))
            item.est_bpm = (
                float(brief["bpm"]) if isinstance(brief.get("bpm"), (int, float)) else None
            )
            captioned += 1
            if captioned % 25 == 0:
                write_manifest_parquet(manifest_path, items)
                if on_checkpoint is not None:
                    on_checkpoint()
    finally:
        captioner.close()

    write_manifest_parquet(manifest_path, items)
    return {"stage_id": "03_image_to_strudel", "captioned": captioned, "total": len(items)}
