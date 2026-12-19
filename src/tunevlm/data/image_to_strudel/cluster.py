"""EmbeddingGemma 2 stratified diversity clustering for Stage 2A realistic images."""

from __future__ import annotations

import shutil
from typing import Any

import numpy as np

from tunevlm.data.common.config import data_root_path, resolve_tier_value, stage_dir
from tunevlm.data.common.gpu_models import EmbeddingGemma2Encoder, cluster_and_select_diverse
from tunevlm.data.common.media_utils import read_manifest_parquet, write_manifest_parquet
from tunevlm.data.common.schemas import SourceItem


def cluster_and_select_images(cfg: dict[str, Any]) -> dict[str, Any]:
    """Embed candidate images with EmbeddingGemma 2, cluster, enforce source quotas, and copy selected images."""
    root = data_root_path(cfg)
    sdir = stage_dir(cfg)
    tier = cfg["tier"]
    prep = cfg["sample_prep"]
    ccfg = prep["clustering"]
    target_n = resolve_tier_value(prep["target_pairs"], tier)

    cand_manifest = sdir / "_candidates" / "candidates_manifest.parquet"
    final_manifest = sdir / "manifest.parquet"
    if final_manifest.is_file():
        existing = read_manifest_parquet(final_manifest, SourceItem)
        if len(existing) >= target_n:
            return {
                "stage_id": "03_image_to_strudel",
                "reused_selected_images": len(existing),
                "unique_clusters": len({x.cluster_id for x in existing}),
            }
    items = read_manifest_parquet(cand_manifest, SourceItem)
    if not items:
        raise FileNotFoundError(f"No candidate images found at {cand_manifest}. Run acquire first.")

    # Over-select 1.2x before T2M synthesis + bottom-15% alignment pruning
    select_n = min(len(items), int(round(target_n * 1.2)) + 2)

    encoder = EmbeddingGemma2Encoder(
        ccfg.get("embedding_model", "google/embeddinggemma-2"),
        mode="image",
        truncate_dim=int(ccfg.get("truncate_dim", 256)),
    )
    try:
        convs = [
            [
                {"role": "system", "content": "task: clustering | query: "},
                {
                    "role": "user",
                    "content": [{"type": "image", "url": str(root / item.image_path)}],
                },
            ]
            for item in items
            if item.image_path
        ]
        emb = encoder.encode_conversations(
            convs,
            batch_size=int(ccfg.get("batch_size", 16)),
            max_soft_tokens=int(ccfg.get("max_soft_tokens", 70)),
        )
    finally:
        encoder.close()

    # Quality score from sharpness (normalized Laplacian variance)
    sharp = np.array(
        [float(x.prep_metrics.get("laplacian_var", 100.0)) for x in items], dtype=np.float32
    )
    scores = np.clip(sharp / max(1.0, float(np.percentile(sharp, 90))), 0.0, 1.0)

    # Compute source quotas from config shares
    group_labels = [x.source for x in items]
    group_quotas = {
        src: max(1, round(select_n * float(scfg.get("share", 0.0)) * 1.05))
        for src, scfg in prep["image_sources"].items()
        if float(scfg.get("share", 0.0)) > 0
    }

    selected_idx, cluster_ids = cluster_and_select_diverse(
        emb,
        scores,
        target_n=select_n,
        num_clusters=int(ccfg.get("num_clusters", 150)),
        min_dedup_dist=float(ccfg.get("min_dedup_dist", 0.08)),
        group_labels=group_labels,
        group_quotas=group_quotas,
    )

    kept_img_dir = sdir / "media" / "images"
    kept_img_dir.mkdir(parents=True, exist_ok=True)

    selected_items: list[SourceItem] = []
    selected_embs: list[np.ndarray] = []
    for idx in selected_idx:
        item = items[idx]
        assert item.image_path
        src_jpg = root / item.image_path
        dst_jpg = kept_img_dir / f"{item.sample_id}.jpg"
        if not dst_jpg.exists():
            shutil.copy2(src_jpg, dst_jpg)
        item.image_path = str(dst_jpg.relative_to(root))
        item.cluster_id = int(cluster_ids[idx])
        selected_items.append(item)
        selected_embs.append(emb[idx])

    np.save(sdir / "image_embeddings_256d.npy", np.vstack(selected_embs).astype(np.float32))
    write_manifest_parquet(sdir / "manifest.parquet", selected_items)

    # Remove unchosen temporary candidate images to save volume space
    shutil.rmtree(sdir / "_candidates", ignore_errors=True)
    return {
        "stage_id": "03_image_to_strudel",
        "selected_images": len(selected_items),
        "unique_clusters": len({x.cluster_id for x in selected_items}),
    }
