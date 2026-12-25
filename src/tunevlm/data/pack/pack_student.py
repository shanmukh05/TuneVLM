"""Pack verified V2 stages into audio-stripped Gemma 4 12B JSONL splits with strict artist/seed isolation."""

from __future__ import annotations

import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from tunevlm.data.common.config import data_root_path, resolve_tier_value, stage_dir
from tunevlm.data.common.cost_tracker import summarize_cost_ledger
from tunevlm.data.common.guardrails import expand_seed_keys, verify_split_isolation
from tunevlm.data.common.media_utils import read_jsonl, read_manifest_parquet, write_jsonl
from tunevlm.data.common.refinement import load_candidates
from tunevlm.data.common.schemas import QAReviewRecord, SampleRecord, SourceItem, StudentExample
from tunevlm.data.image_to_strudel.pipeline import pick_minimal_image_prompt

MINIMAL_VIDEO_PROMPTS = [
    "Score this video in Strudel.",
    "Compose a Strudel soundtrack for this video.",
    "Write a Strudel composition that matches the mood and motion of this clip.",
    "Create an evolving Strudel score fitting this video.",
    "Score this silent clip in Strudel code.",
    "Turn the pacing and atmosphere of this video into a Strudel arrangement.",
]


def pick_minimal_video_prompt(sample_id: str) -> str:
    return random.Random(f"min_vid_{sample_id}").choice(MINIMAL_VIDEO_PROMPTS)


def _load_qa_verdicts(stage_path: Path) -> dict[str, QAReviewRecord]:
    verdicts: dict[str, QAReviewRecord] = {}
    for rec in read_jsonl(stage_path / "qa_reviews.jsonl", QAReviewRecord):
        verdicts[rec.sample_id] = rec
    return verdicts


_DIR_CACHE: dict[Path, set[str]] = {}


def _fast_is_file(path: Path) -> bool:
    """Cached parent-directory membership check (avoids 30k individual FUSE stat calls)."""
    parent = path.parent
    names = _DIR_CACHE.get(parent)
    if names is None:
        try:
            names = set(p.name for p in parent.iterdir()) if parent.is_dir() else set()
        except OSError:
            names = set()
        _DIR_CACHE[parent] = names
    return path.name in names


def _to_canonical_repo_path(rel: str | None) -> str | None:
    """Normalize local/Modal `stages/<stage_id>/...` paths to canonical HF `samples/<stage_id>/...`."""
    if not rel:
        return rel
    return rel.replace("stages/", "samples/", 1) if rel.startswith("stages/") else rel


def _copy_student_media(
    data_root: Path,
    packed_media_root: Path,
    rel_paths: list[str],
    *,
    copy_media: bool = False,
) -> list[str]:
    """Resolve student media paths, verifying each file exists without duplicating 30k files when copy_media=False."""
    out: list[str] = []
    for rel in rel_paths:
        src = data_root / rel
        if not _fast_is_file(src):
            continue
        if copy_media:
            dst = packed_media_root / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists():
                shutil.copy2(src, dst)
            out.append(f"media/{rel}")
        else:
            canon = _to_canonical_repo_path(rel)
            if canon:
                out.append(canon)
    return out


def _sample_to_student_examples(
    rec: SampleRecord,
    *,
    split: str,
    data_root: Path,
    packed_media: Path,
    minimal_visual_ratio: float = 0.70,
) -> list[StudentExample]:
    best = rec.best_attempt
    if best is None or not best.compile_valid or not best.guardrails.passed or not best.thinking.strip():
        return []

    assistant_msg = {"role": "assistant", "thinking": best.thinking, "content": best.strudel_code}
    metrics = best.diff_metrics.model_dump() if best.diff_metrics else {}
    examples: list[StudentExample] = []

    if rec.modality == "text":
        prompts = best.prompts or []
        for idx, pv in enumerate(prompts):
            examples.append(
                StudentExample(
                    example_id=f"{rec.sample_id}_p{idx}",
                    sample_id=rec.sample_id,
                    stage_id=rec.stage_id,
                    slice_name=rec.slice_name,
                    split=split,  # type: ignore[arg-type]
                    modality="text",
                    seed_id=rec.seed_id,
                    artist_id=rec.artist_id,
                    prompt_style=pv.style,
                    duration_sec=rec.duration_sec,
                    messages=[{"role": "user", "content": pv.text}, assistant_msg],
                    metrics=metrics,
                )
            )
    elif rec.modality == "edit":
        initial_prompt = str(
            rec.extra.get("initial_prompt") or "Compose a Strudel music script."
        ).strip()
        v1_code = str(rec.extra.get("v1_code", ""))
        user_edit = best.complementary_text or "Improve the arrangement and fix any issues."
        examples.append(
            StudentExample(
                example_id=f"{rec.sample_id}_e0",
                sample_id=rec.sample_id,
                stage_id=rec.stage_id,
                slice_name=rec.slice_name,
                split=split,  # type: ignore[arg-type]
                modality="edit",
                seed_id=rec.seed_id,
                artist_id=rec.artist_id,
                prompt_style=str(rec.extra.get("edit_category", "edit")),
                duration_sec=rec.duration_sec,
                messages=[
                    {"role": "user", "content": initial_prompt},
                    {"role": "assistant", "content": v1_code},
                    {"role": "user", "content": user_edit},
                    assistant_msg,
                ],
                metrics=metrics,
            )
        )
    elif rec.modality == "image" and rec.image_path:
        imgs = _copy_student_media(data_root, packed_media, [rec.image_path])
        use_minimal = random.Random(rec.sample_id).random() < minimal_visual_ratio
        user_txt = (
            pick_minimal_image_prompt(rec.sample_id)
            if use_minimal
            else (best.complementary_text or "Score this image in Strudel.")
        )
        examples.append(
            StudentExample(
                example_id=f"{rec.sample_id}_i0",
                sample_id=rec.sample_id,
                stage_id=rec.stage_id,
                slice_name=rec.slice_name,
                split=split,  # type: ignore[arg-type]
                modality="image",
                seed_id=rec.seed_id,
                artist_id=rec.artist_id,
                prompt_style="minimal_visual" if use_minimal else "complementary_text",
                duration_sec=rec.duration_sec,
                images=imgs,
                messages=[{"role": "user", "content": f"<image>\n{user_txt}"}, assistant_msg],
                metrics=metrics,
            )
        )
    elif rec.modality == "video" and (rec.frame_paths or rec.video_path):
        frames = _copy_student_media(data_root, packed_media, rec.frame_paths)
        vid_copied = (
            _copy_student_media(data_root, packed_media, [rec.video_path]) if rec.video_path else []
        )
        cuts_str = ", ".join(f"{c.cut_sec:.1f}s" for c in rec.scene_cuts)
        use_minimal = random.Random(rec.sample_id).random() < minimal_visual_ratio
        tail = (
            pick_minimal_video_prompt(rec.sample_id)
            if use_minimal
            else (best.complementary_text or "Score this video in Strudel.")
        )
        if cuts_str:
            user_txt = f"<video>\n{rec.duration_sec:.1f}s clip, scene cuts at [{cuts_str}]. {tail}"
        else:
            user_txt = f"<video>\n{rec.duration_sec:.1f}s clip. {tail}"
        examples.append(
            StudentExample(
                example_id=f"{rec.sample_id}_v0",
                sample_id=rec.sample_id,
                stage_id=rec.stage_id,
                slice_name=rec.slice_name,
                split=split,  # type: ignore[arg-type]
                modality="video",
                seed_id=rec.seed_id,
                artist_id=rec.artist_id,
                prompt_style="minimal_video" if use_minimal else "director_text",
                duration_sec=rec.duration_sec,
                video_path=vid_copied[0] if vid_copied else None,
                video_frames=frames,
                scene_cuts=rec.scene_cuts,
                messages=[{"role": "user", "content": user_txt}, assistant_msg],
                metrics=metrics,
            )
        )
    return examples


def _record_isolation_keys(rec: SampleRecord) -> set[str]:
    """Return every atomic identity key linking a record to its source artist, audio, image, or video."""
    keys: set[str] = {f"sample::{rec.sample_id}"}
    for sk in expand_seed_keys(rec.seed_id):
        keys.add(f"seed::{sk}")
    if rec.artist_id:
        keys.add(f"artist::{rec.artist_id}")
    ex = rec.extra or {}
    for ref_k in ("base_video_sample_id", "mood_image_sample_id"):
        val = str(ex.get(ref_k) or "").strip()
        if val:
            keys.add(f"sample::{val}")
    return keys


def _carve_stratified_frozen_eval(
    all_sft: list[SampleRecord],
    *,
    eval_target: int,
    eval_mix: dict[str, float],
    rng: random.Random,
) -> tuple[set[str], set[int], dict[int, int]]:
    """Carve a stratified frozen benchmark across modalities & sources with connected-component zero leakage.

    Any record sharing an artist_id, seed_id (including Stage 2C composite parts), or derived sample_id
    with a selected eval record is placed in the same connected component and strictly locked out of training.
    """
    n = len(all_sft)
    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    key_owner: dict[str, int] = {}
    for idx, rec in enumerate(all_sft):
        for k in _record_isolation_keys(rec):
            if k in key_owner:
                _union(idx, key_owner[k])
            else:
                key_owner[k] = idx

    rec_to_comp = {idx: _find(idx) for idx in range(n)}
    comp_members: dict[int, list[int]] = defaultdict(list)
    for idx, cid in rec_to_comp.items():
        comp_members[cid].append(idx)

    # Order smaller modalities first so every modality cleanly hits its stratified quota
    modality_order = ("video", "edit", "image", "text")
    active_mods = [m for m in modality_order if any(r.modality == m for r in all_sft)]
    quotas: dict[str, int] = {}
    if active_mods and eval_target > 0:
        weights = {m: max(0.01, float(eval_mix.get(m, 0.20))) for m in active_mods}
        w_sum = sum(weights.values())
        assigned = 0
        for m in active_mods:
            q = int(round(eval_target * (weights[m] / w_sum)))
            quotas[m] = q
            assigned += q
        # Adjust rounding delta so sum(quotas) == eval_target
        i_adj = 0
        while assigned < eval_target:
            m = active_mods[i_adj % len(active_mods)]
            quotas[m] += 1
            assigned += 1
            i_adj += 1
        while assigned > eval_target:
            m = active_mods[i_adj % len(active_mods)]
            if quotas[m] > 1:
                quotas[m] -= 1
                assigned -= 1
            i_adj += 1

    eval_selected_ids: set[str] = set()
    eval_locked_comps: set[int] = set()

    for mod in active_mods:
        target_m = quotas.get(mod, 0)
        if target_m <= 0:
            continue
        by_source: dict[str, list[int]] = defaultdict(list)
        for idx, rec in enumerate(all_sft):
            if rec.modality == mod:
                by_source[rec.source].append(idx)
        for idxs in by_source.values():
            rng.shuffle(idxs)

        sources = sorted(by_source.keys())
        # Prefer picking components that aren't already locked; round-robin across dataset sources
        picked_m = 0
        # Keep at least 1 record for training if a modality only has 1 component in tiny smoke runs
        avail_comps = {rec_to_comp[idx] for idxs in by_source.values() for idx in idxs}
        max_pickable = len(avail_comps) - 1 if len(avail_comps) > 1 else len(avail_comps)
        cap_m = min(target_m, max(0, max_pickable))

        progressed = True
        while picked_m < cap_m and progressed:
            progressed = False
            for src in sources:
                if picked_m >= cap_m:
                    break
                bucket = by_source[src]
                while bucket:
                    idx = bucket.pop()
                    cid = rec_to_comp[idx]
                    if cid in eval_locked_comps:
                        continue
                    eval_locked_comps.add(cid)
                    eval_selected_ids.add(all_sft[idx].sample_id)
                    picked_m += 1
                    progressed = True
                    break

    return eval_selected_ids, eval_locked_comps, rec_to_comp


def _build_benchmark_reference_row(
    rec: SampleRecord, ex: StudentExample
) -> dict[str, Any]:
    """Build eval-only ground truth reference row (strictly kept out of training JSONLs)."""
    best = rec.best_attempt
    return {
        "example_id": ex.example_id,
        "sample_id": rec.sample_id,
        "stage_id": rec.stage_id,
        "slice_name": rec.slice_name,
        "modality": rec.modality,
        "source": rec.source,
        "seed_id": rec.seed_id,
        "artist_id": rec.artist_id,
        "prompt_style": ex.prompt_style,
        "duration_sec": rec.duration_sec,
        "reference_audio_path": _to_canonical_repo_path(rec.audio_path),
        "image_path": _to_canonical_repo_path(rec.image_path),
        "video_path": _to_canonical_repo_path(rec.video_path),
        "scene_cuts": [c.model_dump() for c in rec.scene_cuts],
        "v1_code": (rec.extra or {}).get("v1_code") if rec.modality == "edit" else None,
        "v1_error": (rec.extra or {}).get("v1_error") if rec.modality == "edit" else None,
        "teacher_strudel_code": best.strudel_code if best else "",
        "teacher_metrics": best.diff_metrics.model_dump() if (best and best.diff_metrics) else {},
    }


def pack_student_dataset(cfg: dict[str, Any]) -> dict[str, Any]:
    """Build final audio-stripped JSONLs under data_root/packed/ and validate zero split leakage."""
    root = data_root_path(cfg)
    pcfg = cfg["packing"]
    tier = cfg["tier"]
    packed_dir = root / "packed"
    packed_media = packed_dir / "media"
    copy_media = bool(pcfg.get("copy_media", False))
    packed_dir.mkdir(parents=True, exist_ok=True)
    if copy_media:
        packed_media.mkdir(parents=True, exist_ok=True)

    drop_verdicts = set(pcfg.get("drop_qa_verdicts", ["rejected"]))
    honor_qa = bool(pcfg.get("honor_qa_reviews", True))

    def _load_clean_stage(sid: str) -> list[SampleRecord]:
        sdir = stage_dir(cfg, sid)
        qa = _load_qa_verdicts(sdir) if honor_qa else {}
        out: list[SampleRecord] = []
        for rec in load_candidates(sdir).values():
            if rec.status not in {"accepted", "accepted_floor"}:
                continue
            if rec.sample_id in qa and qa[rec.sample_id].verdict in drop_verdicts:
                continue
            out.append(rec)
        return sorted(out, key=lambda r: r.sample_id)

    stage1_recs = [r for sid in pcfg["stage1_sources"] for r in _load_clean_stage(sid)]
    stage2_recs = [r for sid in pcfg["stage2_sources"] for r in _load_clean_stage(sid)]

    # Carve out strictly stratified, connected-component-isolated frozen benchmark before packing train sets
    eval_target = resolve_tier_value(pcfg["frozen_eval_size"], tier)
    eval_mix = pcfg.get(
        "frozen_eval_mix",
        {"text": 0.25, "edit": 0.15, "image": 0.30, "video": 0.30},
    )
    rng = random.Random(2026)
    all_sft = stage1_recs + stage2_recs
    eval_selected_ids, eval_locked_comps, rec_to_comp = _carve_stratified_frozen_eval(
        all_sft, eval_target=eval_target, eval_mix=eval_mix, rng=rng
    )
    sample_id_to_comp = {all_sft[i].sample_id: rec_to_comp[i] for i in range(len(all_sft))}

    train_s1: list[StudentExample] = []
    train_s2: list[StudentExample] = []
    eval_frozen: list[StudentExample] = []
    eval_references: list[dict[str, Any]] = []
    excluded_siblings = 0
    eval_text_prompt_cursor = 0

    minimal_visual_ratio = float(pcfg.get("minimal_visual_prompt_ratio", 0.70))

    def _emit_eval_record(rec: SampleRecord) -> None:
        nonlocal eval_text_prompt_cursor
        exs = _sample_to_student_examples(
            rec,
            split="eval_frozen",
            data_root=root,
            packed_media=packed_media,
            minimal_visual_ratio=minimal_visual_ratio,
        )
        if not exs:
            return
        # Keep 1 balanced prompt variant per Stage 1A benchmark track (cycling across styles)
        chosen = [exs[eval_text_prompt_cursor % len(exs)]] if rec.modality == "text" else exs
        if rec.modality == "text":
            eval_text_prompt_cursor += 1
        for ex in chosen:
            eval_frozen.append(ex)
            eval_references.append(_build_benchmark_reference_row(rec, ex))

    for r in stage1_recs:
        if r.sample_id in eval_selected_ids:
            _emit_eval_record(r)
        elif sample_id_to_comp[r.sample_id] in eval_locked_comps:
            # Sibling shares an artist/seed with an eval benchmark item -> NEVER put in training!
            excluded_siblings += 1
        else:
            train_s1.extend(
                _sample_to_student_examples(
                    r, split="train_stage1", data_root=root, packed_media=packed_media
                )
            )

    for r in stage2_recs:
        if r.sample_id in eval_selected_ids:
            _emit_eval_record(r)
        elif sample_id_to_comp[r.sample_id] in eval_locked_comps:
            # Sibling shares an artist/seed/component with an eval benchmark item -> NEVER put in training!
            excluded_siblings += 1
        else:
            train_s2.extend(
                _sample_to_student_examples(
                    r,
                    split="train_stage2",
                    data_root=root,
                    packed_media=packed_media,
                    minimal_visual_ratio=minimal_visual_ratio,
                )
            )

    # Add 40% Stage 1 replay into Stage 2 training mix
    replay_ratio = float(pcfg.get("stage1_replay_ratio_in_stage2", 0.40))
    if train_s1 and train_s2 and replay_ratio > 0:
        n_replay = min(
            len(train_s1), int(round(len(train_s2) * replay_ratio / max(0.05, 1.0 - replay_ratio)))
        )
        replay = [
            ex.model_copy(update={"split": "train_stage2"}) for ex in rng.sample(train_s1, n_replay)
        ]
        train_s2.extend(replay)

    # Pack Stage 3A unlabeled multimodal RL pool (strictly disjoint from train AND eval_locked components)
    rl_examples: list[StudentExample] = []
    used_train_eval_seeds: set[str] = set()
    used_train_eval_artists: set[str] = set()
    eval_locked_seeds: set[str] = set()
    eval_locked_artists: set[str] = set()
    for i, rec in enumerate(all_sft):
        s_keys = expand_seed_keys(rec.seed_id)
        used_train_eval_seeds.update(s_keys)
        if rec.artist_id:
            used_train_eval_artists.add(rec.artist_id)
        if rec_to_comp[i] in eval_locked_comps:
            eval_locked_seeds.update(s_keys)
            if rec.artist_id:
                eval_locked_artists.add(rec.artist_id)

    for sid in pcfg.get("stage3_sources", []):
        rl_manifest = stage_dir(cfg, sid) / "manifest.parquet"
        for item in read_manifest_parquet(rl_manifest, SourceItem):
            if (expand_seed_keys(item.seed_id) & used_train_eval_seeds) or (
                item.artist_id and item.artist_id in used_train_eval_artists
            ):
                continue
            rl_mod = str((item.extra or {}).get("rl_modality") or "text")
            prompt_text = str((item.extra or {}).get("prompt_text", "")).strip()
            imgs: list[str] = []
            frames: list[str] = []
            vid_rel: str | None = None

            if rl_mod == "image" and item.image_path:
                imgs = _copy_student_media(root, packed_media, [item.image_path])
                if not prompt_text:
                    prompt_text = (
                        f"<image>\nScore this scene as a {item.duration_sec:.0f}s Strudel JS track."
                    )
                elif "<image>" not in prompt_text:
                    prompt_text = f"<image>\n{prompt_text}"
            elif rl_mod == "video" and (item.frame_paths or item.video_path):
                frames = _copy_student_media(root, packed_media, item.frame_paths)
                if item.video_path:
                    vc = _copy_student_media(root, packed_media, [item.video_path])
                    vid_rel = vc[0] if vc else None
                if not prompt_text:
                    cuts_str = ", ".join(f"{c.cut_sec:.1f}s" for c in item.scene_cuts)
                    prompt_text = (
                        f"<video>\nScore this {item.duration_sec:.1f}s clip"
                        + (f" with scene cuts at [{cuts_str}]" if cuts_str else "")
                        + " in Strudel JS."
                    )
                elif "<video>" not in prompt_text:
                    prompt_text = f"<video>\n{prompt_text}"

            rl_examples.append(
                StudentExample(
                    example_id=item.sample_id,
                    sample_id=item.sample_id,
                    stage_id=item.stage_id,
                    slice_name="3A_rl_pool",
                    split="rl_stage3",
                    modality="rl",
                    seed_id=item.seed_id,
                    artist_id=item.artist_id,
                    prompt_style=f"rl_{rl_mod}",
                    duration_sec=item.duration_sec,
                    images=imgs,
                    video_path=vid_rel,
                    video_frames=frames,
                    scene_cuts=item.scene_cuts,
                    messages=[{"role": "user", "content": prompt_text}],
                )
            )

    ok_iso, iso_errors = verify_split_isolation(train_s1 + train_s2 + rl_examples + eval_frozen)
    if not ok_iso:
        raise RuntimeError("Split isolation check FAILED:\n" + "\n".join(iso_errors))

    write_jsonl(packed_dir / "train_sft_stage1.jsonl", train_s1)
    write_jsonl(packed_dir / "train_sft_stage2.jsonl", train_s2)
    write_jsonl(packed_dir / "rl_pool_stage3.jsonl", rl_examples)
    write_jsonl(packed_dir / "eval_frozen.jsonl", eval_frozen)

    # Write eval-only benchmark reference file & lockfile (strictly excluded from training)
    if bool(pcfg.get("emit_benchmark_references", True)):
        ref_path = packed_dir / "eval_frozen_references.jsonl"
        with ref_path.open("w", encoding="utf-8") as fh:
            for row in eval_references:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    eval_by_mod = dict(Counter(ex.modality for ex in eval_frozen))
    eval_by_src = dict(Counter(row["source"] for row in eval_references))
    lock_manifest = {
        "tier": tier,
        "total_eval_examples": len(eval_frozen),
        "excluded_sibling_records": excluded_siblings,
        "by_modality": eval_by_mod,
        "by_source": eval_by_src,
        "eval_sample_ids": sorted(eval_selected_ids),
        "eval_locked_seed_ids": sorted(eval_locked_seeds),
        "eval_locked_artist_ids": sorted(eval_locked_artists),
    }
    (packed_dir / "eval_frozen_manifest.json").write_text(
        json.dumps(lock_manifest, indent=2) + "\n", encoding="utf-8"
    )

    summary = {
        "tier": tier,
        "counts": {
            "train_sft_stage1": len(train_s1),
            "train_sft_stage2": len(train_s2),
            "rl_pool_stage3": len(rl_examples),
            "eval_frozen": len(eval_frozen),
        },
        "eval_frozen_by_modality": eval_by_mod,
        "eval_frozen_excluded_siblings": excluded_siblings,
        "split_isolation_verified": ok_iso,
        "costs": summarize_cost_ledger(root / "cost_ledger.jsonl"),
    }
    (packed_dir / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary
