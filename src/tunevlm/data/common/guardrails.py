"""Guardrails: zero audio leakage, visual redundancy, license & split isolation checks."""

from __future__ import annotations

import re
from typing import Iterable

from tunevlm.data.common.schemas import GuardrailReport, StudentExample

# Strictly forbidden phrases in student-facing `thinking` traces
FORBIDDEN_AUDIO_LEAK_PATTERNS = [
    re.compile(r"\b(i hear|we hear|can hear|hearing|listening to|listened to)\b", re.IGNORECASE),
    re.compile(
        r"\b(in the audio|from the audio|reference audio|original audio|audio clip|audio file|audio track|input audio|audio 1|audio 2)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(transcrib\w*|original track|source track|reference track|input wav|rendered wav|previous round|previous attempt|soundtrack says|the clip sounds like|cuts_json|scene cut detector)\b",
        re.IGNORECASE,
    ),
]

# Heuristic visual-description cues that should NOT appear in complementary non-visual text
VISUAL_REDUNDANCY_PATTERNS = [
    re.compile(
        r"\b(in the image|in this photo|in the picture|in the video|shown in the|visible in the|we see|the photo shows|the image shows)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(bright blue sky|golden sunset|neon lights|rainy street|snowy mountain|dark forest|smiling woman|standing man)\b",
        re.IGNORECASE,
    ),
]


def check_thinking_audio_leak(thinking: str) -> list[str]:
    hits: list[str] = []
    if not thinking:
        return hits
    for pattern in FORBIDDEN_AUDIO_LEAK_PATTERNS:
        for match in pattern.finditer(thinking):
            hits.append(match.group(0))
    return sorted(set(hits))


def check_visual_redundancy(complementary_text: str | None) -> list[str]:
    hits: list[str] = []
    if not complementary_text:
        return hits
    for pattern in VISUAL_REDUNDANCY_PATTERNS:
        for match in pattern.finditer(complementary_text):
            hits.append(match.group(0))
    return sorted(set(hits))


def evaluate_guardrails(
    thinking: str,
    *,
    complementary_text: str | None = None,
    enforce_non_visual: bool = False,
) -> GuardrailReport:
    leak_hits = check_thinking_audio_leak(thinking)
    vis_hits = check_visual_redundancy(complementary_text) if enforce_non_visual else []
    notes: list[str] = []
    if leak_hits:
        notes.append(f"Audio-leak terms found in thinking: {', '.join(leak_hits)}")
    if vis_hits:
        notes.append(f"Visual redundancy cues found in complementary text: {', '.join(vis_hits)}")
    passed = not leak_hits and not vis_hits
    return GuardrailReport(
        passed=passed,
        audio_leak_hits=leak_hits,
        visual_redundancy_hits=vis_hits,
        notes=notes,
    )


def expand_seed_keys(seed_id: str | None) -> set[str]:
    """Expand composite seed_ids (e.g. Stage 2C '<video_seed>__<image_seed>') into all atomic seed keys."""
    if not seed_id:
        return set()
    keys = {seed_id}
    if "__" in seed_id:
        for part in seed_id.split("__"):
            if part:
                keys.add(part)
    return keys


def verify_split_isolation(examples: Iterable[StudentExample]) -> tuple[bool, list[str]]:
    """Verify zero sample_id, seed_id (including composite parts), or artist_id overlap across {train, rl, eval}."""
    bucket_samples: dict[str, set[str]] = {"train": set(), "rl": set(), "eval": set()}
    bucket_seeds: dict[str, set[str]] = {"train": set(), "rl": set(), "eval": set()}
    bucket_artists: dict[str, set[str]] = {"train": set(), "rl": set(), "eval": set()}

    for ex in examples:
        bucket = (
            "train"
            if ex.split in {"train_stage1", "train_stage2"}
            else ("rl" if ex.split == "rl_stage3" else "eval")
        )
        if ex.sample_id:
            bucket_samples[bucket].add(ex.sample_id)
        if ex.seed_id:
            bucket_seeds[bucket].update(expand_seed_keys(ex.seed_id))
        if ex.artist_id:
            bucket_artists[bucket].add(ex.artist_id)

    errors: list[str] = []
    pairs = [("train", "rl"), ("train", "eval"), ("rl", "eval")]
    for a, b in pairs:
        sample_overlap = bucket_samples[a] & bucket_samples[b]
        if sample_overlap:
            errors.append(f"sample_id overlap between {a} and {b}: {len(sample_overlap)} IDs")
        seed_overlap = bucket_seeds[a] & bucket_seeds[b]
        if seed_overlap:
            errors.append(f"seed_id overlap between {a} and {b}: {len(seed_overlap)} IDs")
        artist_overlap = bucket_artists[a] & bucket_artists[b]
        if artist_overlap:
            errors.append(f"artist_id overlap between {a} and {b}: {len(artist_overlap)} IDs")
    return len(errors) == 0, errors
