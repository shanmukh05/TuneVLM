"""Real-caption prompt pool for Stage 1A Open T2M (40% MidiCaps, 30% MusicCaps, 30% MusicBench)."""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any

import pandas as pd

# Remove negation phrases before checking for vocal terms so "no vocals" / "no voice" pass cleanly
NEGATED_VOCAL_RE = re.compile(
    r"\b(no|without|zero|free of)\s+(vocals?|voice|singing|singers?|lyrics?|speech|rap|choir)\b",
    re.IGNORECASE,
)
VOCAL_RE = re.compile(
    r"\b(vocal\w*|sing(?:s|ing|er|ers)?|sang|sung|voice\w*|rap(?:s|ping|per)?|"
    r"lyrics?|choir|chorus singing|spoken|speech|talking|narrat\w*|chant\w*|humm\w*|opera|acapella)\b",
    re.IGNORECASE,
)
LOW_QUALITY_RE = re.compile(
    r"\b(low quality|poor quality|poor audio|amateur|phone recording|noisy|background noise|"
    r"crowd|audience|applause|hiss|distortion recording|muffled recording|live recording|cough|laugh)\b",
    re.IGNORECASE,
)
YTID_RE = re.compile(r"([A-Za-z0-9_-]{11})")


def is_clean_instrumental_caption(text: str) -> bool:
    if not text or len(text.strip()) < 30:
        return False
    if LOW_QUALITY_RE.search(text):
        return False
    stripped = NEGATED_VOCAL_RE.sub("", text)
    return not bool(VOCAL_RE.search(stripped))


def _allocate_quotas(total: int, shares: dict[str, float]) -> dict[str, int]:
    """Largest-remainder quota allocation (e.g. total=3 with 40/30/30 -> 1/1/1)."""
    raw = {k: total * float(v) for k, v in shares.items() if float(v) > 0}
    floors = {k: int(val) for k, val in raw.items()}
    remainder = total - sum(floors.values())
    order = sorted(raw.keys(), key=lambda k: -(raw[k] - floors[k]))
    for k in order[:remainder]:
        floors[k] += 1
    return floors


def _pick_duration(bpm: float | None, rng: random.Random, min_s: float, max_s: float) -> tuple[float, int]:
    tempo = float(bpm) if bpm and 55.0 <= float(bpm) <= 200.0 else 118.0
    bar_sec = 4.0 * (60.0 / tempo)
    valid_bars = [b for b in (8, 12, 16, 20) if min_s <= b * bar_sec <= max_s]
    bars = rng.choice(valid_bars) if valid_bars else 12
    dur = round(min(max_s, max(min_s, bars * bar_sec)), 2)
    return dur, bars


def _load_midicaps_briefs(
    repo_id: str, filename: str, quota: int, rng: random.Random, min_s: float, max_s: float
) -> list[dict[str, Any]]:
    from huggingface_hub import hf_hub_download

    if quota <= 0:
        return []
    path = Path(hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset"))
    # Reservoir-sample cleanly across all 168K rows without holding everything in RAM
    pool_limit = max(quota * 8, 400)
    reservoir: list[dict[str, Any]] = []
    seen_ok = 0
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            cap = str(row.get("caption") or "").strip()
            if not is_clean_instrumental_caption(cap):
                continue
            seen_ok += 1
            if len(reservoir) < pool_limit:
                reservoir.append(row)
            else:
                j = rng.randint(0, seen_ok - 1)
                if j < pool_limit:
                    reservoir[j] = row

    rng.shuffle(reservoir)
    briefs: list[dict[str, Any]] = []
    for row in reservoir[:quota]:
        genres = row.get("genre") or []
        moods = row.get("mood") or []
        chords = row.get("chord_summary") or []
        instruments = row.get("instrument_summary") or []
        bpm = row.get("tempo")
        key = str(row.get("key") or "")
        dur, bars = _pick_duration(bpm, rng, min_s, max_s)

        raw_cap = re.sub(r"\bsong\b", "instrumental track", row["caption"].strip(), flags=re.IGNORECASE)
        mood_str = f" Mood: {', '.join(moods[:3])}." if moods else ""
        music_prompt = f"Pure instrumental music. {raw_cap}{mood_str} Clean studio production, balanced punchy mix."

        loc = str(row.get("location") or f"midi_{len(briefs)}")
        briefs.append(
            {
                "prompt_source": "midicaps",
                "source_seed_id": f"midicaps_{Path(loc).stem}",
                "genre": genres[0] if genres else "instrumental",
                "bpm": float(bpm) if bpm else None,
                "key": key,
                "mood": ", ".join(moods[:4]),
                "instruments": instruments[:8],
                "chords": chords[:8],
                "target_duration_sec": dur,
                "bars": bars,
                "raw_caption": row["caption"].strip(),
                "music_prompt": music_prompt,
            }
        )
    return briefs


def _load_musiccaps_briefs(
    repo_id: str,
    filename: str,
    quota: int,
    rng: random.Random,
    min_s: float,
    max_s: float,
    used_ytids: set[str],
) -> list[dict[str, Any]]:
    from huggingface_hub import hf_hub_download

    if quota <= 0:
        return []
    path = Path(hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset"))
    df = pd.read_csv(path)
    rows = df.to_dict(orient="records")
    rng.shuffle(rows)

    briefs: list[dict[str, Any]] = []
    for row in rows:
        if len(briefs) >= quota:
            break
        ytid = str(row.get("ytid") or "").strip()
        if ytid and ytid in used_ytids:
            continue
        cap = str(row.get("caption") or "").strip()
        aspects = str(row.get("aspect_list") or "")
        if not is_clean_instrumental_caption(f"{cap} {aspects}"):
            continue
        if ytid:
            used_ytids.add(ytid)

        dur, bars = _pick_duration(None, rng, min_s, max_s)
        clean_cap = re.sub(r"\bsong\b", "instrumental track", cap, flags=re.IGNORECASE)
        prompt = (
            f"Pure instrumental studio music. {clean_cap} "
            "Crisp modern production with clear stereo separation and cohesive musical progression."
        )
        briefs.append(
            {
                "prompt_source": "musiccaps",
                "source_seed_id": f"musiccaps_{ytid or len(briefs)}",
                "genre": "instrumental",
                "bpm": None,
                "key": "",
                "mood": aspects[:120],
                "target_duration_sec": dur,
                "bars": bars,
                "raw_caption": cap,
                "music_prompt": prompt,
            }
        )
    return briefs


def _load_musicbench_briefs(
    repo_id: str,
    filename: str,
    quota: int,
    rng: random.Random,
    min_s: float,
    max_s: float,
    used_ytids: set[str],
) -> list[dict[str, Any]]:
    from huggingface_hub import hf_hub_download

    if quota <= 0:
        return []
    path = Path(hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset"))
    pool_limit = max(quota * 8, 400)
    reservoir: list[dict[str, Any]] = []
    seen_ok = 0

    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            cap = str(row.get("main_caption") or "").strip()
            if not is_clean_instrumental_caption(cap):
                continue
            loc = str(row.get("location") or "")
            m = YTID_RE.search(Path(loc).stem)
            ytid = m.group(1) if m else ""
            if ytid and ytid in used_ytids:
                continue
            seen_ok += 1
            if len(reservoir) < pool_limit:
                reservoir.append(row)
            else:
                j = rng.randint(0, seen_ok - 1)
                if j < pool_limit:
                    reservoir[j] = row

    rng.shuffle(reservoir)
    briefs: list[dict[str, Any]] = []
    seen_local_yt: set[str] = set()
    for row in reservoir:
        if len(briefs) >= quota:
            break
        loc = str(row.get("location") or "")
        m = YTID_RE.search(Path(loc).stem)
        ytid = m.group(1) if m else ""
        if ytid and (ytid in used_ytids or ytid in seen_local_yt):
            continue
        if ytid:
            used_ytids.add(ytid)
            seen_local_yt.add(ytid)

        cap = str(row.get("main_caption") or "").strip()
        extra_cues = [
            str(row.get(k) or "").strip()
            for k in ("prompt_bpm", "prompt_key", "prompt_ch", "prompt_bt")
            if row.get(k)
        ]
        bpm_val = None
        if row.get("prompt_bpm"):
            bm = re.search(r"(\d{2,3})", str(row["prompt_bpm"]))
            if bm:
                bpm_val = float(bm.group(1))
        dur, bars = _pick_duration(bpm_val, rng, min_s, max_s)

        clean_cap = re.sub(r"\bsong\b", "instrumental track", cap, flags=re.IGNORECASE)
        parts = ["Pure instrumental studio music.", clean_cap]
        for cue in extra_cues:
            if cue.lower() not in clean_cap.lower():
                parts.append(cue)
        parts.append("Clean modern studio mix with cohesive musical progression.")

        briefs.append(
            {
                "prompt_source": "musicbench",
                "source_seed_id": f"musicbench_{Path(loc).stem or len(briefs)}",
                "genre": "instrumental",
                "bpm": bpm_val,
                "key": str(row.get("prompt_key") or ""),
                "mood": "",
                "target_duration_sec": dur,
                "bars": bars,
                "raw_caption": cap,
                "music_prompt": " ".join(parts),
            }
        )
    return briefs


def sample_open_t2m_briefs(
    *,
    count: int,
    t2m_cfg: dict[str, Any],
    min_duration_sec: float = 20.0,
    max_duration_sec: float = 40.0,
    seed: int = 2026,
) -> list[dict[str, Any]]:
    """Sample deduplicated, pure-instrumental music briefs across 40% MidiCaps, 30% MusicCaps, 30% MusicBench."""
    sources = t2m_cfg["prompt_sources"]
    shares = {name: float(scfg.get("share", 0.0)) for name, scfg in sources.items()}
    quotas = _allocate_quotas(count, shares)
    rng = random.Random(seed)
    used_ytids: set[str] = set()

    # Sample MusicCaps before MusicBench so ytid dedup prevents duplicates across both
    by_src: list[list[dict[str, Any]]] = []
    if quotas.get("midicaps", 0) > 0:
        mc = sources["midicaps"]
        by_src.append(
            _load_midicaps_briefs(
                mc["hf_repo_id"], mc["filename"], quotas["midicaps"], rng, min_duration_sec, max_duration_sec
            )
        )
    if quotas.get("musiccaps", 0) > 0:
        gmc = sources["musiccaps"]
        by_src.append(
            _load_musiccaps_briefs(
                gmc["hf_repo_id"],
                gmc["filename"],
                quotas["musiccaps"],
                rng,
                min_duration_sec,
                max_duration_sec,
                used_ytids,
            )
        )
    if quotas.get("musicbench", 0) > 0:
        mb = sources["musicbench"]
        by_src.append(
            _load_musicbench_briefs(
                mb["hf_repo_id"],
                mb["filename"],
                quotas["musicbench"],
                rng,
                min_duration_sec,
                max_duration_sec,
                used_ytids,
            )
        )

    # Round-robin interleave so every prefix preserves the 40/30/30 balance
    briefs: list[dict[str, Any]] = []
    max_len = max((len(lst) for lst in by_src), default=0)
    for i in range(max_len):
        for lst in by_src:
            if i < len(lst):
                briefs.append(lst[i])
    return briefs
