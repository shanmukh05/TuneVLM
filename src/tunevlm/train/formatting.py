"""Single-source-of-truth Gemma 4 12B message formatting, media resolution, output parsing, and collator."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

_MEDIA_TAG_PREFIX_RE = re.compile(r"^\s*(?:<image>|<video>)\s*\n?", re.IGNORECASE)
_GEMMA4_THOUGHT_RE = re.compile(r"<\|channel>thought\s*\n?(.*?)<channel\|>(.*)", re.DOTALL)
_XML_THINK_RE = re.compile(r"<think>\s*(.*?)\s*</think>(.*)", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"^```(?:javascript|js|strudel)?\s*\n(.*?)\n?```\s*$", re.DOTALL | re.IGNORECASE)
_TRAILING_SPECIAL_RE = re.compile(r"(?:<turn\|>|<eos>|<\|endoftext\|>|\s)+$")


def _candidate_local_paths(rel_path: str, data_root: Path) -> list[Path]:
    """Order local lookup candidates to avoid redundant FUSE misses on Modal Volumes (`stages/`)."""
    direct = data_root / rel_path
    if rel_path.startswith("samples/"):
        stages_alt = data_root / rel_path.replace("samples/", "stages/", 1)
        if (data_root / "stages").is_dir() and not (data_root / "samples").is_dir():
            return [stages_alt, direct]
        return [direct, stages_alt]
    if rel_path.startswith("stages/"):
        return [direct, data_root / rel_path.replace("stages/", "samples/", 1)]
    return [direct]


def resolve_media_path(
    rel_path: str | None,
    *,
    data_root: Path,
    hf_dataset_repo: str | None = None,
) -> Path | None:
    """Resolve canonical `samples/<stage_id>/media/...` paths on HF checkouts, Modal Volumes, or lazy HF cache."""
    if not rel_path:
        return None
    p = Path(rel_path)
    if p.is_absolute() and p.is_file():
        return p

    for cand in _candidate_local_paths(rel_path, data_root):
        if cand.is_file():
            return cand

    if not hf_dataset_repo:
        return None

    from huggingface_hub import hf_hub_download

    hf_rel = rel_path.replace("stages/", "samples/", 1) if rel_path.startswith("stages/") else rel_path
    downloaded = hf_hub_download(
        repo_id=hf_dataset_repo,
        repo_type="dataset",
        filename=hf_rel,
        token=os.environ.get("HF_TOKEN"),
    )
    return Path(downloaded)


def _subsample_indices(n: int, max_items: int) -> list[int]:
    if n <= max_items:
        return list(range(n))
    if max_items <= 1:
        return [0]
    return [round(i * (n - 1) / (max_items - 1)) for i in range(max_items)]


def _load_pil_frames(frame_paths: list[Path], max_frames: int) -> list[Any]:
    from PIL import Image

    idxs = _subsample_indices(len(frame_paths), max_frames)
    frames = []
    for idx in idxs:
        with Image.open(frame_paths[idx]) as im:
            frames.append(im.convert("RGB"))
    return frames


def load_packed_jsonl(
    jsonl_path: Path,
    *,
    modalities: list[str] | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Read a packed StudentExample JSONL split with optional modality filtering and row cap."""
    rows: list[dict[str, Any]] = []
    allowed = set(modalities) if modalities else None
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if allowed is not None and row.get("modality") not in allowed:
                continue
            rows.append(row)
            if limit is not None and len(rows) >= limit:
                break
    return rows


def _resolve_image_parts(
    raw_images: list[str],
    *,
    example_id: Any,
    data_root: Path,
    hf_dataset_repo: str | None,
    load_images_as_pil: bool,
) -> list[dict[str, Any]]:
    parts: list[dict[str, Any]] = []
    for img_rel in raw_images:
        resolved = resolve_media_path(img_rel, data_root=data_root, hf_dataset_repo=hf_dataset_repo)
        if resolved is None:
            raise FileNotFoundError(f"Missing image '{img_rel}' for example {example_id} under {data_root}")
        if load_images_as_pil:
            from PIL import Image

            with Image.open(resolved) as im:
                parts.append({"type": "image", "image": im.convert("RGB")})
        else:
            parts.append({"type": "image", "image": str(resolved)})
    return parts


def _resolve_video_parts(
    raw_video: str | None,
    raw_frames: list[str],
    *,
    example_id: Any,
    data_root: Path,
    hf_dataset_repo: str | None,
    prefer_mp4: bool,
    max_video_frames: int,
) -> list[dict[str, Any]]:
    if prefer_mp4 and raw_video:
        mp4_resolved = resolve_media_path(raw_video, data_root=data_root, hf_dataset_repo=hf_dataset_repo)
        if mp4_resolved is not None:
            return [{"type": "video", "video": str(mp4_resolved)}]

    sampled_raw_frames = (
        [raw_frames[idx] for idx in _subsample_indices(len(raw_frames), max_video_frames)]
        if raw_frames
        else []
    )
    resolved_frames = [
        fp
        for fp in (
            resolve_media_path(f_rel, data_root=data_root, hf_dataset_repo=hf_dataset_repo)
            for f_rel in sampled_raw_frames
        )
        if fp is not None
    ]
    if resolved_frames:
        return [{"type": "video", "video": _load_pil_frames(resolved_frames, max_video_frames)}]
    raise FileNotFoundError(f"Missing video '{raw_video}' and frames for example {example_id} under {data_root}")


def _resolve_visual_media_parts(
    row: dict[str, Any],
    *,
    data_root: Path,
    prefer_mp4: bool,
    max_video_frames: int,
    hf_dataset_repo: str | None,
    load_images_as_pil: bool,
) -> list[dict[str, Any]]:
    raw_images = [p for p in (row.get("images") or []) if p]
    if raw_images:
        return _resolve_image_parts(
            raw_images,
            example_id=row.get("example_id"),
            data_root=data_root,
            hf_dataset_repo=hf_dataset_repo,
            load_images_as_pil=load_images_as_pil,
        )
    raw_video = row.get("video_path")
    raw_frames = [p for p in (row.get("video_frames") or []) if p]
    if raw_video or raw_frames:
        return _resolve_video_parts(
            raw_video,
            raw_frames,
            example_id=row.get("example_id"),
            data_root=data_root,
            hf_dataset_repo=hf_dataset_repo,
            prefer_mp4=prefer_mp4,
            max_video_frames=max_video_frames,
        )
    return []


def _format_turn_message(msg: dict[str, Any], media_parts: list[dict[str, Any]] | None) -> dict[str, Any]:
    role = msg["role"]
    text = str(msg.get("content") or "")
    if role == "user":
        if media_parts:
            clean_text = _MEDIA_TAG_PREFIX_RE.sub("", text).strip()
            return {"role": "user", "content": [*media_parts, {"type": "text", "text": clean_text}]}
        return {"role": "user", "content": text.strip()}
    if role == "assistant":
        entry: dict[str, Any] = {"role": "assistant", "content": text}
        thinking = str(msg.get("thinking") or msg.get("reasoning_content") or "").strip()
        if thinking:
            entry["reasoning_content"] = thinking
        return entry
    return {"role": role, "content": text}


def example_to_gemma4_messages(
    row: dict[str, Any],
    *,
    data_root: Path,
    system_prompt: str = "",
    prefer_mp4: bool = True,
    max_video_frames: int = 24,
    include_target_assistant: bool = True,
    hf_dataset_repo: str | None = None,
    load_images_as_pil: bool = False,
) -> list[dict[str, Any]]:
    """Convert a packed StudentExample row into official `google/gemma-4-12B-it` chat_template messages."""
    raw_msgs = list(row.get("messages") or [])
    if not raw_msgs:
        raise ValueError(f"Row {row.get('example_id')} has empty messages")
    if not include_target_assistant and raw_msgs[-1].get("role") == "assistant":
        raw_msgs = raw_msgs[:-1]

    out: list[dict[str, Any]] = []
    if system_prompt.strip():
        out.append({"role": "system", "content": system_prompt.strip()})

    pending_media = _resolve_visual_media_parts(
        row,
        data_root=data_root,
        prefer_mp4=prefer_mp4,
        max_video_frames=max_video_frames,
        hf_dataset_repo=hf_dataset_repo,
        load_images_as_pil=load_images_as_pil,
    )
    for msg in raw_msgs:
        attach = pending_media if (msg["role"] == "user" and pending_media) else None
        out.append(_format_turn_message(msg, attach))
        if attach is not None:
            pending_media = []
    return out


def parse_gemma4_output(raw_text: str) -> tuple[str, str]:
    """Extract `(thinking, strudel_code)` from raw Gemma 4 decoded generation text."""
    text = _TRAILING_SPECIAL_RE.sub("", raw_text or "").strip()

    thinking = ""
    body = text

    m = _GEMMA4_THOUGHT_RE.search(text)
    if m:
        thinking = m.group(1).strip()
        body = m.group(2).strip()
    else:
        m_xml = _XML_THINK_RE.search(text)
        if m_xml:
            thinking = m_xml.group(1).strip()
            body = m_xml.group(2).strip()
        elif "<|channel>thought" in text and "<channel|>" not in text:
            # Truncated inside thinking block -> no complete Strudel code emitted
            thinking = text.split("<|channel>thought", 1)[1].strip()
            body = ""

    body = _TRAILING_SPECIAL_RE.sub("", body).strip()
    m_fence = _CODE_FENCE_RE.match(body)
    if m_fence:
        body = m_fence.group(1).strip()
    elif "```" in body:
        # Extract largest fenced block if assistant added brief prose around code
        blocks = re.findall(r"```(?:javascript|js|strudel)?\s*\n(.*?)\n?```", body, re.DOTALL | re.IGNORECASE)
        if blocks:
            body = max(blocks, key=len).strip()

    return thinking, body


def _find_last_subsequence(seq: list[int], subseq: list[int]) -> int | None:
    if not subseq or len(subseq) > len(seq):
        return None
    n, m = len(seq), len(subseq)
    for i in range(n - m, -1, -1):
        if seq[i : i + m] == subseq:
            return i
    return None


def estimate_row_token_length(row: dict[str, Any], *, max_video_frames: int = 24) -> int:
    """Fast token-length estimate for length-grouped SFT batching (eliminates multimodal padding waste)."""
    chars = 160  # system prompt overhead
    for m in row.get("messages") or []:
        chars += len(str(m.get("content") or "")) + len(str(m.get("thinking") or ""))
    toks = max(64, chars // 3)
    if row.get("images"):
        toks += 280 * len([p for p in row["images"] if p])
    elif row.get("video_frames"):
        n_frames = min(len([p for p in row["video_frames"] if p]), max_video_frames)
        toks += 75 * max(1, n_frames)
    elif row.get("video_path"):
        toks += 75 * max_video_frames
    return toks


def _extract_video_metadata_from_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]] | None:
    """Build exact 1 FPS VideoMetadata dicts whenever messages carry pre-sampled PIL frame lists."""
    metas: list[dict[str, Any]] = []
    for msg in messages:
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if isinstance(part, dict) and part.get("type") == "video" and isinstance(part.get("video"), list):
                n = len(part["video"])
                metas.append(
                    {
                        "fps": 1.0,
                        "total_num_frames": n,
                        "frames_indices": list(range(n)),
                        "duration": float(n),
                    }
                )
    return metas or None


def _collate_aux_tensor(
    encoded: list[dict[str, Any]],
    key: str,
    vals: list[Any],
    bsz: int,
    max_len: int,
) -> Any:
    import torch

    if not all(isinstance(v, torch.Tensor) for v in vals):
        return vals
    if key not in ("token_type_ids", "mm_token_type_ids"):
        return torch.cat(vals, dim=0)
    padded = torch.zeros((bsz, max_len), dtype=vals[0].dtype)
    for i, e in enumerate(encoded):
        t = e.get(key)
        if t is None:
            continue
        vec = t[0] if t.ndim == 2 else t
        length = min(int(vec.shape[0]), max_len)
        padded[i, :length] = vec[:length]
    return padded


class Gemma4MultimodalCollator:
    """Data collator for Gemma 4 12B SFT supporting Text, 4-turn Edits, Image, and Video with strict loss masking.

    Computes cross-entropy loss ONLY on the final assistant turn (`<|channel>thought...<channel|><code><turn|>`),
    strictly masking system prompt, user prompts, visual tokens, padding, and earlier turns (including
    unrefined/buggy Stage 1B `v1_code`).
    """

    def __init__(
        self,
        processor: Any,
        *,
        data_root: Path,
        system_prompt: str,
        max_seq_length: int = 4096,
        prefer_mp4: bool = True,
        max_video_frames: int = 24,
        enable_thinking: bool = True,
        mask_prompt_and_earlier_turns: bool = True,
        hf_dataset_repo: str | None = None,
    ) -> None:
        self.processor = processor
        self.tokenizer = getattr(processor, "tokenizer", processor)
        self.data_root = Path(data_root)
        self.system_prompt = system_prompt
        self.max_seq_length = int(max_seq_length)
        self.prefer_mp4 = bool(prefer_mp4)
        self.max_video_frames = int(max_video_frames)
        self.enable_thinking = bool(enable_thinking)
        self.mask_prompt_and_earlier_turns = bool(mask_prompt_and_earlier_turns)
        self.hf_dataset_repo = hf_dataset_repo

        self.pad_token_id = int(self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0)
        self._model_turn_marker = self.tokenizer.encode("<|turn>model\n", add_special_tokens=False)

        # Gemma 4 special media token IDs (never supervise cross-entropy on visual/audio placeholders)
        self.special_media_token_ids: set[int] = set()
        for tok_str in ("<|image|>", "<|image>", "<image|>", "<|audio|>", "<|audio>", "<audio|>", "<|video|>"):
            tid = self.tokenizer.convert_tokens_to_ids(tok_str)
            if isinstance(tid, int) and tid >= 0 and tid != self.tokenizer.unk_token_id:
                self.special_media_token_ids.add(tid)

    def _encode_single(self, row: dict[str, Any]) -> dict[str, Any]:
        import torch

        messages = example_to_gemma4_messages(
            row,
            data_root=self.data_root,
            system_prompt=self.system_prompt,
            prefer_mp4=self.prefer_mp4,
            max_video_frames=self.max_video_frames,
            include_target_assistant=True,
            hf_dataset_repo=self.hf_dataset_repo,
        )

        chat_kwargs: dict[str, Any] = {
            "tokenize": True,
            "return_dict": True,
            "return_tensors": "pt",
            "add_generation_prompt": False,
            "enable_thinking": self.enable_thinking,
        }
        v_meta = _extract_video_metadata_from_messages(messages)
        if v_meta is not None:
            chat_kwargs["processor_kwargs"] = {"video_metadata": v_meta}
        full = self.processor.apply_chat_template(messages, **chat_kwargs)

        input_ids: torch.Tensor = full["input_ids"][0]
        attention_mask: torch.Tensor = full["attention_mask"][0]
        if input_ids.shape[0] > self.max_seq_length:
            input_ids = input_ids[: self.max_seq_length]
            attention_mask = attention_mask[: self.max_seq_length]

        labels = input_ids.clone()
        if self.mask_prompt_and_earlier_turns:
            prompt_len: int | None = None
            if len(messages) >= 2 and messages[-1]["role"] == "assistant":
                # Fast exact boundary detection: locate the final `<|turn>model\n` marker
                idx = _find_last_subsequence(input_ids.tolist(), self._model_turn_marker)
                if idx is not None:
                    prompt_len = idx + len(self._model_turn_marker)
            if prompt_len is None:
                # Fallback: tokenize prompt prefix directly
                prompt_only = self.processor.apply_chat_template(
                    messages[:-1],
                    tokenize=True,
                    return_dict=True,
                    return_tensors="pt",
                    add_generation_prompt=True,
                    enable_thinking=self.enable_thinking,
                )
                prompt_len = min(int(prompt_only["input_ids"].shape[-1]), int(labels.shape[0]))
            labels[:prompt_len] = -100

        # Mask padding and any multimodal placeholder tokens
        labels[labels == self.pad_token_id] = -100
        for mid in self.special_media_token_ids:
            labels[labels == mid] = -100

        item: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }
        # Preserve every multimodal tensor emitted by Gemma4Processor (pixel_values, image_grid_thw, etc.)
        for k, v in full.items():
            if k not in ("input_ids", "attention_mask"):
                item[k] = v
        return item

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        import torch

        encoded = [self._encode_single(row) for row in features]
        max_len = max(int(e["input_ids"].shape[0]) for e in encoded)
        bsz = len(encoded)

        input_ids = torch.full((bsz, max_len), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
        labels = torch.full((bsz, max_len), -100, dtype=torch.long)

        for i, e in enumerate(encoded):
            L = int(e["input_ids"].shape[0])
            input_ids[i, :L] = e["input_ids"]
            attention_mask[i, :L] = e["attention_mask"]
            labels[i, :L] = e["labels"]

        batch: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

        aux_keys = sorted(
            {k for e in encoded for k in e if k not in ("input_ids", "attention_mask", "labels")}
        )
        for key in aux_keys:
            vals = [e[key] for e in encoded if e.get(key) is not None]
            if vals:
                batch[key] = _collate_aux_tensor(encoded, key, vals, bsz, max_len)

        return batch
