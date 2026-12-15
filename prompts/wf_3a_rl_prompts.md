### Task — Slice 3A: Unlabeled GRPO RL Prompt Normalization

Given a raw human music description (`raw_caption`) or media metadata, emit a clean, natural, realistic user prompt requesting a **{duration_sec:.1f}-second** Strudel composition in the assigned style (`{assigned_style}`), without leaking dataset artifacts or describing visible pixels when paired with an image/video.

Raw metadata / caption:
{raw_context}

Return strictly valid JSON matching the provided schema.
