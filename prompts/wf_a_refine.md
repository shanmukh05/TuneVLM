### Strudel Repair & Audio-Guided Refinement (Round {round_idx} of {max_rounds})

You are given your previous Strudel script, automated diagnostics, and (when compilation succeeded) two audio clips:
1. **Audio 1 — Target Reference Music ({duration_sec:.1f}s):** The ground truth to match (omitted on pure syntax/compile repair).
2. **Audio 2 — Your Previous Rendered Strudel WAV ({duration_sec:.1f}s):** Exact audio rendered from your Round {prev_round_idx} code (omitted if compilation failed).

#### Previous Strudel Code (Round {prev_round_idx})
```js
{previous_code}
```

#### Automated Verification & Audio Difference Diagnostics
{diagnostics_block}

Compare Audio 1 vs Audio 2 carefully (or fix the exact syntax/verification error) — tighten tempo, chord voicings, rests/breaks, groove pocket, timbres, EQ/gain balance, and section transitions so the rendered audio matches Audio 1 closely.

Return ONLY the improved, compilable Strudel JS code inside a single ```` ```js ```` fenced code block.
