### Task — Slice 1B: Multi-Turn Strudel Edit & Self-Repair Pair

You are given two Strudel scripts:
- **`v1_code` (Starting / Draft / Broken Code):**
```js
{v1_code}
```
- **`v2_code` (Target Verified Improved Code):**
```js
{v2_code}
```

- **Edit Category:** `{edit_category}`
- **Runtime / Verifier Error on `v1_code` (if any):** `{v1_error}`
- **Measured Change Summary:** `{diff_summary}`

#### Your Job
1. **`user_edit_request`**: Write a natural, realistic follow-up message a live-coder or music creator would send in turn 2 to go from `v1_code` to `v2_code`:
   - If `v1_error` is non-empty (syntax/runtime/sound-catalog repair), write a natural debugging request pasting or mentioning the error (vary tone: terse, casual, or detailed).
   - If `v1_code` compiles but was musically degraded (flat dynamics, harsh filter, wrong tempo, missing bass/drums, no arrangement build/drop), write a natural producer/listener critique requesting the exact improvement that `v2_code` delivers (never reveal that `v2_code` already exists).
2. **`thinking`**: Write a concise 2–3 sentence composer/engineer diff trace diagnosing what changes between `v1_code` and `v2_code` to solve the user's request cleanly. **Zero mention of audio files, datasets, mutations, or ground-truth targets.**

*(Do NOT repeat `v2_code` — the pipeline automatically pairs your `user_edit_request` and `thinking` with the already-verified `v2_code` verbatim.)*

Return strictly valid JSON matching the provided schema.
