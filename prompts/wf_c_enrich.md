### Task — Generate Visually-Grounded Cut-Aligned Composer Plan & Director's Musical Text (Video-to-Strudel, {duration_sec:.1f}s)

**Sequential keyframes from the silent video are attached above** — look directly at what happens across the frames!

#### Reference Video Scene Context
{video_metadata_block}

#### Exact `PySceneDetect` Scene-Cut Timestamps (seconds from 0.0s)
```json
{cuts_json}
```

#### Final Verified Strudel Composition (Tempo: ~{bpm:.1f} BPM, `cpm={cpm:.3f}`, Duration: {duration_sec:.1f}s)
```js
{strudel_code}
```

Generate strictly valid JSON with:
1. **`director_text`**: Write a concise, realistic director's brief specifying **ONLY non-visual musical choices & timing cues** matching this score (genre/palette, BPM, instruments, structural cues like *"keep percussion sparse until the {first_cut_sec:.1f}s cut, then bring in full drums and bass"*). **NEVER describe objects, colors, lighting, or scenery already visible in the video inside `director_text`.**
2. **`thinking`** *(130–240 words)*: Write a concrete, visually-grounded, forward-looking composer plan from the perspective of a composer watching the **silent video + cut timestamps**:
   - **First 1–2 sentences (Concrete Visual Read):** Explicitly name what is actually happening in the scene (subjects, setting, lighting/colors, camera motion, pacing, and visual energy — NO generic filler!). Vary your opening sentence naturally, and write as if watching the video directly — NEVER mention internal pipeline terms like `cuts_json`, `keyframes`, `scene cut detector`, or `metadata`.
   - **Honest Cut Math & Musical Plan:** Respect the listed cut timestamps faithfully (if cuts exist, explicitly compute `cps = cpm / 60` and `cut_cycle = round(cut_sec * cps, 2)` for major scene cuts and explain how `arrange()` / `.mask()` / `when()` transitions lock to them; ONLY describe it as an uncut continuous shot if the cut list is empty).
   - Connect the visual energy directly to the exact `setcpm` tempo (~{bpm:.1f} BPM), key/chords, instrumentation, rhythmic pocket, and EQ/FX/orbit mix matching this Strudel script over {duration_sec:.1f}s.
   - Never mention audio, soundtrack, listening, transcribing, a metadata brief, or "the given code".
