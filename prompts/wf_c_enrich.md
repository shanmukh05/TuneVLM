### Task — Generate Director's Musical Text & Cut-Aligned Composer Plan (Video-to-Strudel, {duration_sec:.1f}s)

#### Target Silent Video Scene Context (What the Student Model Watches)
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
1. **`director_text`**: Write a concise, realistic director's brief specifying **ONLY non-visual musical choices & timing cues** matching this score (genre/palette, BPM, instruments, structural cues like *"keep percussion sparse until the {first_cut_sec:.1f}s cut, then bring in full drums and bass"*). **NEVER describe objects, colors, lighting, or scenery already visible in the video.**
2. **`thinking`** *(120–240 words)*: Write a concrete, forward-looking composer plan strictly from the perspective of a composer scoring the **silent video + cut timestamps**:
   - Explicitly compute `cps = cpm / 60` and `cut_cycle = round(cut_sec * cps, 2)` for every major scene cut, explaining how section transitions, `.mask()` / `when()` / `arrange()` boundaries lock to the edit rhythm, plus exact key/chords, instrumentation, rhythmic pocket, and EQ/FX/orbit mix matching this Strudel script over {duration_sec:.1f}s.
   - Never mention audio, soundtrack, listening, transcribing, a metadata brief, or "the given code".
