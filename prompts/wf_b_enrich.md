### Task — Generate Complementary Musical Text & Forward Composer Plan (Image-to-Strudel, {duration_sec:.1f}s)

#### Target Image Scene Context (What the Student Model Sees in Pixels)
{image_metadata_block}

#### Final Verified Strudel Composition (Tempo: ~{bpm:.1f} BPM, Duration: {duration_sec:.1f}s)
```js
{strudel_code}
```

Generate strictly valid JSON with:
1. **`complementary_text`**: Write a **{complementary_style}** user instruction specifying **ONLY non-visual musical choices** matching this composition (genre/subgenre, BPM, key/mode, instrument/drum palette, bass/groove style, mix texture, or structural/negative constraints).
   - **STRICTLY FORBIDDEN in `complementary_text`:** describing colors, lighting, objects, weather, people, or scenery already visible in the image pixels!
   - Style guide for `{complementary_style}`:
     - `casual_nudge`: Short, natural 1-sentence musical nudge.
     - `producer_spec`: Concrete producer brief with BPM, key/scale, drum bank or instrument choices, and mix vibe.
     - `strict_constraint`: Structural or negative constraints (e.g., *"keep drums sparse for the first 4 bars, then lift at bar 5; keep the high end warm and filtered"*).
2. **`thinking`** *(120–240 words)*: Write a concrete, forward-looking composer plan strictly from the perspective of a composer looking ONLY at the **Image** (its mood, setting, pacing, and atmosphere) plus optional non-visual direction, explaining why you choose this exact `setcpm` tempo, key & chord progression, instruments/drum banks, rhythmic pocket, EQ/reverb/orbit mix, and bar-by-bar arrangement over {duration_sec:.1f}s. Never mention audio, listening, transcribing, a metadata brief, or "the given code".
