### Task — Generate Visually-Grounded Composer Plan & Non-Visual Musical Direction (Image-to-Strudel, {duration_sec:.1f}s)

The **target photograph is attached above** — look directly at its pixels!

#### Reference Scene Context
{image_metadata_block}

#### Final Verified Strudel Composition (Tempo: ~{bpm:.1f} BPM, Duration: {duration_sec:.1f}s)
```js
{strudel_code}
```

Generate strictly valid JSON with:
1. **`complementary_text`**: Write a **{complementary_style}** optional user instruction specifying **ONLY non-visual musical choices** matching this composition (genre/subgenre, BPM, key/mode, instrument/drum palette, bass/groove style, mix texture, or structural/negative constraints).
   - **STRICTLY FORBIDDEN in `complementary_text`:** describing colors, lighting, objects, weather, people, or scenery already visible in the image pixels!
   - Style guide for `{complementary_style}`:
     - `casual_nudge`: Short, natural 1-sentence musical nudge.
     - `producer_spec`: Concrete producer brief with BPM, key/scale, drum bank or instrument choices, and mix vibe.
     - `strict_constraint`: Structural or negative constraints (e.g., *"keep drums sparse for the first 4 bars, then lift at bar 5; keep the high end warm and filtered"*).
2. **`thinking`** *(130–240 words)*: Write a concrete, visually-grounded, forward-looking composer plan from the perspective of a composer looking directly at the **attached photograph**:
   - **First 1–2 sentences (Concrete Visual Read):** Explicitly name what you actually see in the photo (subjects, setting, lighting/colors, mood/energy — NO generic filler like *"Contemplating the quiet stillness of the scene"*!). Vary your opening sentence naturally (do NOT always start with *"The photograph displays..."*).
   - **Visual → Musical Plan:** Explain how those concrete visual cues justify this exact genre, `setcpm` tempo (~{bpm:.1f} BPM), key & chord progression, instruments/drum banks, rhythmic pocket, EQ/reverb/orbit mix, and bar-by-bar arrangement over {duration_sec:.1f}s matching the Strudel code 1-to-1.
   - Never mention audio, listening, transcribing, a metadata brief, or "the given code".
