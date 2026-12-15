### Task — Generate Student Prompts & Forward Composer Plan (Text-to-Strudel, {duration_sec:.1f}s)

#### Final Verified Strudel Composition (Tempo: ~{bpm:.1f} BPM, Duration: {duration_sec:.1f}s)
```js
{strudel_code}
```

Generate strictly valid JSON with:
1. **`prompts`**: Exactly **{num_prompts} distinct, realistic user prompts** requesting a piece like this composition, matching these exact assigned persona styles:
{assigned_styles_block}

### Style Definitions (Follow Precisely)
- `simple_short`: 4–14 words, plain everyday language, no music-theory jargon.
- `casual_conversational`: Informal human chat tone, relaxed phrasing, natural contractions.
- `vibe_poetic`: Atmospheric, cinematic, emotional imagery without mentioning BPM, scales, or synth parameters.
- `detailed_producer`: Technical producer specification citing exact BPM, key/mode, specific instruments/drum banks, harmonic color, and mix/FX details.
- `very_specific_constraint`: Explicit structural & negative rules (e.g., exact bar timings for drops/breakdowns, *"hold the kick out for the first 4 bars"*, *"keep the low end dry"*, *"target ~{duration_sec:.0f} seconds"*).
- `verbose_narrative`: Rich multi-sentence brief describing the full musical arc from opening bars through groove, build, climax, and resolution.

2. **`thinking`** *(120–240 words)*: Write a crisp, concrete forward-looking composer plan explaining how to design this exact Strudel script from scratch (tempo `setcpm`, key/chord progression, instrument & drum-bank palette, rhythmic pocket / rests / ducking / fills, EQ/FX/orbit mix balance, and section architecture over {duration_sec:.1f}s). Never mention "the given code", audio, listening, or transcribing.
