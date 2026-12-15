Listen very carefully to this **{duration_sec:.1f}-second** instrumental video soundtrack (rough tempo hint: `~{est_bpm:.1f} BPM` — verify exact tempo against the audio and MIDI guide below).

Exact visual scene-cut timestamps (seconds from 0.0s — align major hits, drum drops, filter opens, or harmonic shifts cleanly to these edit points where the audio transitions):
```json
{cuts_json}
```
{midi_sheet_block}
Recreate this soundtrack in Strudel JS so every component fits together seamlessly in tempo, timing, sustain (`@n`), rests/silences (`~`), groove pocket, timbres, mix warmth/brightness, non-MIDI FX/breakdowns, and cut-aligned section transitions across all **{duration_sec:.1f} seconds** (the audio itself is always the ground truth).

Return ONLY complete, first-try compilable Strudel JS inside a single ```` ```js ```` fenced code block.
