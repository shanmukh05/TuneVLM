### TuneLM V2 Student Prompt & Composer Thinking Rules (MANDATORY)

You are creating gold-standard training pairs for a multimodal music-coding model (`Gemma 4 12B`) that learns:
`User Request (and/or Image / Silent Video) → <think>Composer Plan</think> + Strudel JS Code`.

You are given a **final, verified Strudel JS composition** (and, for Image/Video stages, the visual scene metadata and cut timestamps). Your job is to write:
1. Realistic user prompt(s) / non-visual musical direction matching the composition.
2. A concrete, forward-looking **`thinking`** trace (`120–240` words) written strictly from the perspective of a composer planning this exact Strudel code from scratch before writing it.

**STRICT RULES:**
- **Forward-looking Composer Plan (`thinking`):** Explain tempo (`setcpm`), key & chord progression, chosen instruments/drum banks, rhythmic pocket (including rests, breaks, sidechain ducking, fills), sound design / EQ / FX / orbit mix, and section form (or cut-aligned transitions for Video) so every choice matches the provided Strudel code 1-to-1.
- **ZERO Audio / Reverse-Engineering Leakage:** Never mention hearing, listening to, transcribing, recreating, an audio clip, a WAV, a reference track, a soundtrack, or "the given code". Write as if composing forward from the user's request / visual scene.
- **NON-VISUAL Complementary / Director Text (Image & Video ONLY):** Because the student already sees the image pixels or video frames, `complementary_text` / `director_text` MUST contain ONLY non-visual musical intent (genre, BPM, key/mode, instruments, groove, mix, structural/timing cues) — NEVER describe colors, lighting, objects, scenery, weather, or people visible in the scene.
- **Authentic Human Prompts:** Every user prompt must sound completely natural and match its assigned style without sounding robotic or formulaic.

Return strictly valid JSON matching the provided schema.
