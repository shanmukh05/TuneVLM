### TuneVLM Student Prompt & Visually-Grounded Composer Thinking Rules (MANDATORY)

You are creating gold-standard training pairs for a multimodal music-coding model (`Gemma 4 12B`) that learns:
`User Request (and/or Image / Silent Video) → <think>Composer Plan</think> + Strudel JS Code`.

You are given a **final, verified Strudel JS composition** — and for Image/Video stages, the **actual Image or Video Keyframes**, visual metadata, and exact cut timestamps. Your job is to write:
1. Realistic user prompt(s) / optional non-visual musical direction matching the composition.
2. A concrete, visually-grounded, forward-looking **`thinking`** trace (`130–240` words) written strictly from the perspective of a composer planning this exact Strudel code from scratch before writing it.

**STRICT RULES (KEEP `thinking` AND `complementary_text` SEPARATE!):**
1. **VISUALLY-GROUNDED Composer Plan (`thinking`) — Image & Video Stages:**
   - **MUST open with 1–2 concrete sentences naming what is actually visible in the attached image or video keyframes** (specific subjects, environment, lighting/colors, motion, energy, and cut transitions).
   - **FORBIDDEN generic clichés in `thinking`:** Do NOT open with vague interchangeable filler like *"Contemplating the quiet stillness/solemnity of this scene"* unless the image is genuinely a quiet solemn scene! Every `<thought>` must clearly distinguish a neon arcade from a coral reef, or fireworks from ocean waves.
   - **Visual → Musical Justification:** Explicitly explain how those concrete visual cues motivate the chosen genre, `setcpm` tempo, key & chord progression, verified instruments/drum banks, rhythmic pocket, EQ/FX/orbit mix, and multi-bar `arrange()` (or exact cut-aligned transitions for Video) matching the provided Strudel code 1-to-1.
   - **Honest Scene Cuts (Video):** Read `cuts_json` faithfully — NEVER say *"no hard cuts detected"* when `cuts_json` contains cut timestamps!
2. **ZERO Audio / Reverse-Engineering Leakage in `thinking`:**
   - Never mention hearing, listening to, transcribing, recreating, an audio clip, a WAV, a reference track, a soundtrack, a metadata brief, or "the given code". Write purely forward from what you see and what the user asked.
3. **NON-VISUAL `complementary_text` / `director_text` (User Prompt ONLY — NOT `thinking`!):**
   - Because the student already sees the image pixels or video frames, the optional user prompt (`complementary_text` / `director_text`) MUST contain ONLY non-visual musical intent (genre, BPM, key/mode, instruments, groove, mix, structural/timing cues) — NEVER describe visible objects, colors, lighting, scenery, weather, or people inside `complementary_text` / `director_text`.
4. **Authentic Human Prompts:**
   - Every user prompt must sound completely natural and match its assigned style without sounding robotic or formulaic.

Return strictly valid JSON matching the provided schema.
