---
name: strudel-composer
description: >-
  Compose, verify, and render Strudel live-coding music scripts in TuneVLM from text prompts,
  images, videos, or reference audio using verified Strudel syntax and local Superdough WAV rendering.
---

# TuneVLM Strudel Composer Skill

Use this workflow whenever composing, editing, or debugging Strudel JS music inside TuneVLM.

## 1. Ground Yourself in TuneVLM's Verified Strudel Reference
- Compacted Strudel language & synth reference: `assets/strudel_llms_teacher.txt`
- Verified offline sound/sample catalog: `configs/registry/sounds.yaml`
- Composition & arrangement rules: `prompts/system_transcribe_rules.md`

## 2. Composition Rules (Strict)
- Always start with `setcpm(<BPM>/4)` matching the requested genre/scene (do not default to 110 BPM or D minor).
- Use ONLY verified synths/samples from `configs/registry/sounds.yaml` and valid Strudel syntax from `assets/strudel_llms_teacher.txt`.
- Never use `await`, `fetch`, `samples(...)`, `initHydra`, `hush`, `register`, or browser-only visual widgets.
- Every declared voice variable (`const ... = arrange(...)` / `note(...)` / `s(...)`) MUST be played via `$:` or `stack(...)` — never leave dead unplayed stems.
- Structure full arrangements with musical progression (`arrange(...)`, `.mask(...)`, dynamic filter/gain arcs, bass + chords/harmony + melody + drums/percussion).
- Keep stereo balance and headroom clean (avoid clipping > `-0.1 dBFS` or silence).

## 3. Verify & Render Loop (Required)
After writing a Strudel script to `<out.js>`, ALWAYS verify and render it locally using the TuneVLM Node Superdough verifier/renderer:

```bash
.venv/bin/tunevlm render <out.js> --out <out.wav> --seconds 24
```

Check the JSON output:
- `valid: true`
- `audio_healthy: true`
- `rms_dbfs` between `-32` and `-6` dBFS, `peak_dbfs <= -0.1` dBFS, `silence_ratio < 0.25`
- No `UNUSED_VOICE` or syntax errors.

If verification or audio health fails, inspect the error/metrics, fix the Strudel script, and re-run `.venv/bin/tunevlm render` until clean.
