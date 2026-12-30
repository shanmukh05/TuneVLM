import type { ArrangementSection, StemTrack } from "./types";

const STEM_PALETTE: Array<{ color: string; tint: string }> = [
  { color: "#d49a3a", tint: "rgba(212, 154, 58, 0.08)" },
  { color: "#e05a2b", tint: "rgba(224, 90, 43, 0.08)" },
  { color: "#5fa876", tint: "rgba(95, 168, 118, 0.08)" },
  { color: "#6e9cb3", tint: "rgba(110, 156, 179, 0.08)" },
  { color: "#c7b99b", tint: "rgba(199, 185, 155, 0.08)" },
  { color: "#b879a8", tint: "rgba(184, 121, 168, 0.08)" },
  { color: "#80a8a8", tint: "rgba(128, 168, 168, 0.08)" },
  { color: "#d98468", tint: "rgba(217, 132, 104, 0.08)" },
];

const NOTE_SEMITONES: Record<string, number> = {
  c: 0,
  d: 2,
  e: 4,
  f: 5,
  g: 7,
  a: 9,
  b: 11,
};

function noteTokenToMidi(tok: string): number | null {
  const m = tok.trim().toLowerCase().match(/^([a-g])([#sb]?)(-?\d)$/);
  if (!m) return null;
  let semi = NOTE_SEMITONES[m[1]];
  if (m[2] === "#" || m[2] === "s") semi += 1;
  else if (m[2] === "b") semi -= 1;
  const oct = parseInt(m[3], 10);
  return Math.max(24, Math.min(96, (oct + 1) * 12 + semi));
}

function extractNoteSequence(block: string, isDrum: boolean): number[] {
  if (isDrum) {
    if (/\b(hh|oh|hat|shaker|rd|ride|cr|crash)\b/i.test(block)) {
      return [42, 0, 42, 42, 0, 42, 0, 42, 42, 0, 42, 42, 0, 42, 46, 0];
    }
    if (/\b(sd|snare|cp|clap|rim)\b/i.test(block)) {
      return [0, 0, 0, 0, 38, 0, 0, 0, 0, 0, 0, 0, 38, 0, 0, 0];
    }
    return [36, 0, 0, 0, 0, 0, 36, 0, 36, 0, 0, 0, 0, 0, 36, 0];
  }
  const matches = [...block.matchAll(/\b([a-gA-G][#sb]?\d)\b/g)];
  const midis = matches
    .map((m) => noteTokenToMidi(m[1]))
    .filter((n): n is number => n !== null);
  if (midis.length === 0) {
    return [60, 0, 64, 0, 67, 0, 64, 0, 60, 0, 64, 0, 67, 0, 72, 0];
  }
  const out: number[] = [];
  for (let i = 0; i < 16; i++) {
    out.push(midis[i % midis.length]);
  }
  return out;
}

function cleanCommentLabel(raw: string): string {
  const cleaned = raw
    .replace(/^\/\/[\s\-=*#]*/, "")
    .replace(/^\d+[\.)\s:\-]+/, "")
    .replace(/[\s\-=*]+$/, "")
    .replace(/\([^)]*\)/g, "")
    .replace(/\s+/g, " ")
    .trim();
  if (cleaned.length <= 24) return cleaned;
  const cut = cleaned.slice(0, 24);
  const lastSpace = cut.lastIndexOf(" ");
  return (lastSpace > 10 ? cut.slice(0, lastSpace) : cut).trim();
}

function humanizeIdentifier(name: string): string {
  return name
    .replace(/^gm_/, "")
    .replace(/([a-z])([A-Z])/g, "$1 $2")
    .replace(/[_-]+/g, " ")
    .replace(/\b\w/g, (c) => c.toUpperCase())
    .trim()
    .slice(0, 24);
}

interface ConstDef {
  name: string;
  body: string;
  comment: string;
  lineIdx: number;
}

function getPrecedingComment(lines: string[], lineIdx: number): string {
  for (let j = lineIdx - 1; j >= Math.max(0, lineIdx - 3); j--) {
    const t = lines[j].trim();
    if (!t) continue;
    if (t.startsWith("//")) return cleanCommentLabel(t);
    break;
  }
  return "";
}

function extractBalancedCallArgs(src: string, openParenIdx: number): string[] {
  const args: string[] = [];
  let depth = 0;
  let inStr: string | null = null;
  let escaped = false;
  let start = openParenIdx + 1;

  for (let i = openParenIdx; i < src.length; i++) {
    const ch = src[i];
    if (escaped) {
      escaped = false;
      continue;
    }
    if (inStr) {
      if (ch === "\\") escaped = true;
      else if (ch === inStr) inStr = null;
      continue;
    }
    if (ch === '"' || ch === "'" || ch === "`") {
      inStr = ch;
      continue;
    }
    if (ch === "(" || ch === "[" || ch === "{") {
      depth++;
    } else if (ch === ")" || ch === "]" || ch === "}") {
      depth--;
      if (depth === 0) {
        const tail = src.slice(start, i).trim();
        if (tail) args.push(tail);
        break;
      }
    } else if (ch === "," && depth === 1) {
      const part = src.slice(start, i).trim();
      if (part) args.push(part);
      start = i + 1;
    }
  }
  return args;
}

function collectTopLevelConsts(lines: string[]): Map<string, ConstDef> {
  const starts: Array<{ name: string; lineIdx: number; comment: string }> = [];
  for (let i = 0; i < lines.length; i++) {
    const m = lines[i].match(/^\s*(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=/);
    if (m) {
      starts.push({
        name: m[1],
        lineIdx: i,
        comment: getPrecedingComment(lines, i),
      });
    }
  }
  const map = new Map<string, ConstDef>();
  for (let k = 0; k < starts.length; k++) {
    const cur = starts[k];
    let end = lines.length;
    for (let j = cur.lineIdx + 1; j < lines.length; j++) {
      if (
        /^\s*(?:const|let|var)\s+[A-Za-z_$][\w$]*\s*=/.test(lines[j]) ||
        /^\s*\$:/.test(lines[j]) ||
        /^\s*stack\s*\(/.test(lines[j])
      ) {
        end = j;
        break;
      }
    }
    map.set(cur.name, {
      name: cur.name,
      body: lines.slice(cur.lineIdx, end).join("\n"),
      comment: cur.comment,
      lineIdx: cur.lineIdx,
    });
  }
  return map;
}

function expandReferencedConsts(
  block: string,
  consts: Map<string, ConstDef>,
  visited = new Set<string>(),
): { expanded: string; referencedNames: string[] } {
  let expanded = block;
  const referencedNames: string[] = [];
  const tokens = block.match(/\b[A-Za-z_$][\w$]*\b/g) ?? [];
  for (const tok of tokens) {
    if (visited.has(tok)) continue;
    const def = consts.get(tok);
    if (!def) continue;
    visited.add(tok);
    referencedNames.push(tok);
    const nested = expandReferencedConsts(def.body, consts, visited);
    expanded += "\n" + nested.expanded;
    referencedNames.push(...nested.referencedNames);
  }
  return { expanded, referencedNames };
}

function buildStemFromBlock(
  idx: number,
  rawBlock: string,
  preferredLabel: string,
  consts: Map<string, ConstDef>,
): StemTrack {
  const { expanded, referencedNames } = expandReferencedConsts(rawBlock, consts);

  const soundDot = expanded.match(/\.s\(\s*["'`]([^"'`\s]+)["'`]\s*\)/);
  const soundFn = expanded.match(/\bs\(\s*["'`]([^"'`]+)["'`]\s*\)/);
  const bankMatch = expanded.match(/\.bank\(\s*["'`]([^"'`]+)["'`]\s*\)/);
  const gainMatch = expanded.match(/\.gain\(\s*([\d.]+)\s*\)/);

  const primarySoundToken =
    soundDot?.[1]?.trim() ||
    soundFn?.[1]
      ?.trim()
      .split(/[\s,\[\]~*:@/()]+/)
      .find((t) => /^[a-zA-Z][\w-]*$/.test(t)) ||
    "";

  const isDrum =
    Boolean(bankMatch) ||
    /\b(bd|sd|hh|oh|cp|cr|rd|rim|perc|kick|snare|hat|hats|ride|crash|shaker|cowbell|cb|drum|808|909|linndrum|tr808|tr909)\b/i.test(
      `${primarySoundToken} ${preferredLabel} ${referencedNames.join(" ")}`,
    );

  // Choose the cleanest human-readable voice name
  let label = preferredLabel;
  if (!label) {
    const meaningfulRef = referencedNames.find(
      (n) => !/^(silence|bar\d+|b\d+|p\d+|pat\d*)$/i.test(n),
    );
    if (meaningfulRef) {
      const defComment = consts.get(meaningfulRef)?.comment;
      label = defComment || humanizeIdentifier(meaningfulRef);
    } else if (primarySoundToken) {
      label = humanizeIdentifier(primarySoundToken);
    } else if (bankMatch) {
      label = humanizeIdentifier(bankMatch[1]);
    } else {
      label = `Voice ${idx + 1}`;
    }
  }

  // Build readable sound descriptor
  const soundLabel = bankMatch
    ? primarySoundToken
      ? `${bankMatch[1]} · ${primarySoundToken}`
      : bankMatch[1]
    : primarySoundToken || "synth";

  const palette = STEM_PALETTE[idx % STEM_PALETTE.length];
  const gainVal = gainMatch ? parseFloat(gainMatch[1]) : 0.72;
  const waveType: OscillatorType = /saw|brass|string|pad|lead|violin/i.test(
    `${soundLabel} ${label}`,
  )
    ? "sawtooth"
    : /square|chip|pulse|guitar|gtr/i.test(`${soundLabel} ${label}`)
      ? "square"
      : /bass|sub|piano|epiano|rhodes|bell|celesta|cello|harp|timpani/i.test(
            `${soundLabel} ${label}`,
          )
        ? "triangle"
        : "sine";

  return {
    id: `stem_${idx + 1}_${label.toLowerCase().replace(/[^a-z0-9]+/g, "_").slice(0, 18)}`,
    name: label.slice(0, 24),
    sound: soundLabel.slice(0, 26),
    color: palette.color,
    tint: palette.tint,
    gain: Number.isFinite(gainVal) ? Math.max(0.15, Math.min(1, gainVal)) : 0.72,
    muted: false,
    solo: false,
    notes: extractNoteSequence(expanded, isDrum),
    waveType,
    density: isDrum ? 0.8 : 0.65,
    isDrum,
  };
}

export interface ParsedStrudelMeta {
  bpm: number | null;
  lpf: number | null;
  room: number | null;
  stems: StemTrack[];
  sections: ArrangementSection[];
  stemFallback: boolean;
}

/**
 * Extracts 3–5 musical arrangement sections (with exact startPct/endPct) from
 * any Strudel script by analyzing `arrange()` voice entrances, silence gaps,
 * multi-bar blocks, and harmonic root shifts. Falls back to clean 4-bar phrases.
 */
export function extractArrangementSections(code: string): ArrangementSection[] {
  interface Seg {
    start: number;
    end: number;
    silent: boolean;
    root: string;
    hasImpact: boolean;
  }

  const tracks: Seg[][] = [];
  const arrangeRe = /\barrange\s*\(/g;
  let m: RegExpExecArray | null;
  while ((m = arrangeRe.exec(code)) !== null) {
    const openIdx = code.indexOf("(", m.index);
    const args = extractBalancedCallArgs(code, openIdx);
    const segs: Seg[] = [];
    let cursor = 0;
    for (const arg of args) {
      const cleaned = arg.replace(/\/\/[^\n]*/g, "").trim();
      const tup = cleaned.match(/^\[\s*([\d.]+)\s*,([\s\S]+)\]$/);
      if (!tup) continue;
      const dur = parseFloat(tup[1]);
      if (!Number.isFinite(dur) || dur <= 0) continue;
      const expr = tup[2].trim();
      const silent = /^silence\b/i.test(expr);
      const noteMatch = expr.match(/\b([a-gA-G][#sb]?)\d\b/);
      const root = noteMatch ? noteMatch[1].toLowerCase() : "";
      const hasImpact = /\b(cr|crash|orchestra_hit|timpani)\b/i.test(expr);
      segs.push({
        start: cursor,
        end: cursor + dur,
        silent,
        root,
        hasImpact,
      });
      cursor += dur;
    }
    if (segs.length > 0 && cursor > 1) {
      tracks.push(segs);
    }
  }

  const totalCycles =
    tracks.length > 0
      ? Math.max(...tracks.map((t) => t[t.length - 1].end))
      : 16;

  // Score candidate structural boundary cycles across all arrange() voices
  const boundaryScore = new Map<number, number>();
  const addScore = (cyc: number, w: number) => {
    const k = Math.round(cyc * 4) / 4;
    if (k <= 0.25 || k >= totalCycles - 0.25) return;
    boundaryScore.set(k, (boundaryScore.get(k) ?? 0) + w);
  };

  for (const segs of tracks) {
    for (let i = 1; i < segs.length; i++) {
      const prev = segs[i - 1];
      const cur = segs[i];
      if (prev.silent !== cur.silent) addScore(cur.start, 4);
      if (cur.hasImpact && !prev.hasImpact) addScore(cur.start, 3.5);
      if (cur.end - cur.start >= 3 || prev.end - prev.start >= 3) addScore(cur.start, 2.5);
      if (prev.root && cur.root && prev.root !== cur.root) addScore(cur.start, 1.5);
    }
  }

  // Greedily select up to 3 strongest well-spaced internal boundaries (yielding 4 sections)
  const minGap = Math.max(1.5, totalCycles * 0.14);
  const picked: number[] = [];
  const ranked = [...boundaryScore.entries()].sort((a, b) => b[1] - a[1]);
  for (const [cyc] of ranked) {
    if (picked.length >= 3) break;
    if (
      cyc >= totalCycles * 0.08 &&
      cyc <= totalCycles * 0.94 &&
      picked.every((p) => Math.abs(p - cyc) >= minGap)
    ) {
      picked.push(cyc);
    }
  }

  // Fallback to even 4-part phrasing if few structural boundaries were detected
  if (picked.length < 2) {
    picked.length = 0;
    const parts = totalCycles >= 12 ? 4 : 3;
    for (let i = 1; i < parts; i++) {
      picked.push(Math.round((totalCycles * i) / parts));
    }
  }

  picked.sort((a, b) => a - b);
  const edges = [0, ...picked, totalCycles];

  const defaultNames =
    edges.length - 1 === 3
      ? ["Intro", "Main Groove", "Resolution"]
      : ["Intro", "Main Groove", "Development", "Outro"];

  return edges.slice(0, -1).map((startC, idx) => {
    const endC = edges[idx + 1];
    const startPct = Number(((startC / totalCycles) * 100).toFixed(1));
    const endPct = Number(((endC / totalCycles) * 100).toFixed(1));

    // Count active non-silent voices in this span
    const mid = (startC + endC) / 2;
    let activeVoices = 0;
    for (const segs of tracks) {
      const hit = segs.find((s) => mid >= s.start && mid < s.end);
      if (hit && !hit.silent) activeVoices++;
    }

    const b1 = Math.max(1, Math.floor(startC) + 1);
    const b2 = Math.max(b1, Math.ceil(endC));
    const barsLabel =
      idx === 0 && startC === 0 && endC < 2
        ? "Pickup / Bar 1"
        : b1 === b2
          ? `Bar ${b1}`
          : `Bars ${b1}–${b2}`;

    const isQuietOutro =
      idx === edges.length - 2 && tracks.length > 0 && activeVoices <= Math.max(1, Math.floor(tracks.length * 0.35));

    const name = isQuietOutro
      ? "Outro / Decay"
      : defaultNames[idx] ?? `Section ${idx + 1}`;

    const desc =
      tracks.length > 0
        ? activeVoices === 0
          ? "Decay into silence"
          : `${activeVoices} of ${tracks.length} layers active`
        : `${barsLabel} musical phrase`;

    return { name, bars: barsLabel, startPct, endPct, desc };
  });
}

export function parseStrudelCode(code: string): ParsedStrudelMeta {
  let bpm: number | null = null;
  const cpmDiv = code.match(/setcpm\(\s*([\d.]+)\s*\/\s*([\d.]+)\s*\)/);
  if (cpmDiv) {
    const num = parseFloat(cpmDiv[1]);
    const den = parseFloat(cpmDiv[2]);
    if (Number.isFinite(num) && Number.isFinite(den) && den > 0) {
      bpm = Math.round((num / den) * 4);
    }
  } else {
    const cpmRaw = code.match(/setcpm\(\s*([\d.]+)\s*\)/);
    if (cpmRaw) {
      const val = parseFloat(cpmRaw[1]);
      if (Number.isFinite(val)) bpm = Math.round(val > 50 ? val : val * 4);
    } else {
      const cpsRaw = code.match(/setcps\(\s*([\d.]+)\s*\)/);
      if (cpsRaw) {
        const val = parseFloat(cpsRaw[1]);
        if (Number.isFinite(val)) bpm = Math.round(val * 60 * 4);
      }
    }
  }
  if (bpm !== null) {
    bpm = Math.max(45, Math.min(200, bpm));
  }

  const lpfMatch = code.match(/\.lpf\(\s*(\d+(?:\.\d+)?)\s*\)/);
  const lpf = lpfMatch
    ? Math.max(400, Math.min(8000, Math.round(parseFloat(lpfMatch[1]))))
    : null;

  const roomMatch = code.match(/\.room\(\s*([\d.]+)\s*\)/);
  const room = roomMatch
    ? Math.max(0, Math.min(0.95, parseFloat(roomMatch[1])))
    : null;

  const lines = code.split("\n");
  const consts = collectTopLevelConsts(lines);
  const stems: StemTrack[] = [];

  // Strategy 1: Top-level `$:` voice declarations (expanding `$: stack(...)` if present)
  const dollarStarts: Array<{ lineIdx: number; comment: string }> = [];
  for (let i = 0; i < lines.length; i++) {
    if (/^\s*\$:/.test(lines[i])) {
      dollarStarts.push({ lineIdx: i, comment: getPrecedingComment(lines, i) });
    }
  }

  if (dollarStarts.length > 0) {
    for (let k = 0; k < dollarStarts.length && stems.length < 10; k++) {
      const start = dollarStarts[k].lineIdx;
      const nextDollar =
        k + 1 < dollarStarts.length ? dollarStarts[k + 1].lineIdx : lines.length;
      // Stop the `$:` block before the next top-level `const`/`let`/`var` declaration
      let end = nextDollar;
      for (let j = start + 1; j < nextDollar; j++) {
        if (/^\s*(?:const|let|var)\s+[A-Za-z_$][\w$]*\s*=/.test(lines[j])) {
          end = j;
          break;
        }
      }
      const block = lines.slice(start, end).join("\n");

      // If this single `$:` wraps a top-level `stack(...)`, unwrap each voice inside stack()
      const stackMatch = block.match(/^\s*\$:\s*stack\s*\(/);
      if (stackMatch && dollarStarts.length === 1) {
        const openIdx = block.indexOf("(", stackMatch.index ?? 0);
        const args = extractBalancedCallArgs(block, openIdx);
        for (const arg of args) {
          if (stems.length >= 10) break;
          const cleanArg = arg.replace(/\/\/[^\n]*/g, "").trim();
          if (!cleanArg) continue;
          const exactConst = consts.get(cleanArg);
          const label = exactConst
            ? exactConst.comment || humanizeIdentifier(exactConst.name)
            : "";
          stems.push(
            buildStemFromBlock(
              stems.length,
              exactConst ? exactConst.body : cleanArg,
              label,
              consts,
            ),
          );
        }
        continue;
      }

      // Derive clean label: prefer immediate comment, or the referenced const's section comment
      // (unless that section comment is a multi-voice group header like "Kick & Ride")
      let label = dollarStarts[k].comment;
      const inlineRefs = block.match(/\b[A-Za-z_$][\w$]*\b/g) ?? [];
      const specificConst = inlineRefs.find(
        (tok) => consts.has(tok) && !/^(silence|bar\d+|b\d+)$/i.test(tok),
      );
      if (!label && specificConst) {
        const def = consts.get(specificConst)!;
        const isGroupComment = !def.comment || /[&+,]/.test(def.comment);
        label = !isGroupComment
          ? def.comment
          : humanizeIdentifier(specificConst);
      } else if (label && /[&+]/.test(label) && specificConst) {
        label = humanizeIdentifier(specificConst);
      }

      stems.push(buildStemFromBlock(stems.length, block, label, consts));
    }
  }

  // Strategy 2: Top-level `stack(...)` statement (common in Strudel without `$:`)
  if (stems.length === 0) {
    let stackLineIdx = -1;
    for (let i = lines.length - 1; i >= 0; i--) {
      if (/^\s*(?:return\s+)?stack\s*\(/.test(lines[i])) {
        stackLineIdx = i;
        break;
      }
    }
    if (stackLineIdx >= 0) {
      const tailSrc = lines.slice(stackLineIdx).join("\n");
      const openIdx = tailSrc.indexOf("(");
      const args = extractBalancedCallArgs(tailSrc, openIdx);
      for (const arg of args) {
        if (stems.length >= 10) break;
        const cleanArg = arg.replace(/\/\/[^\n]*/g, "").trim();
        if (!cleanArg) continue;
        // Handle simple identifier (`bass`) or method-chained identifier (`bass.gain(0.8)`)
        const idMatch = cleanArg.match(/^([A-Za-z_$][\w$]*)(?:\.|$)/);
        const def = idMatch ? consts.get(idMatch[1]) : undefined;
        // If multiple voices share a group comment like "Drums (Kick, Snare, Hi-Hats)", prefer identifier name
        let label = "";
        if (def) {
          label =
            def.comment && !/,|&|drums/i.test(def.comment)
              ? def.comment
              : humanizeIdentifier(def.name);
        }
        stems.push(
          buildStemFromBlock(
            stems.length,
            def ? `${def.body}\n${cleanArg}` : cleanArg,
            label,
            consts,
          ),
        );
      }
    }
  }

  // Strategy 3: Top-level `const` bindings that directly define playable voices (`.s()` or `.bank()`)
  if (stems.length === 0) {
    for (const def of consts.values()) {
      if (stems.length >= 8) break;
      if (/\.s\s*\(|\.bank\s*\(/.test(def.body)) {
        const label =
          def.comment && !/,|&/.test(def.comment)
            ? def.comment
            : humanizeIdentifier(def.name);
        stems.push(buildStemFromBlock(stems.length, def.body, label, consts));
      }
    }
  }

  const sections = extractArrangementSections(code);

  // Clean failure-case fallback: always return at least 1 valid Master Track stem
  if (stems.length === 0) {
    return {
      bpm,
      lpf,
      room,
      sections,
      stemFallback: true,
      stems: [
        buildStemFromBlock(0, code, "Master Mix", consts),
      ],
    };
  }

  return { bpm, lpf, room, stems, sections, stemFallback: false };
}

export function buildStrudelCcUrl(code: string): string {
  try {
    const bytes = new TextEncoder().encode(code);
    let bin = "";
    for (const b of bytes) bin += String.fromCharCode(b);
    return `https://strudel.cc/#${encodeURIComponent(btoa(bin))}`;
  } catch {
    return "https://strudel.cc/";
  }
}
