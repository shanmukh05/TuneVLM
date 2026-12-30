/**
 * Evaluate a Strudel script once, split events into real musical stems,
 * render Full Mix + every stem WAV in parallel via verifier/render.mjs,
 * and compute exact TuneLM-style min/max waveform peaks directly from the WAV PCM.
 *
 * Usage:
 *   node verifier/render-stems.mjs <outDir> <assetCacheDir> < stdin(JSON: { code, seconds? })
 */
import { execFile } from 'node:child_process';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const __dir = dirname(fileURLToPath(import.meta.url));
const RUNTIME_SCRIPT = join(__dir, 'runtime.mjs');
const RENDER_SCRIPT = join(__dir, 'render.mjs');
const WAVE_BUCKETS = 480;
const DRUM_RE = /^(?:bd|sd|rim|cp|hh|oh|cr|rd|ht|mt|lt|sh|cb|tb|brk|perc|misc|fx|tom|clap|snare|kick|hat)$/;

function titleCase(name) {
  const clean = String(name || '')
    .replace(/^gm_/, '')
    .replace(/([a-z])([A-Z])/g, '$1 $2')
    .replace(/[_-]+/g, ' ')
    .trim();
  return clean ? clean.charAt(0).toUpperCase() + clean.slice(1) : 'Voice';
}

function cleanStderrError(stderr, stdout, fallback) {
  const noise = [
    /cannot use window: not in browser\?/i,
    /@strudel\/core was loaded more than once/i,
    /multiple versions of strudel installed/i,
    /npm ls @strudel\/core/i,
    /🌀 @strudel\/core loaded/i,
  ];
  // 1. If stdout contains a structured JSON error from runtime.mjs, prefer it
  const outLines = String(stdout || '').split('\n').map((l) => l.trim()).filter(Boolean);
  for (let i = outLines.length - 1; i >= 0; i--) {
    if (outLines[i].startsWith('{')) {
      try {
        const parsed = JSON.parse(outLines[i]);
        if (parsed?.error) return String(parsed.error).slice(0, 300);
      } catch {}
    }
  }
  // 2. Otherwise take the last meaningful non-noise stderr line
  const errLines = String(stderr || '')
    .split('\n')
    .map((l) => l.trim())
    .filter((l) => l && !noise.some((re) => re.test(l)));
  if (errLines.length > 0) {
    return errLines.slice(-2).join(' — ').slice(0, 300);
  }
  return String(fallback || 'Strudel render failed').slice(0, 300);
}

function runChild(scriptPath, args, stdinStr, timeoutMs = 45000) {
  return new Promise((resolve, reject) => {
    const child = execFile(
      process.execPath,
      [scriptPath, ...args],
      { cwd: dirname(__dir), timeout: timeoutMs, maxBuffer: 32 * 1024 * 1024 },
      (err, stdout, stderr) => {
        if (err) {
          reject(new Error(cleanStderrError(stderr, stdout, err.message)));
          return;
        }
        resolve({ stdout, stderr });
      },
    );
    child.stdin.write(stdinStr);
    child.stdin.end();
  });
}

function parseLastJson(stdout) {
  const lines = stdout.split('\n').map((l) => l.trim()).filter(Boolean);
  for (let i = lines.length - 1; i >= 0; i--) {
    if (lines[i].startsWith('{')) return JSON.parse(lines[i]);
  }
  throw new Error(`No JSON in output: ${stdout.slice(-200)}`);
}

function groupEventsIntoStems(events) {
  const onsets = events.filter((e) => e.onset && (e.value?.gain ?? 1) > 0);
  const groups = new Map();
  for (const ev of onsets) {
    const bank = ev.value.bank ? String(ev.value.bank) : '';
    const rawS = String(ev.value.s ?? 'triangle');
    const tail = rawS.split('_').at(-1) || rawS;
    const isDrum = Boolean(bank) || DRUM_RE.test(tail);
    let key;
    let name;
    let sound;
    if (isDrum) {
      const drumLabelMap = {
        bd: 'Kick',
        sd: 'Snare',
        cp: 'Clap',
        rim: 'Rimshot',
        hh: 'Hi-Hat',
        oh: 'Open Hat',
        rd: 'Ride',
        cr: 'Crash',
        sh: 'Shaker',
        cb: 'Cowbell',
        ht: 'High Tom',
        mt: 'Mid Tom',
        lt: 'Low Tom',
        perc: 'Percussion',
      };
      const piece = drumLabelMap[tail] || titleCase(tail);
      key = `drum::${bank}::${tail}`;
      name = bank ? `${piece} (${bank})` : piece;
      sound = bank ? `${bank}_${tail}` : rawS;
    } else {
      key = `inst::${rawS}`;
      name = titleCase(rawS);
      sound = rawS;
    }
    if (!groups.has(key)) {
      groups.set(key, { key, name, sound, isDrum, events: [] });
    }
    groups.get(key).events.push(ev);
  }

  let list = [...groups.values()];
  if (list.length > 6) {
    const merged = new Map();
    for (const g of list) {
      if (!g.isDrum) {
        merged.set(g.key, g);
      } else {
        const bankPrefix = g.sound.includes('_') ? g.sound.split('_')[0] : 'Drums';
        const mk = `drums::${bankPrefix}`;
        if (!merged.has(mk)) {
          merged.set(mk, {
            key: mk,
            name: bankPrefix === 'Drums' ? 'Drums' : `${bankPrefix} Drums`,
            sound: bankPrefix,
            isDrum: true,
            events: [],
          });
        }
        merged.get(mk).events.push(...g.events);
      }
    }
    list = [...merged.values()];
  }
  return list.slice(0, 10);
}

function extractPeaksFromWav(wavBuf) {
  // Standard 44-byte stereo 16-bit PCM WAV produced by verifier/render.mjs
  const dataOffset = 44;
  const totalBytes = Math.max(0, wavBuf.length - dataOffset);
  const frames = Math.floor(totalBytes / 4);
  if (frames === 0) return new Array(WAVE_BUCKETS * 2).fill(0);

  const mins = new Array(WAVE_BUCKETS);
  const maxs = new Array(WAVE_BUCKETS);
  let peak = 0;

  for (let b = 0; b < WAVE_BUCKETS; b++) {
    const from = Math.floor((b * frames) / WAVE_BUCKETS);
    const to = Math.min(frames, Math.ceil(((b + 1) * frames) / WAVE_BUCKETS));
    let mn = 0;
    let mx = 0;
    // Stride if bucket is wide for fast extraction (<5ms)
    const stride = Math.max(1, Math.floor((to - from) / 256));
    for (let f = from; f < to; f += stride) {
      const off = dataOffset + f * 4;
      const l = wavBuf.readInt16LE(off) / 32768;
      const r = wavBuf.readInt16LE(off + 2) / 32768;
      if (l < mn) mn = l;
      if (r < mn) mn = r;
      if (l > mx) mx = l;
      if (r > mx) mx = r;
    }
    mins[b] = mn;
    maxs[b] = mx;
    peak = Math.max(peak, -mn, mx);
  }

  const norm = Math.max(peak, 0.001);
  const peaks = new Array(WAVE_BUCKETS * 2);
  for (let b = 0; b < WAVE_BUCKETS; b++) {
    peaks[b * 2] = Math.round((mins[b] / norm) * 100);
    peaks[b * 2 + 1] = Math.round((maxs[b] / norm) * 100);
  }
  return peaks;
}

async function renderOne(events, cpm, seconds, outPath, assetCache) {
  const payload = JSON.stringify({ cpm, seconds, events });
  const { stdout } = await runChild(RENDER_SCRIPT, [outPath, assetCache], payload, 40000);
  const stats = parseLastJson(stdout);
  const wavBuf = await readFile(outPath);
  const peaks = extractPeaksFromWav(wavBuf);
  return { stats, peaks };
}

async function mapWithConcurrency(items, limit, worker) {
  const results = new Array(items.length);
  let nextIdx = 0;
  async function runWorker() {
    while (true) {
      const i = nextIdx++;
      if (i >= items.length) return;
      results[i] = await worker(items[i], i);
    }
  }
  await Promise.all(
    Array.from({ length: Math.min(limit, items.length) }, () => runWorker()),
  );
  return results;
}

async function readStdin() {
  const chunks = [];
  for await (const chunk of process.stdin) chunks.push(chunk);
  return Buffer.concat(chunks).toString('utf8');
}

async function main() {
  const [outDir, assetCache] = process.argv.slice(2);
  const input = JSON.parse(await readStdin());
  const code = String(input.code || '').trim();
  if (!code) throw new Error('Empty Strudel code');

  await mkdir(outDir, { recursive: true });
  await mkdir(assetCache, { recursive: true });

  // 1. Verify & query events via battle-tested verifier/runtime.mjs
  const verifyRes = await runChild(
    RUNTIME_SCRIPT,
    [],
    JSON.stringify({
      schema_version: 2,
      operation: 'verify',
      request_id: 'stems',
      code,
      cycles: 24,
      max_events: 28000,
    }),
    20000,
  );
  const verified = parseLastJson(verifyRes.stdout);
  if (!verified.valid || !verified.events?.length || !verified.cpm) {
    throw new Error(verified.error || 'Strudel verification failed');
  }

  const cpm = Number(verified.cpm);
  const cycles = Number(verified.cycles || 16);
  const songSec = (cycles * 60) / cpm;
  const maxSec = Number.isFinite(Number(input.seconds)) ? Math.min(35, Math.max(8, Number(input.seconds))) : 28;
  const seconds = Number(Math.min(maxSec, Math.max(8, songSec)).toFixed(2));
  const stemGroups = groupEventsIntoStems(verified.events);

  // 2. Render Full Mix first so all remote assets populate assetCache cleanly (no race on first fetch)
  const mixPath = join(outDir, 'mix.wav');
  const mixRes = await renderOne(verified.events, cpm, seconds, mixPath, assetCache);

  // 3. Render isolated stems with bounded concurrency (3 workers) to avoid CPU thrashing
  const stemsOut = await mapWithConcurrency(
    stemGroups,
    3,
    async (g, i) => {
      const fileName = `stem_${i}.wav`;
      const stemPath = join(outDir, fileName);
      try {
        const res = await renderOne(g.events, cpm, seconds, stemPath, assetCache);
        return {
          id: `stem_${i}`,
          name: g.name,
          sound: g.sound,
          isDrum: g.isDrum,
          file: fileName,
          peaks: res.peaks,
        };
      } catch {
        return {
          id: `stem_${i}`,
          name: g.name,
          sound: g.sound,
          isDrum: g.isDrum,
          file: null,
          peaks: new Array(WAVE_BUCKETS * 2).fill(0),
        };
      }
    },
  );

  const manifest = {
    ok: true,
    cpm: Number(cpm.toFixed(2)),
    bpm: Math.round(cpm * 4),
    cycles,
    durationSec: mixRes.stats.duration_sec ?? seconds,
    buckets: WAVE_BUCKETS,
    mix: {
      file: 'mix.wav',
      peaks: mixRes.peaks,
    },
    stems: stemsOut,
  };
  await writeFile(join(outDir, 'manifest.json'), JSON.stringify(manifest));
  process.stdout.write(JSON.stringify(manifest) + '\n');
}

main().catch((error) => {
  process.stderr.write(String(error?.message || error) + '\n');
  process.exit(1);
});
