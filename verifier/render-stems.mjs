/**
 * Evaluate a Strudel script once, split events into real musical stems,
 * render voices in parallel via verifier/render.mjs, sum them at a shared gain,
 * and compute exact TuneLM-style min/max waveform peaks directly from the WAV PCM.
 *
 * Usage:
 *   node verifier/render-stems.mjs <outDir> <assetCacheDir> < stdin(JSON: { code, seconds? })
 */
import { execFile } from 'node:child_process';
import { mkdir, readFile, writeFile, rename, rm, readdir, stat } from 'node:fs/promises';
import { createHash, randomUUID } from 'node:crypto';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const __dir = dirname(fileURLToPath(import.meta.url));
const RUNTIME_SCRIPT = join(__dir, 'runtime.mjs');
const RENDER_SCRIPT = join(__dir, 'render.mjs');
const PCM_CACHE = join(tmpdir(), 'tunevlm-stem-pcm');
const WAVE_BUCKETS = 480;
const STEM_SAMPLE_RATE = Math.round(Math.min(48000, Math.max(16000, Number(process.env.STRUDEL_SAMPLE_RATE) || 24000)));
const STEM_CONCURRENCY = Math.max(1, Math.min(8, Math.floor(Number(process.env.STEM_CONCURRENCY) || 6)));
const DRUM_RE = /^(?:bd|sd|rim|cp|hh|oh|cr|rd|ht|mt|lt|sh|cb|tb|brk|perc|misc|fx|tom|clap|snare|kick|hat)$/;

function titleCase(name) {
  const clean = String(name || '')
    .replace(/^gm_/, '')
    .replace(/([a-z])([A-Z])/g, '$1 $2')
    .replace(/[_-]+/g, ' ')
    .trim();
  return clean ? clean.charAt(0).toUpperCase() + clean.slice(1) : 'Voice';
}

function cleanStderrError(err, stderr, stdout) {
  if (err?.killed || err?.signal === 'SIGTERM' || err?.signal === 'SIGKILL') {
    return 'Audio synthesis timed out while loading soundfonts — click Retry Render to finish from cache.';
  }
  const noise = [
    /cannot use window: not in browser\?/i,
    /@strudel\/core was loaded more than once/i,
    /multiple versions of strudel installed/i,
    /npm ls @strudel\/core/i,
    /🌀 @strudel\/core loaded/i,
    /^Command failed:/i,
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
  const msgLines = String(err?.message || '')
    .split('\n')
    .map((l) => l.trim())
    .filter((l) => l && !noise.some((re) => re.test(l)));
  if (msgLines.length > 0) {
    return msgLines.slice(-2).join(' — ').slice(0, 300);
  }
  return 'Strudel audio synthesis failed — click Retry Render or Auto-Fix.';
}

function runChild(scriptPath, args, stdinStr, timeoutMs = 60000, extraEnv = {}) {
  return new Promise((resolve, reject) => {
    const child = execFile(
      process.execPath,
      [scriptPath, ...args],
      {
        cwd: dirname(__dir),
        timeout: timeoutMs,
        maxBuffer: 32 * 1024 * 1024,
        env: { ...process.env, ...extraEnv },
      },
      (err, stdout, stderr) => {
        if (err) {
          reject(new Error(cleanStderrError(err, stderr, stdout)));
          return;
        }
        resolve({ stdout, stderr });
      },
    );
    child.stdin.on('error', () => {}); // execFile reports early child exit
    child.stdin.end(stdinStr);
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
  const groups = new Map();
  for (const ev of events) {
    const v = ev.value;
    if (['-', '~', '_'].includes(v.s) || [v.gain, v.velocity, v.postgain].some(x => Number(x) === 0)) continue;
    const bank = ev.value.bank ? String(ev.value.bank) : '';
    const rawS = String(ev.value.s ?? 'triangle');
    const tail = rawS.split('_').at(-1) || rawS;
    const isDrum = !rawS.startsWith('gm_') && (Boolean(bank) || DRUM_RE.test(tail));
    const sound = bank ? `${bank}_${rawS}` : rawS;
    const key = JSON.stringify([ev.stemIndex, sound, v.orbit ?? 1]);
    let name;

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
      const kit = sound.slice(0, -tail.length).replace(/_$/, '');
      name = kit ? `${piece} (${kit})` : piece;
    } else {
      name = titleCase(sound);
    }
    if (!groups.has(key)) {
      groups.set(key, { key, name, sound, isDrum, events: [] });
    }
    groups.get(key).events.push(ev);
  }

  const list = [...groups.values()];
  const counts = new Map();
  for (const group of list) {
    const n = (counts.get(group.name) ?? 0) + 1;
    counts.set(group.name, n);
    if (n > 1) group.name += ` ${n}`;
  }
  if (!list.length) throw new Error('No audible onsets in the selected time window');
  if (list.length > 64) throw new Error('Preview exceeds the 64-stem limit');
  return list;
}

function encodeStereo(pcm, scale) {
  const maxFrames = pcm.length / 2;
  const sampleRate = STEM_SAMPLE_RATE;
  const size = maxFrames * 4;
  const wav = Buffer.alloc(44 + size);
  wav.write('RIFF', 0);
  wav.writeUInt32LE(36 + size, 4);
  wav.write('WAVEfmt ', 8);
  wav.writeUInt32LE(16, 16);
  wav.writeUInt16LE(1, 20);
  wav.writeUInt16LE(2, 22);
  wav.writeUInt32LE(sampleRate, 24);
  wav.writeUInt32LE(sampleRate * 4, 28);
  wav.writeUInt16LE(4, 32);
  wav.writeUInt16LE(16, 34);
  wav.write('data', 36);
  wav.writeUInt32LE(size, 40);

  for (let i = 0; i < pcm.length; i++) {
    wav.writeInt16LE(Math.round(pcm[i] * scale * 32767), 44 + i * 2);
  }
  return wav;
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
    const to = Math.min(frames, Math.floor(((b + 1) * frames) / WAVE_BUCKETS));
    let mn = 0;
    let mx = 0;
    for (let f = from; f < to; f++) {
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

// Keep unquantized samples until the common master gain is known. A changed
// take can reuse unchanged voices without reloading soundfonts or scheduling.
async function renderOne(group, cpm, seconds, assetCache) {
  // Apply cross-orbit ducking after synthesis so a changed kick can reuse the bass.
  const events = group.events.map(({ begin, end, value }) => ({
    begin, end, onset: true, value: { ...value, duckorbit: undefined },
  }));
  const payload = JSON.stringify({ cpm, seconds, events, rawStereo: true });
  const hash = createHash('sha256').update(`pcm-v3:${STEM_SAMPLE_RATE}:`).update(payload).digest('hex');
  const path = join(PCM_CACHE, hash);
  const length = Math.round(seconds * STEM_SAMPLE_RATE) * 8;
  const cached = await readFile(path).catch(err => {
    if (err.code !== 'ENOENT') throw err;
  });
  if (cached?.length === length) return new Float32Array(cached.buffer, cached.byteOffset, length / 4);
  const tmp = path + '.' + randomUUID();
  try {
    await runChild(RENDER_SCRIPT, [tmp, assetCache], payload, 75000, {
      STRUDEL_SAMPLE_RATE: String(STEM_SAMPLE_RATE),
      STRUDEL_FAST_FX: '0',
    });
    const data = await readFile(tmp);
    if (data.length !== length) throw new Error('Incomplete stereo audio');
    await rename(tmp, path);
    return new Float32Array(data.buffer, data.byteOffset, length / 4);
  } finally {
    await rm(tmp, { force: true });
  }
}

// Match Superdough's orbit gain envelope offline. Its real-time callbacks
// cannot reach a different worker and may fire too late in an offline context.
function applyDucking(groups, rendered, cpm) {
  const triggers = groups.flatMap(g => g.events).filter(e => e.value.duckorbit != null)
    .sort((a, b) => a.begin - b.begin);
  if (!triggers.length) return;
  const field = (v, i, fallback) => Number(Array.isArray(v) ? (v[i] ?? v[0]) : v ?? fallback);
  const targets = new Set(groups.map(group => String(group.events[0].value.orbit ?? 1)));
  const envelopes = new Map();
  for (const { begin, value } of triggers) {
    [value.duckorbit].flat().forEach((orbit, i) => {
      const depth = Math.min(1, Math.max(0, field(value.duckdepth, i, 1)));
      const minGain = Math.max(0.01, 1 - Math.sqrt(depth));
      const start = Math.round(begin * 60 / cpm * STEM_SAMPLE_RATE);
      const onset = Math.max(0, Math.round(field(value.duckonset, i, 0) * STEM_SAMPLE_RATE));
      const attack = Math.round(Math.max(0.002, field(value.duckattack, i, 0.1)) * STEM_SAMPLE_RATE);
      const key = String(orbit);
      if (!targets.has(key)) return;
      if (!envelopes.has(key)) envelopes.set(key, new Float32Array(rendered[0].pcm.length / 2).fill(1));
      const env = envelopes.get(key);
      const end = Math.min(env.length - start, onset + attack);
      for (let f = 0; f < end; f++) {
        const gain = minGain ** (f < onset ? f / onset : 1 - (f - onset) / attack);
        env[start + f] = Math.min(env[start + f], gain);
      }
    });
  }
  groups.forEach((group, i) => {
    const env = envelopes.get(String(group.events[0].value.orbit ?? 1));
    if (!env) return;
    const pcm = rendered[i].pcm;
    for (let f = 0; f < env.length; f++) {
      pcm[f * 2] *= env[f];
      pcm[f * 2 + 1] *= env[f];
    }
  });
}

async function trimCache() {
  const names = (await readdir(PCM_CACHE)).filter(name => /^[a-f0-9]{64}$/.test(name));
  if (names.length < 64) return;
  const files = await Promise.all(names.map(async name => {
    const path = join(PCM_CACHE, name);
    const info = await stat(path).catch(() => null);
    return { path, size: info?.size ?? 0, time: info?.mtimeMs ?? 0 };
  }));
  let bytes = 0;
  for (const file of files.sort((a, b) => b.time - a.time)) {
    bytes += file.size;
    if (bytes > 512 * 1024 * 1024) await rm(file.path, { force: true });
  }
}

async function mapWithConcurrency(items, limit, worker) {
  const results = new Array(items.length);
  let failure;
  let nextIdx = 0;
  async function runWorker() {
    while (true) {
      const i = nextIdx++;
      if (failure || i >= items.length) return;
      try {
        results[i] = await worker(items[i], i);
      } catch (error) {
        // Let already-started workers finish caching before the parent exits.
        failure ??= error;
      }
    }
  }
  await Promise.all(
    Array.from({ length: Math.min(limit, items.length) }, () => runWorker()),
  );
  if (failure) throw failure;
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
  await mkdir(PCM_CACHE, { recursive: true });
  await trimCache();
  const seconds = Number.isFinite(input.seconds) ? Math.min(35, Math.max(8, input.seconds)) : 28;

  // Evaluate once for the requested playback window.
  const verifyRes = await runChild(
    RUNTIME_SCRIPT,
    [],
    JSON.stringify({
      schema_version: 2,
      operation: 'verify',
      request_id: 'stems',
      code,
      preview_seconds: seconds,
      max_events: 28000,
    }),
    20000,
  );
  const verified = parseLastJson(verifyRes.stdout);
  if (!verified.valid || !verified.events?.length || !verified.cpm) {
    throw new Error(verified.error || 'Strudel verification failed');
  }

  const cpm = Number(verified.cpm);
  const cycles = verified.cycles;
  const windowEvents = verified.events.filter(
    e => e.onset && e.begin >= 0 && e.begin < seconds * (cpm / 60),
  );
  const groups = groupEventsIntoStems(windowEvents);
  const rendered = await mapWithConcurrency(groups, STEM_CONCURRENCY, async (group, i) => {
    try {
      const pcm = await renderOne(group, cpm, seconds, assetCache);
      return { id: `stem_${i}`, name: group.name, sound: group.sound, isDrum: group.isDrum, pcm };
    } catch (err) {
      throw new Error(`${group.name}: ${err.message}`);
    }
  });
  applyDucking(groups, rendered, cpm);
  const mix = new Float32Array(rendered[0].pcm.length);
  let peak = 0;
  for (const { pcm } of rendered) {
    for (let i = 0; i < pcm.length; i++) {
      mix[i] += pcm[i];
      peak = Math.max(peak, Math.abs(pcm[i]));
    }
  }
  for (const v of mix) peak = Math.max(peak, Math.abs(v));
  const scale = Math.min(1, 0.94 / peak);
  async function publish(file, pcm) {
    const wav = encodeStereo(pcm, scale);
    const peaks = extractPeaksFromWav(wav);
    if (!peaks.some(Boolean)) throw new Error(`${file} rendered silence`);
    const tmp = join(outDir, file + '.' + randomUUID());
    await writeFile(tmp, wav);
    await rename(tmp, join(outDir, file));
    return { file, peaks };
  }
  const stemsOut = [];
  for (const { pcm, ...stem } of rendered) {
    stemsOut.push({ ...stem, ...await publish(stem.id + '.wav', pcm) });
  }
  const durationSec = mix.length / (2 * STEM_SAMPLE_RATE);
  const manifest = {
    ok: true,
    cpm: Number(cpm.toFixed(2)),
    bpm: Math.round(cpm * 4),
    cycles,
    durationSec,
    buckets: WAVE_BUCKETS,
    mix: await publish('mix.wav', mix),
    stems: stemsOut,
  };
  const tmp = join(outDir, 'manifest.' + randomUUID());
  await writeFile(tmp, JSON.stringify(manifest));
  await rename(tmp, join(outDir, 'manifest.json'));
  process.stdout.write(JSON.stringify(manifest) + '\n');
}

main().catch((error) => {
  process.stderr.write(String(error?.message || error) + '\n');
  process.exit(1);
});
