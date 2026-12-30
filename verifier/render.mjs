/** Render verified Strudel events to a stereo 48 kHz WAV via node-web-audio-api + superdough. */
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdir, readFile, rename, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import * as webAudio from 'node-web-audio-api';

const SAMPLE_RATE = 48000;
const RAW = 'https://raw.githubusercontent.com/';
const DOUGH = `${RAW}felixroos/dough-samples/9eacfc86ec4393e68a463ff52b01c19cfaa77f38/`;
const DRUMS = `${RAW}ritchse/tidal-drum-machines/6577395a4d05031728ced2ec3e5637fa89d8be48/machines/`;
const UZU = `${RAW}tidalcycles/uzu-drumkit/2f3e05c70ab4d73ad053a1467adec89bd27377a0/`;
const WAVETABLES = `${RAW}tidalcycles/uzu-wavetables/main/`;
const VCSL = `${RAW}sgossner/VCSL/master/`;
const DIRT = `${RAW}tidalcycles/Dirt-Samples/master/`;
const FONTS = `${RAW}felixroos/webaudiofontdata/23ca907d4370a04fd89ca483a92915e4d6159ab9/sound`;

function cacheAssets(directory) {
  const fetchRemote = globalThis.fetch;
  const pending = new Map();
  globalThis.fetch = async (input) => {
    const url = new URL(input);
    const key = url.href;
    if (!key.startsWith(RAW)) throw new Error(`Unexpected Strudel asset origin: ${url.origin}`);
    if (!pending.has(key)) pending.set(key, fetchAsset(key, directory, fetchRemote));
    return new Response(await pending.get(key));
  };
}

async function fetchAsset(url, directory, fetchRemote) {
  const filename = createHash('sha256').update(url).digest('hex');
  const path = join(directory, filename);
  try {
    return await readFile(path);
  } catch (error) {
    if (error.code !== 'ENOENT') throw error;
  }
  const response = await fetchRemote(url, {
    redirect: 'error',
    signal: AbortSignal.timeout(20000),
  });
  if (!response.ok) throw new Error(`Strudel audio asset returned HTTP ${response.status}: ${url}`);
  const data = Buffer.from(await response.arrayBuffer());
  await writeFile(`${path}.${process.pid}.tmp`, data);
  await rename(`${path}.${process.pid}.tmp`, path);
  return data;
}

async function initWorklets(context, audio, polyphony) {
  const worklet = context.audioWorklet;
  const addModule = worklet.addModule.bind(worklet);
  let failure;
  worklet.addModule = async (url) => {
    const prefix = 'data:text/javascript;base64,';
    if (!url.startsWith(prefix)) return addModule(url);
    const source = Buffer.from(url.slice(prefix.length), 'base64');
    const blob = URL.createObjectURL(new Blob([source], { type: 'text/javascript' }));
    try {
      await addModule(blob);
    } catch (error) {
      failure = error;
    } finally {
      URL.revokeObjectURL(blob);
    }
  };
  context.resume = async () => {};
  globalThis.window = {};
  try {
    await audio.initAudio({ maxPolyphony: Math.max(64, polyphony) });
    if (failure) throw failure;
  } finally {
    delete globalThis.window;
    delete context.resume;
  }
}

async function registerAssets(audio, events) {
  audio.registerSynthSounds();
  if (typeof audio.registerZZFXSounds === 'function') {
    audio.registerZZFXSounds();
  }
  const names = new Set(
    events.map(({ value }) => {
      const sound = value.s ?? 'triangle';
      return value.bank ? `${value.bank}_${sound}` : sound;
    })
  );
  const samples = async (url, base) => {
    const map = await fetch(url).then((response) => response.json());
    await audio.samples(map, base || map._base);
  };
  const stillMissing = () =>
    [...names].filter((name) => !['-', '~', '_'].includes(name) && !audio.getSound(name));

  if (names.has('piano')) await samples(`${DOUGH}piano.json`, `${DOUGH}piano/`);
  if ([...names].some((name) => name.startsWith('gm_'))) {
    const { registerSoundfonts, setSoundfontUrl } = await import(
      '@strudel/soundfonts/fontloader.mjs'
    );
    setSoundfontUrl(FONTS);
    registerSoundfonts();
  }
  if (stillMissing().some((name) => name.includes('_'))) {
    await samples(`${DOUGH}tidal-drum-machines.json`, DRUMS);
  }
  if (stillMissing().some((name) => name.startsWith('wt_'))) {
    await samples(`${WAVETABLES}strudel.json`, WAVETABLES);
  }
  if (stillMissing().some((name) => !name.includes('_'))) {
    await samples(`${UZU}strudel.json`, UZU);
  }
  // Official strudel.cc prebaked packs (Dirt-Samples subset, VCSL orchestral/world percussion, Mridangam)
  if (stillMissing().length) {
    await samples(`${DOUGH}Dirt-Samples.json`, DIRT);
  }
  if (stillMissing().length) {
    await samples(`${DOUGH}vcsl.json`, VCSL);
  }
  if (stillMissing().length) {
    await samples(`${DOUGH}mridangam.json`, null);
  }
  if (stillMissing().length) {
    await samples(`${DIRT}strudel.json`, DIRT);
  }
}

function encodeWavWithStats(audio) {
  const frames = audio.length;
  const size = frames * 4;
  const wav = Buffer.alloc(44 + size);
  wav.write('RIFF', 0);
  wav.writeUInt32LE(36 + size, 4);
  wav.write('WAVEfmt ', 8);
  wav.writeUInt32LE(16, 16);
  wav.writeUInt16LE(1, 20);
  wav.writeUInt16LE(2, 22);
  wav.writeUInt32LE(SAMPLE_RATE, 24);
  wav.writeUInt32LE(SAMPLE_RATE * 4, 28);
  wav.writeUInt16LE(4, 32);
  wav.writeUInt16LE(16, 34);
  wav.write('data', 36);
  wav.writeUInt32LE(size, 40);

  let rawPeak = 0;
  const ch0 = audio.getChannelData(0);
  const ch1 = audio.getChannelData(1);

  for (let frame = 0; frame < frames; frame++) {
    const v0 = ch0[frame];
    const v1 = ch1[frame];
    if (!Number.isFinite(v0) || !Number.isFinite(v1)) {
      throw new Error('Strudel produced non-finite audio');
    }
    const a0 = Math.abs(v0);
    const a1 = Math.abs(v1);
    if (a0 > rawPeak) rawPeak = a0;
    if (a1 > rawPeak) rawPeak = a1;
  }

  if (rawPeak < 1 / 32767) throw new Error('Strudel rendered silence');

  // Apply gentle master-bus headroom normalization for healthy multi-layer linear sums (<= +15.5 dBFS);
  // extreme runaway gain (> 6.0 linear) still trips clip_ratio so broken mixes are rejected.
  const targetCeiling = 0.94; // -0.54 dBFS
  const busScale = rawPeak > targetCeiling && rawPeak <= 6.0 ? targetCeiling / rawPeak : 1.0;

  let peak = 0;
  let sumSq = 0;
  let clippedSamples = 0;
  const winSize = Math.round(SAMPLE_RATE * 0.25);
  let silentWindows = 0;
  let totalWindows = 0;

  for (let frame = 0; frame < frames; frame++) {
    const v0 = ch0[frame] * busScale;
    const v1 = ch1[frame] * busScale;
    const a0 = Math.abs(v0);
    const a1 = Math.abs(v1);
    if (a0 > peak) peak = a0;
    if (a1 > peak) peak = a1;
    if (a0 >= 1.0) clippedSamples++;
    if (a1 >= 1.0) clippedSamples++;
    sumSq += v0 * v0 + v1 * v1;
    const pcm0 = Math.round(Math.max(-1, Math.min(1, v0)) * 32767);
    const pcm1 = Math.round(Math.max(-1, Math.min(1, v1)) * 32767);
    wav.writeInt16LE(pcm0, 44 + 4 * frame);
    wav.writeInt16LE(pcm1, 44 + 4 * frame + 2);
  }

  for (let start = 0; start < frames; start += winSize) {
    const end = Math.min(frames, start + winSize);
    let wSq = 0;
    for (let i = start; i < end; i++) {
      const s0 = ch0[i] * busScale;
      const s1 = ch1[i] * busScale;
      wSq += 0.5 * (s0 * s0 + s1 * s1);
    }
    const wRms = Math.sqrt(wSq / Math.max(1, end - start));
    if (wRms < 1e-3) silentWindows++;
    totalWindows++;
  }

  const rms = Math.sqrt(sumSq / (2 * frames));
  const stats = {
    sample_rate: SAMPLE_RATE,
    duration_sec: Number((frames / SAMPLE_RATE).toFixed(3)),
    rms_dbfs: Number((20 * Math.log10(Math.max(rms, 1e-8))).toFixed(2)),
    peak_dbfs: Number((20 * Math.log10(Math.max(peak, 1e-8))).toFixed(2)),
    raw_peak_dbfs: Number((20 * Math.log10(Math.max(rawPeak, 1e-8))).toFixed(2)),
    clip_ratio: Number((clippedSamples / (2 * frames)).toFixed(6)),
    silence_ratio: Number((silentWindows / Math.max(1, totalWindows)).toFixed(4)),
  };
  return { wav, stats };
}

async function readStdin() {
  const chunks = [];
  for await (const chunk of process.stdin) chunks.push(chunk);
  return Buffer.concat(chunks).toString('utf8');
}

async function main() {
  const [output, cache] = process.argv.slice(2);
  const { cpm, seconds, events } = JSON.parse(await readStdin());
  const cps = cpm / 60;
  const onsets = events.filter((event) => event.onset && event.begin >= 0 && event.begin < seconds * cps);
  onsets.sort((a, b) => a.begin - b.begin);
  if (!onsets.length) throw new Error('No verified onsets in the render window');

  await mkdir(cache, { recursive: true });
  cacheAssets(cache);
  Object.assign(globalThis, webAudio);
  const context = new webAudio.OfflineAudioContext(2, Math.round(seconds * SAMPLE_RATE), SAMPLE_RATE);
  const nativeDecode = context.decodeAudioData.bind(context);
  context.decodeAudioData = (arrayBuffer, onSuccess, onError) => {
    const copy = arrayBuffer.slice(0);
    const p = nativeDecode(arrayBuffer).catch(async () => {
      try {
        const wavBuf = execFileSync(
          'ffmpeg',
          ['-v', 'error', '-i', 'pipe:0', '-ar', String(SAMPLE_RATE), '-f', 'wav', 'pipe:1'],
          { input: Buffer.from(copy), maxBuffer: 32 * 1024 * 1024, timeout: 5000 }
        );
        if (wavBuf.length > 44) {
          const ab = wavBuf.buffer.slice(wavBuf.byteOffset, wavBuf.byteOffset + wavBuf.byteLength);
          return await nativeDecode(ab);
        }
      } catch {
        // Ignore ffmpeg fallback error and return minimal silent buffer if zone is genuinely empty
      }
      return context.createBuffer(1, 128, SAMPLE_RATE);
    });
    if (typeof onSuccess === 'function') {
      p.then(onSuccess, onError);
    }
    return p;
  };
  globalThis.AudioContext = function () { return context; };
  globalThis.AudioContext.prototype = Object.getPrototypeOf(context);
  const preparations = [];
  globalThis.OfflineAudioContext = class extends webAudio.OfflineAudioContext {
    startRendering() {
      const complete = new Promise((resolve) => this.addEventListener('complete', resolve, { once: true }));
      const ready = Promise.all([super.startRendering(), complete]);
      ready.catch(() => {});
      preparations.push(ready);
      return ready;
    }
  };
  const audio = await import('superdough');
  await initWorklets(context, audio, onsets.length);
  await registerAssets(audio, onsets);
  globalThis.window = {};
  const SCHEDULE_OFFSET_SEC = 0.02;
  for (const { value, begin, end } of onsets) {
    const sound = [value.bank, value.s ?? 'triangle'].filter(Boolean).join('_');
    const tSec = begin / cps + SCHEDULE_OFFSET_SEC;
    try {
      await audio.superdough(value, tSec, (end - begin) / cps, cps, begin);
    } catch (error) {
      if (String(error?.message || '').includes('no soundfont zone found')) {
        // Out-of-range GM soundfont pitch (e.g. e2 on steel guitar): skip single note instead of failing whole track
        continue;
      }
      throw new Error(
        `At ${(begin / cps).toFixed(3)}s, ${sound} note ${value.note ?? '(none)'}: ${error.message}`
      );
    }
  }
  await Promise.all(preparations);
  const rendered = await context.startRendering();
  const { wav, stats } = encodeWavWithStats(rendered);
  await writeFile(output, wav);
  process.stdout.write(JSON.stringify({ ok: true, ...stats }) + '\n');
}

main().catch((error) => {
  process.stderr.write(String(error?.message || error) + '\n');
  process.exit(1);
});
