/** Execute one Strudel program in a credential-free Node process and return bounded events. */
import { normalize, parseCode, methods, arrangementCycles } from './ast.mjs';

const proc = process;
const output = proc.stdout;
console.log = (...v) => console.error(...v);
const VERSION = 'strudel-1.2.6/tunevlm';
let stage = 'request';

function finite(value, depth = 0) {
  if (depth > 16) throw new Error('Control nesting exceeds limit');
  if (typeof value === 'number' && !Number.isFinite(value)) throw new Error('Non-finite control');
  if (value === null || value === undefined) throw new Error('Null control');
  if (typeof value !== 'object') return;
  for (const entry of Object.values(value)) finite(entry, depth + 1);
}

function serializeEvent(hap) {
  const whole = hap.whole ?? hap.part;
  const result = {
    begin: Number(whole.begin),
    end: Number(whole.end),
    part_begin: Number(hap.part.begin),
    part_end: Number(hap.part.end),
    onset: hap.hasOnset(),
    value: hap.value,
  };
  const index = hap.context?.tuneStemIndex;
  if (Number.isInteger(index)) result.stemIndex = index;
  finite(result);
  if (Object.hasOwn(result.value, 'gain')) {
    const gain = Number(result.value.gain);
    if (!Number.isFinite(gain)) throw new Error('Invalid gain control');
    result.value = { ...result.value, gain };
  }
  return result;
}

function validateRequest(request) {
  if (request.schema_version !== 2 || typeof request.code !== 'string' || !request.code.trim()) {
    throw new Error('Expected schema_version=2 and nonempty code');
  }
  const limits = [
    [request.cycles ?? 16, 128],
    [request.max_events ?? 30000, 80000],
  ];
  for (const [value, ceiling] of limits) {
    if (!Number.isInteger(value) || value < 1 || value > ceiling) {
      throw new Error('Invalid evaluation limit');
    }
  }
}

async function prepareEngine(preview) {
  const core = await import('@strudel/core');
  const mini = await import('@strudel/mini');
  const tonal = await import('@strudel/tonal');
  const { evaluate } = await import('@strudel/transpiler');
  let cpm = null;
  const scope = {
    setcpm: (v) => { cpm = Number(v); return core.silence; },
    setcps: (v) => { cpm = Number(v) * 60; return core.silence; },
  };
  if (preview) {
    // Tag after argument expansion, so spread and array patterns retain
    // Strudel's native stack semantics and independent source identities.
    scope.tuneStemStack = (...voices) => core.stack(...voices.map((voice, index) =>
      core.stack(voice).withContext(ctx => ({ ...ctx, tuneStemIndex: index }))
    ));
  }
  scope.setCpm = scope.setcpm;
  scope.setCps = scope.setcps;
  const visualNoops = [
    'pianoroll', 'scope', 'spiral', 'punchcard', 'pitchwheel', 'spectrum',
    '_pianoroll', '_scope', '_spiral', '_punchcard', '_pitchwheel', '_spectrum',
    'color', 'markcss',
  ];
  for (const name of visualNoops) {
    core.Pattern.prototype[name] = function () { return this; };
  }
  // Match official strudel.cc prebake.mjs `.piano()` shorthand
  core.Pattern.prototype.piano = function () {
    return this.fmap((v) => ({ ...v, clip: v.clip ?? 1 }))
      .s('piano')
      .release(0.1);
  };
  await core.evalScope(core, mini, tonal, scope);
  globalThis.fetch = undefined;
  globalThis.WebSocket = undefined;
  return { evaluate, tempo: () => cpm };
}

function validatePattern(pattern, cpm) {
  if (!pattern || typeof pattern.queryArc !== 'function') {
    throw new Error('Final expression is not a Pattern');
  }
  if (cpm !== null && (!Number.isFinite(cpm) || cpm <= 0 || cpm > 1000)) {
    throw new Error('Invalid tempo');
  }
}

function queryEvents(pattern, cycles, limit) {
  const events = [];
  const seeded = pattern.seed(0);
  for (let cycle = 0; cycle < cycles; cycle++) {
    const haps = seeded.queryArc(cycle, cycle + 1);
    if (events.length + haps.length > limit) throw new Error('Event limit exceeded');
    for (const hap of haps) events.push(serializeEvent(hap));
  }
  if (!events.some((e) => e.onset && (e.value?.gain ?? 1) > 0)) {
    throw new Error('Pattern has no audible onsets');
  }
  return events;
}

function collectSounds(events) {
  const sounds = new Set();
  for (const ev of events) {
    if (!ev.onset) continue;
    const val = ev.value ?? {};
    const s = val.s;
    if (!s || ['-', '~', '_'].includes(s)) continue;
    sounds.add(val.bank ? `${val.bank}_${s}` : String(s));
  }
  return [...sounds].sort();
}

// Tag independent voices before querying, preserving the single seeded evaluation
// and any controls applied to the whole stack. REPL tracks normalize to stack().
function tagVoices(code) {
  const ast = parseCode(code);
  const declarations = new Map();
  for (const stmt of ast.body) {
    for (const item of stmt.declarations ?? []) declarations.set(item.id.name, item.init);
  }
  let node = ast.body.at(-1).expression;
  const seen = new Set();
  while (node && !seen.has(node)) {
    seen.add(node);
    if (node.type === 'Identifier') node = declarations.get(node.name);
    else if (node.type === 'CallExpression' && node.callee.type === 'MemberExpression') {
      node = node.callee.object;
    } else break;
  }
  if (node?.callee?.name !== 'stack') return code;
  return code.slice(0, node.callee.start) + 'tuneStemStack' + code.slice(node.callee.end);
}

async function execute(request) {
  validateRequest(request);
  const { code } = request;
  stage = 'syntax';
  if (request.operation !== 'verify') throw new Error('Unknown operation');
  const normalized = normalize(code);
  const arrCycles = arrangementCycles(normalized);
  const preview = request.preview_seconds;
  if (preview !== undefined && (!Number.isFinite(preview) || preview <= 0 || preview > 35)) {
    throw new Error('Invalid preview duration');
  }
  stage = 'runtime_setup';
  const engine = await prepareEngine(preview);
  stage = 'evaluate';
  const result = await engine.evaluate(preview ? tagVoices(normalized) : normalized);
  validatePattern(result.pattern, engine.tempo());
  stage = 'query_arc';
  const cpm = engine.tempo() ?? (preview ? 30 : null);
  const cycles = preview
    ? Math.ceil(preview * cpm / 60)
    : Math.min(128, Math.max(request.cycles ?? 16, arrCycles));
  if (cycles > 128) throw new Error('Preview exceeds the 128-cycle limit');
  const events = queryEvents(result.pattern, cycles, request.max_events ?? 30000);
  return {
    valid: true,
    normalized_code: normalized,
    events,
    cpm,
    methods: methods(parseCode(normalized)),
    sounds: collectSounds(events),
    cycles,
  };
}

try {
  let raw = '';
  for await (const chunk of proc.stdin) {
    raw += chunk;
    if (Buffer.byteLength(raw) > 262144) throw new Error('Request exceeds 256 KiB');
  }
  const request = JSON.parse(raw);
  const result = await execute(request);
  output.write(
    JSON.stringify({
      schema_version: 2,
      request_id: request.request_id,
      runtime_version: VERSION,
      stage: 'passed',
      ...result,
    }) + '\n'
  );
} catch (error) {
  output.write(
    JSON.stringify({
      schema_version: 2,
      valid: false,
      stage,
      error_code: stage.toUpperCase(),
      error: String(error.message),
      runtime_version: VERSION,
    }) + '\n'
  );
  proc.exitCode = 1;
}
