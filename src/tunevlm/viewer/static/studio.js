/* TuneVLM Multimodal Dataset QA Studio — Client Application */

const QA_TAGS = [
  'great_sample', 'dead_intro', 'vocals_heard', 'off_beat',
  'wrong_key', 'bad_cut_sync', 'audio_leak', 'weak_mix', 'clipping',
];

const state = {
  overview: null,
  stageId: '01_text_to_strudel',
  analytics: null,
  items: [],
  total: 0,
  offset: 0,
  limit: 50,
  selectedId: null,
  detail: null,
  selectedRoundIdx: null,
  showDiff: false,
  chartFilters: { min_score: null, max_score: null, min_dur: null, max_dur: null },
  // Synchronized Dual-Track Web Audio Player
  audioCtx: null,
  bufA: null,
  bufB: null,
  activeTrack: 'a',
  isPlaying: false,
  startAtCtxTime: 0,
  playOffsetSec: 0,
  sourceNode: null,
  rafId: null,
  lastScrolledSec: -1,
};

const $ = (id) => document.getElementById(id);

const staticCache = { samples: {}, details: {} };

function _staticBriefText(brief) {
  if (brief && typeof brief === 'object') return String(brief.music_prompt || '');
  return String(brief || '');
}

async function _fetchJson(path) {
  const res = await fetch(path);
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

async function staticApi(url) {
  if (url === '/api/overview') return _fetchJson('./data/overview.json');
  let m = url.match(/^\/api\/stages\/([^/]+)\/analytics$/);
  if (m) return _fetchJson(`./data/analytics/${encodeURIComponent(m[1])}.json`);

  m = url.match(/^\/api\/stages\/([^/]+)\/samples\?(.*)$/);
  if (m) {
    const stageId = decodeURIComponent(m[1]);
    const params = new URLSearchParams(m[2]);
    if (!staticCache.samples[stageId]) {
      staticCache.samples[stageId] = await _fetchJson(`./data/stages/${encodeURIComponent(stageId)}/samples.json`);
    }
    const all = staticCache.samples[stageId];
    const ql = (params.get('q') || '').trim().toLowerCase();
    const status = params.get('status') || '';
    const source = params.get('source') || '';
    const minScore = params.has('min_score') ? Number(params.get('min_score')) : null;
    const maxScore = params.has('max_score') ? Number(params.get('max_score')) : null;
    const minDur = params.has('min_dur') ? Number(params.get('min_dur')) : null;
    const maxDur = params.has('max_dur') ? Number(params.get('max_dur')) : null;

    let filtered = all.filter((r) => {
      if (status && r.status !== status) return false;
      if (source && r.source !== source) return false;
      if (minScore !== null && (r.best_composite_score == null || r.best_composite_score < minScore)) return false;
      if (maxScore !== null && (r.best_composite_score == null || r.best_composite_score > maxScore)) return false;
      const dur = Number(r.duration_sec || 0);
      if (minDur !== null && dur < minDur) return false;
      if (maxDur !== null && dur > maxDur) return false;
      if (!ql) return true;
      const hay = [r.sample_id, r.source, r.genre_hint || '', r.emotion_label || '', _staticBriefText(r.search_text)].join(' ').toLowerCase();
      return hay.includes(ql);
    });

    const sort = params.get('sort') || 'id_asc';
    filtered = [...filtered];
    if (sort === 'score_asc') filtered.sort((a, b) => (a.best_composite_score ?? 99) - (b.best_composite_score ?? 99));
    else if (sort === 'score_desc') filtered.sort((a, b) => (b.best_composite_score ?? -1) - (a.best_composite_score ?? -1));
    else if (sort === 'cost_desc') filtered.sort((a, b) => (b.total_cost_usd || 0) - (a.total_cost_usd || 0));
    else if (sort === 'rounds_desc') filtered.sort((a, b) => (b.rounds || 0) - (a.rounds || 0));
    else if (sort === 'dur_desc') filtered.sort((a, b) => (b.duration_sec || 0) - (a.duration_sec || 0));
    else if (sort === 'dur_asc') filtered.sort((a, b) => (a.duration_sec || 0) - (b.duration_sec || 0));
    else if (sort === 'random') filtered.sort(() => Math.random() - 0.5);

    const offset = Number(params.get('offset') || 0);
    const limit = Number(params.get('limit') || 50);
    return { total: filtered.length, offset, limit, items: filtered.slice(offset, offset + limit) };
  }

  m = url.match(/^\/api\/stages\/([^/]+)\/samples\/([^?]+)$/);
  if (m) {
    const stageId = decodeURIComponent(m[1]);
    const sampleId = decodeURIComponent(m[2]);
    if (!staticCache.details[stageId]) {
      staticCache.details[stageId] = await _fetchJson(`./data/stages/${encodeURIComponent(stageId)}/details.json`);
    }
    const rec = staticCache.details[stageId][sampleId];
    if (!rec) throw new Error(`Sample ${sampleId} not found`);
    return rec;
  }
  throw new Error(`Unsupported static route: ${url}`);
}

async function api(url, opts = {}) {
  if (window.STATIC_STUDIO_MODE) return staticApi(url);
  const res = await fetch(url, opts);
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

function escapeHtml(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}

function statusPillClass(status) {
  if (status === 'accepted') return 'pill-emerald';
  if (status === 'accepted_floor' || status === 'refining') return 'pill-amber';
  if (status === 'rejected') return 'pill-rose';
  if (status === 'prepared') return 'pill-cyan';
  return 'pill-muted';
}

function qaDotClass(verdict) {
  if (verdict === 'approved') return 'dot-emerald';
  if (verdict === 'flagged') return 'dot-amber';
  if (verdict === 'rejected') return 'dot-rose';
  return 'dot-muted';
}

/* ==========================================================================
   Overview & Stage Navigation
   ========================================================================== */
async function loadOverview() {
  state.overview = await api('/api/overview');
  $('data-root-label').textContent = state.overview.data_root;
  const costs = state.overview.costs || {};
  $('global-cost').textContent = `$${(costs.total_usd || 0).toFixed(2)}`;
  $('global-cache').textContent = `cache ${Math.round((costs.avg_cache_hit_ratio || 0) * 100)}%`;

  if (state.overview.read_only) {
    const badge = document.querySelector('.badge-v2');
    if (badge) badge.textContent = window.STATIC_STUDIO_MODE ? 'STATIC SHOWCASE' : 'QA STUDIO · READ-ONLY';
    const qaBar = document.querySelector('.qa-bar');
    if (qaBar) qaBar.hidden = true;
    const qaStrip = document.querySelector('.qa-details-strip');
    if (qaStrip) qaStrip.hidden = true;
    const filterQa = $('filter-qa');
    if (filterQa) filterQa.hidden = true;
  }

  const nav = $('stage-tabs');
  nav.innerHTML = '';
  const nonEmpty = state.overview.stages.find((s) => s.total > 0);
  if (nonEmpty && !state.overview.stages.find((s) => s.stage_id === state.stageId && s.total > 0)) {
    state.stageId = nonEmpty.stage_id;
  }

  for (const st of state.overview.stages) {
    const btn = document.createElement('button');
    btn.className = `stage-tab ${st.stage_id === state.stageId ? 'active' : ''}`;
    btn.type = 'button';
    btn.innerHTML = `<span>${escapeHtml(st.label)}</span><span class="cnt">${st.total}</span>`;
    btn.onclick = () => selectStage(st.stage_id);
    nav.appendChild(btn);
  }
}

async function selectStage(stageId) {
  stopAudio();
  state.stageId = stageId;
  state.offset = 0;
  state.selectedId = null;
  state.detail = null;
  state.chartFilters = { min_score: null, max_score: null, min_dur: null, max_dur: null };
  document.querySelectorAll('.stage-tab').forEach((el, idx) => {
    el.classList.toggle('active', state.overview.stages[idx].stage_id === stageId);
  });
  await Promise.all([loadAnalytics(), loadSampleList()]);
  if (state.items.length) {
    await selectSample(state.items[0].sample_id);
  } else {
    $('sample-view').hidden = true;
    $('empty-state').hidden = false;
  }
}

/* ==========================================================================
   Interactive Stage Analytics Drawer
   ========================================================================== */
async function loadAnalytics() {
  state.analytics = await api(`/api/stages/${state.stageId}/analytics`);
  const a = state.analytics;
  $('analytics-title').textContent = `${state.stageId} · ${a.total} samples · $${a.total_cost_usd.toFixed(2)}`;

  // Populate source filter options dynamically
  const srcSelect = $('filter-source');
  const prev = srcSelect.value;
  srcSelect.innerHTML = '<option value="">All Sources</option>';
  for (const [src, cnt] of Object.entries(a.source_counts || {})) {
    const opt = document.createElement('option');
    opt.value = src;
    opt.textContent = `${src} (${cnt})`;
    srcSelect.appendChild(opt);
  }
  srcSelect.value = prev;

  const grid = $('analytics-grid');
  grid.innerHTML = '';

  const addHist = (title, bins, filterKeyMin, filterKeyMax) => {
    if (!bins || !bins.length) return;
    const maxC = Math.max(1, ...bins.map((b) => b.count));
    const card = document.createElement('div');
    card.className = 'chart-card';
    card.innerHTML = `<h4>${title}</h4><div class="hist-bars"></div><div class="hist-axis"><span>${bins[0].lo}</span><span>${bins[bins.length - 1].hi}</span></div>`;
    const barsEl = card.querySelector('.hist-bars');
    for (const b of bins) {
      const bar = document.createElement('div');
      bar.className = 'hist-bar';
      bar.style.height = `${Math.max(4, Math.round((b.count / maxC) * 100))}%`;
      bar.title = `${b.lo} – ${b.hi}: ${b.count} samples (click to filter)`;
      bar.onclick = () => {
        if (filterKeyMin) {
          state.chartFilters[filterKeyMin] = b.lo;
          state.chartFilters[filterKeyMax] = b.hi;
          state.offset = 0;
          loadSampleList();
        }
      };
      barsEl.appendChild(bar);
    }
    grid.appendChild(card);
  };

  addHist('Composite Fidelity', a.histograms.composite_score, 'min_score', 'max_score');
  addHist('Duration (20-40s)', a.histograms.duration_sec, 'min_dur', 'max_dur');
  addHist('Chroma Similarity', a.histograms.chroma_cosine, null, null);
  addHist('BPM Error (%)', a.histograms.bpm_error_pct, null, null);
  addHist('Video Cut Sync (ms)', a.histograms.cut_onset_delta_ms, null, null);

  const addKvCard = (title, map) => {
    const entries = Object.entries(map || {});
    if (!entries.length) return;
    const maxV = Math.max(1, ...entries.map(([, v]) => v));
    const card = document.createElement('div');
    card.className = 'chart-card';
    card.innerHTML = `<h4>${title}</h4><div class="kv-bars">${entries
      .sort((x, y) => y[1] - x[1])
      .slice(0, 8)
      .map(
        ([k, v]) => `
        <div class="kv-row">
          <span>${escapeHtml(k)}</span><strong class="mono">${v}</strong>
          <div class="kv-bar-track"><div class="kv-bar-fill" style="width:${Math.round((v / maxV) * 100)}%"></div></div>
        </div>`
      )
      .join('')}</div>`;
    grid.appendChild(card);
  };

  addKvCard('Sources', a.source_counts);
  addKvCard('Prompt Styles', a.prompt_style_counts);
  addKvCard('Refinement Pass Lift', a.refinement_pass_by_round);
  addKvCard('Emotions', a.emotion_counts);

  // Phase A Audio & Video Purity summary card (Demucs retention, silence holes, harmonicity, M/V ratio, cuts)
  const pq = a.prep_quality || {};
  const pqRows = [];
  if (pq.clean_energy_retention) {
    const r = pq.clean_energy_retention;
    const maxRemoved = ((1 - r.min) * 100).toFixed(1);
    pqRows.push([
      'Demucs Energy Retention',
      `${(r.min * 100).toFixed(1)}% – ${(r.max * 100).toFixed(1)}% (< ${maxRemoved}% removed · n=${r.count})`,
    ]);
  }
  if (pq.quiet_frame_fraction) {
    const q = pq.quiet_frame_fraction;
    pqRows.push([
      'Silence Holes (quiet 1s)',
      `${(q.min * 100).toFixed(1)}% – ${(q.max * 100).toFixed(1)}% (avg ${(q.avg * 100).toFixed(1)}%)`,
    ]);
  }
  if (pq.harmonic_ratio) {
    const h = pq.harmonic_ratio;
    pqRows.push(['Harmonicity (HPSS)', `${h.min.toFixed(2)} – ${h.max.toFixed(2)} (avg ${h.avg.toFixed(2)})`]);
  }
  if (pq.music_to_vocal_ratio) {
    const mv = pq.music_to_vocal_ratio;
    pqRows.push(['Music / Vocal Ratio', `${mv.min.toFixed(1)} – ${mv.max.toFixed(1)} (avg ${mv.avg.toFixed(1)})`]);
  }
  if (pq.num_cuts) {
    const c = pq.num_cuts;
    pqRows.push(['Scene Cuts / Clip', `${Math.round(c.min)} – ${Math.round(c.max)} (avg ${c.avg.toFixed(1)})`]);
  }
  if (pq.cross_modal_sim) {
    const s = pq.cross_modal_sim;
    pqRows.push(['Cross-Modal Alignment', `${s.min.toFixed(3)} – ${s.max.toFixed(3)} (avg ${s.avg.toFixed(3)})`]);
  }
  if (pqRows.length) {
    const card = document.createElement('div');
    card.className = 'chart-card chart-card-wide';
    card.innerHTML = `
      <h4>🎚️ Phase A Audio & Video Purity</h4>
      <div class="kv-bars">${pqRows
        .map(
          ([k, v]) => `
          <div class="kv-row">
            <span>${escapeHtml(k)}</span><strong class="mono">${escapeHtml(v)}</strong>
          </div>`
        )
        .join('')}</div>`;
    grid.appendChild(card);
  }
}

/* ==========================================================================
   Sample List & Filters
   ========================================================================== */
async function loadSampleList() {
  const params = new URLSearchParams({
    q: $('search-input').value,
    status: $('filter-status').value,
    source: $('filter-source').value,
    qa: $('filter-qa').value,
    sort: $('sort-select').value,
    offset: String(state.offset),
    limit: String(state.limit),
  });
  for (const [k, v] of Object.entries(state.chartFilters)) {
    if (v !== null) params.set(k, String(v));
  }
  const data = await api(`/api/stages/${state.stageId}/samples?${params}`);
  state.items = data.items;
  state.total = data.total;

  $('list-count').textContent = `${data.total} samples`;
  const page = Math.floor(state.offset / state.limit) + 1;
  const pages = Math.max(1, Math.ceil(data.total / state.limit));
  $('page-indicator').textContent = `${page}/${pages}`;
  $('prev-page').disabled = state.offset === 0;
  $('next-page').disabled = state.offset + state.limit >= data.total;

  const list = $('sample-list');
  list.innerHTML = '';
  for (const item of data.items) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = `sample-item ${item.sample_id === state.selectedId ? 'active' : ''}`;
    const thumb = item.thumb_url
      ? `<img class="item-thumb" src="${item.thumb_url}" alt="" loading="lazy" />`
      : '';
    const scoreTxt = item.best_composite_score != null
      ? `<span class="pill ${item.best_composite_score >= 0.65 ? 'pill-emerald' : 'pill-amber'}">${item.best_composite_score.toFixed(2)}</span>`
      : '';
    btn.innerHTML = `
      ${thumb}
      <div class="item-body">
        <div class="item-top">
          <span class="item-id">${escapeHtml(item.sample_id)}</span>
          <span class="dot ${qaDotClass(item.qa.verdict)}" title="QA: ${item.qa.verdict}"></span>
        </div>
        <div class="item-sub">
          <span class="pill ${statusPillClass(item.status)}">${item.status}</span>
          ${scoreTxt}
          <span class="mono">${Number(item.duration_sec || 0).toFixed(1)}s</span>
          ${item.rounds ? `<span class="mono">R${item.rounds - 1}</span>` : ''}
          <span>${escapeHtml(item.source)}</span>
        </div>
      </div>
    `;
    btn.onclick = () => selectSample(item.sample_id);
    list.appendChild(btn);
  }
}

/* ==========================================================================
   Sample Detail View
   ========================================================================== */
async function selectSample(sampleId) {
  stopAudio();
  state.selectedId = sampleId;
  state.showDiff = false;
  document.querySelectorAll('.sample-item').forEach((el, idx) => {
    el.classList.toggle('active', state.items[idx]?.sample_id === sampleId);
  });

  const rec = await api(`/api/stages/${state.stageId}/samples/${sampleId}`);
  state.detail = rec;
  const atts = rec.attempt_history || [];
  state.selectedRoundIdx = rec.best_round_idx ?? (atts.length ? atts[atts.length - 1].round_idx : null);

  $('empty-state').hidden = true;
  $('sample-view').hidden = false;

  // Header
  $('detail-id').textContent = rec.sample_id;
  $('detail-phase-badge').textContent = rec.phase === 'phase_b_generated' ? 'Phase B · Strudel' : 'Phase A · Raw Sample';
  $('detail-phase-badge').className = `pill ${rec.phase === 'phase_b_generated' ? 'pill-emerald' : 'pill-cyan'}`;
  $('detail-status-badge').textContent = rec.status;
  $('detail-status-badge').className = `pill ${statusPillClass(rec.status)}`;
  $('detail-source-badge').textContent = rec.source;

  const subParts = [
    `⏱ ${Number(rec.duration_sec || 0).toFixed(1)}s`,
    rec.est_bpm ? `🥁 ~${Math.round(rec.est_bpm)} BPM` : null,
    rec.genre_hint ? `🎵 ${rec.genre_hint}` : null,
    rec.emotion_label ? `🎭 ${rec.emotion_label}` : null,
    rec.scene_category ? `📍 ${rec.scene_category}` : null,
    rec.total_cost_usd ? `💵 $${rec.total_cost_usd.toFixed(4)}` : null,
  ].filter(Boolean);
  $('detail-submeta').innerHTML = subParts.map((p) => `<span>${escapeHtml(p)}</span>`).join('');

  renderQaBar(rec.qa);
  renderModalityShowcase(rec);
  renderRefinementCard(rec);
  renderMetadataCard(rec);
  await setupAudioPlayer(rec);
}

/* ==========================================================================
   Human QA Review Bar
   ========================================================================== */
function renderQaBar(qa) {
  document.querySelectorAll('.qa-btn').forEach((btn) => {
    btn.classList.toggle('selected', btn.dataset.verdict === qa.verdict);
  });
  const tagsWrap = $('qa-tag-pills');
  tagsWrap.innerHTML = '';
  const activeTags = new Set(qa.tags || []);
  for (const tag of QA_TAGS) {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = `tag-pill ${activeTags.has(tag) ? 'active' : ''}`;
    b.textContent = tag;
    b.onclick = () => {
      if (activeTags.has(tag)) activeTags.delete(tag);
      else activeTags.add(tag);
      saveQa({ verdict: state.detail.qa.verdict, tags: [...activeTags], notes: $('qa-notes').value });
    };
    tagsWrap.appendChild(b);
  }
  $('qa-notes').value = qa.notes || '';
}

async function saveQa(payload) {
  if (!state.detail || state.overview?.read_only) return;
  const saved = await api(`/api/stages/${state.stageId}/samples/${state.detail.sample_id}/review`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  state.detail.qa = saved;
  renderQaBar(saved);
  // Update sidebar dot immediately
  const idx = state.items.findIndex((x) => x.sample_id === state.detail.sample_id);
  if (idx >= 0) {
    state.items[idx].qa = saved;
    const dot = document.querySelectorAll('.sample-item .dot')[idx];
    if (dot) dot.className = `dot ${qaDotClass(saved.verdict)}`;
  }
}

/* ==========================================================================
   Synchronized Dual-Waveform Canvas A/B Audio Player
   ========================================================================== */
async function decodeAudioUrl(url) {
  if (!url) return null;
  if (!state.audioCtx) state.audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  const resp = await fetch(url);
  if (!resp.ok) return null;
  const arr = await resp.arrayBuffer();
  return state.audioCtx.decodeAudioData(arr);
}

function drawWaveform(canvas, buffer, color, playSec, cuts = []) {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth || 720;
  const h = 68;
  canvas.width = w * dpr;
  canvas.height = h * dpr;
  const ctx = canvas.getContext('2d');
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, w, h);

  if (!buffer) {
    ctx.fillStyle = '#475569';
    ctx.font = '12px Inter, sans-serif';
    ctx.fillText('No audio loaded — click "Render Strudel WAV" to synthesize on demand', 12, h / 2 + 4);
    return;
  }

  const data = buffer.getChannelData(0);
  const step = Math.max(1, Math.floor(data.length / w));
  const mid = h / 2;
  ctx.fillStyle = color;
  for (let x = 0; x < w; x++) {
    let min = 1, max = -1;
    const base = x * step;
    for (let i = 0; i < step && base + i < data.length; i++) {
      const v = data[base + i];
      if (v < min) min = v;
      if (v > max) max = v;
    }
    const y1 = mid + min * mid * 0.92;
    const y2 = mid + max * mid * 0.92;
    ctx.fillRect(x, y1, 1, Math.max(1, y2 - y1));
  }

  // Draw PySceneDetect cut pins
  const dur = buffer.duration || 1;
  ctx.strokeStyle = '#f59e0b';
  ctx.lineWidth = 1.5;
  for (const c of cuts) {
    const cx = (c.cut_sec / dur) * w;
    ctx.beginPath();
    ctx.moveTo(cx, 0);
    ctx.lineTo(cx, h);
    ctx.stroke();
  }

  // Draw playhead
  const px = Math.min(w, Math.max(0, (playSec / dur) * w));
  ctx.strokeStyle = '#ffffff';
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(px, 0);
  ctx.lineTo(px, h);
  ctx.stroke();
}

function getCurrentAttempt() {
  const atts = state.detail?.attempt_history || [];
  return atts.find((a) => a.round_idx === state.selectedRoundIdx) || atts[atts.length - 1] || null;
}

async function setupAudioPlayer(rec) {
  const att = getCurrentAttempt();
  const hasAny = Boolean(rec.audio_url || att?.rendered_audio_url || att?.strudel_code);
  $('audio-studio-card').hidden = !hasAny;
  if (!hasAny) return;

  state.bufA = null;
  state.bufB = null;
  state.playOffsetSec = 0;
  state.activeTrack = rec.audio_url ? 'a' : 'b';
  const hasTrackA = Boolean(rec.audio_url);
  const hasTrackB = Boolean(att?.rendered_audio_url || att?.strudel_code);
  document.querySelector('[data-lane="a"]').hidden = !hasTrackA;
  $('btn-track-a').hidden = !hasTrackA;
  $('wave-b-lane').hidden = !hasTrackB;
  $('btn-track-b').hidden = !hasTrackB;
  $('render-ondemand-btn').hidden = !att?.strudel_code || state.overview?.allow_render === false;
  $('toggle-repl-btn').hidden = !att?.strudel_code;
  $('repl-drawer').hidden = true;
  $('render-status-msg').textContent = att?.rendered_audio_url
    ? (window.STATIC_STUDIO_MODE ? '(pre-rendered MP3)' : '(cached)')
    : (att?.strudel_code ? '(not rendered yet)' : '');

  try {
    if (rec.audio_url) state.bufA = await decodeAudioUrl(rec.audio_url);
  } catch (e) { console.warn('Decode A failed', e); }
  try {
    if (att?.rendered_audio_url) state.bufB = await decodeAudioUrl(att.rendered_audio_url);
  } catch (e) { console.warn('Decode B failed', e); }

  updateTrackButtons();
  redrawWaveforms();
}

function updateTrackButtons() {
  $('btn-track-a').classList.toggle('active', state.activeTrack === 'a');
  $('btn-track-b').classList.toggle('active', state.activeTrack === 'b');
  $('btn-track-a').disabled = !state.bufA;
  $('btn-track-b').disabled = !state.bufB;
  document.querySelector('[data-lane="a"]').classList.toggle('active-lane', state.activeTrack === 'a');
  document.querySelector('[data-lane="b"]').classList.toggle('active-lane', state.activeTrack === 'b');
}

function currentPlayTime() {
  if (!state.isPlaying || !state.audioCtx) return state.playOffsetSec;
  return state.playOffsetSec + (state.audioCtx.currentTime - state.startAtCtxTime);
}

function redrawWaveforms() {
  const cuts = state.detail?.scene_cuts || [];
  const t = currentPlayTime();
  const dur = state.bufA?.duration || state.bufB?.duration || state.detail?.duration_sec || 30;
  $('playhead-readout').textContent = `${t.toFixed(1)}s / ${dur.toFixed(1)}s`;
  drawWaveform($('wave-a'), state.bufA, 'rgba(56, 189, 248, 0.78)', t, cuts);
  drawWaveform($('wave-b'), state.bufB, 'rgba(16, 185, 129, 0.80)', t, cuts);

  // Sync big live video monitor + auto-scroll 1 FPS filmstrip alongside audio playhead
  const frames = state.detail?.frame_urls || [];
  if (frames.length) {
    const secIdx = Math.max(0, Math.min(frames.length - 1, Math.floor(t)));
    if (secIdx !== state.lastScrolledSec) {
      state.lastScrolledSec = secIdx;
      const stageImg = $('video-stage-img');
      if (stageImg && frames[secIdx]) {
        stageImg.src = frames[secIdx];
      }
      const stageTime = $('video-stage-time');
      if (stageTime) {
        stageTime.textContent = `Frame ${secIdx}s / ${dur.toFixed(1)}s`;
      }
      const cutBadge = $('video-stage-cut');
      if (cutBadge) {
        const isCut = cuts.some((c) => Math.round(c.cut_sec) === secIdx);
        cutBadge.hidden = !isCut;
      }
      const strip = $('video-filmstrip');
      const frameEls = document.querySelectorAll('.film-frame');
      frameEls.forEach((el, idx) => {
        el.classList.toggle('current', idx === secIdx);
      });
      const activeEl = frameEls[secIdx];
      if (strip && activeEl) {
        const targetLeft = activeEl.offsetLeft - (strip.clientWidth - activeEl.clientWidth) / 2;
        strip.scrollTo({ left: Math.max(0, targetLeft), behavior: 'smooth' });
      }
    }
  }
}

function startAudio(offsetSec = state.playOffsetSec) {
  const buf = state.activeTrack === 'a' ? state.bufA : state.bufB;
  if (!buf) return;
  if (!state.audioCtx) state.audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  if (state.audioCtx.state === 'suspended') state.audioCtx.resume();
  stopSourceOnly();

  const src = state.audioCtx.createBufferSource();
  src.buffer = buf;
  src.connect(state.audioCtx.destination);
  const clamped = Math.max(0, Math.min(offsetSec, Math.max(0, buf.duration - 0.05)));
  state.playOffsetSec = clamped;
  state.startAtCtxTime = state.audioCtx.currentTime;
  state.isPlaying = true;
  state.sourceNode = src;
  src.onended = () => {
    if (state.sourceNode === src && state.isPlaying) {
      state.isPlaying = false;
      state.playOffsetSec = 0;
      $('play-toggle').textContent = '▶ Play (Space)';
      redrawWaveforms();
    }
  };
  src.start(0, clamped);
  $('play-toggle').textContent = '⏸ Pause (Space)';

  const tick = () => {
    redrawWaveforms();
    if (state.isPlaying) state.rafId = requestAnimationFrame(tick);
  };
  state.rafId = requestAnimationFrame(tick);
}

function stopSourceOnly() {
  if (state.rafId) cancelAnimationFrame(state.rafId);
  if (state.sourceNode) {
    try { state.sourceNode.stop(); } catch {}
    state.sourceNode = null;
  }
}

function stopAudio() {
  if (state.isPlaying) state.playOffsetSec = currentPlayTime();
  state.isPlaying = false;
  stopSourceOnly();
  $('play-toggle').textContent = '▶ Play (Space)';
}

function switchTrack(track) {
  if ((track === 'a' && !state.bufA) || (track === 'b' && !state.bufB)) return;
  const wasPlaying = state.isPlaying;
  const t = currentPlayTime();
  stopAudio();
  state.activeTrack = track;
  state.playOffsetSec = t;
  updateTrackButtons();
  redrawWaveforms();
  if (wasPlaying) startAudio(t);
}

/* ==========================================================================
   Modality Showcase (Image / Video Filmstrip / Prompts / VLM Brief / Edits)
   ========================================================================== */
function renderModalityShowcase(rec) {
  const host = $('modality-section');
  host.innerHTML = '';
  state.lastScrolledSec = -1;

  // 1. Synchronized Video Monitor + Auto-Scrolling 1 FPS Filmstrip DIRECTLY below Audio Player
  if (rec.frame_urls && rec.frame_urls.length) {
    const cuts = rec.scene_cuts || [];
    const cutSeconds = new Set(cuts.map((c) => Math.round(c.cut_sec)));
    const card = document.createElement('div');
    card.className = 'card';
    card.style.gridColumn = '1 / -1';
    card.innerHTML = `
      <div class="card-head">
        <h3>🎬 Synchronized 1 FPS Video Monitor (${rec.frame_urls.length} frames · ${cuts.length} PySceneDetect cuts)</h3>
        <span class="muted">Auto-scrolls with audio · Click any frame to jump playhead · Amber = scene cut</span>
      </div>
      <div class="video-stage">
        <img id="video-stage-img" src="${rec.frame_urls[0]}" alt="Current video frame" />
        <div class="video-stage-hud">
          <span id="video-stage-time" class="video-stage-time">Frame 0s / ${Number(rec.duration_sec || 0).toFixed(1)}s</span>
          <span id="video-stage-cut" class="video-stage-cut" ${cutSeconds.has(0) ? '' : 'hidden'}>⚡ SCENE CUT</span>
        </div>
      </div>
      <div id="video-filmstrip" class="filmstrip">${rec.frame_urls
        .map((url, idx) => {
          const isCut = cutSeconds.has(idx);
          return `
            <div class="film-frame ${idx === 0 ? 'current' : ''} ${isCut ? 'has-cut' : ''}" data-sec="${idx}">
              <img src="${url}" alt="t=${idx}s" />
              <span class="film-ts">${idx}s</span>
              ${isCut ? '<span class="cut-pin">CUT</span>' : ''}
            </div>`;
        })
        .join('')}</div>
    `;
    card.querySelectorAll('.film-frame').forEach((el) => {
      el.onclick = () => {
        const s = Number(el.dataset.sec);
        state.playOffsetSec = s;
        state.lastScrolledSec = -1;
        if (state.isPlaying) startAudio(s);
        else redrawWaveforms();
      };
    });
    host.appendChild(card);
  }

  // 2. Phase A Audio & Video Purity Strip (Demucs energy retention, silence holes, harmonicity, M/V ratio, cuts, alignment)
  const pm = rec.prep_metrics || {};
  const purityTiles = [];
  if (pm.clean_energy_retention != null) {
    const pct = (Number(pm.clean_energy_retention) * 100).toFixed(1);
    const removed = ((1 - Number(pm.clean_energy_retention)) * 100).toFixed(1);
    purityTiles.push(['Demucs Retention', `${pct}%`, `${removed}% removed`, Number(pm.clean_energy_retention) >= 0.995]);
  }
  if (pm.quiet_frame_fraction != null) {
    const qPct = (Number(pm.quiet_frame_fraction) * 100).toFixed(1);
    purityTiles.push(['Silence Holes', `${qPct}%`, 'quiet 1s frames', Number(pm.quiet_frame_fraction) <= 0.15]);
  }
  if (pm.harmonic_ratio != null) {
    purityTiles.push(['Harmonicity', Number(pm.harmonic_ratio).toFixed(2), 'HPSS tonal share', Number(pm.harmonic_ratio) >= 0.3]);
  }
  if (pm.music_to_vocal_ratio != null) {
    purityTiles.push(['Music / Vocal', `${Number(pm.music_to_vocal_ratio).toFixed(1)}×`, 'Demucs purity', Number(pm.music_to_vocal_ratio) >= 2.2]);
  }
  const cutsN = (rec.scene_cuts || []).length;
  if (cutsN > 0 || rec.modality === 'video') {
    purityTiles.push(['Scene Cuts', `${cutsN}`, 'PySceneDetect', true]);
  }
  const xSim = pm.video_audio_sim ?? pm.image_audio_sim;
  if (xSim != null) {
    const label = pm.video_audio_sim != null ? 'Video–Audio Sim' : 'Image–Audio Sim';
    purityTiles.push([label, Number(xSim).toFixed(3), 'EmbeddingGemma 2', Number(xSim) >= 0.65]);
  }
  const dbfsVal = pm.music_dbfs ?? pm.rms_dbfs;
  if (dbfsVal != null) {
    purityTiles.push(['Loudness', `${Number(dbfsVal).toFixed(1)} dBFS`, 'active RMS', Number(dbfsVal) >= -28]);
  }
  if (pm.t2m_backend) {
    purityTiles.push(['T2M Model', String(pm.t2m_backend), pm.t2m_batch_size ? `bs=${pm.t2m_batch_size}` : 'open T2M', true]);
  }
  if (purityTiles.length) {
    const card = document.createElement('div');
    card.className = 'card';
    card.style.gridColumn = '1 / -1';
    card.innerHTML = `
      <div class="card-head">
        <h3>🎚️ Phase A Audio & Video Purity Metrics</h3>
        ${pm.scenario_text ? `<span class="muted">Scenario: ${escapeHtml(pm.scenario_text)}</span>` : ''}
      </div>
      <div class="metrics-grid">${purityTiles
        .map(
          ([label, val, sub, good]) => `
          <div class="metric-tile">
            <div class="m-label">${escapeHtml(label)}</div>
            <div class="m-val">${escapeHtml(val)}</div>
            <div class="m-delta ${good ? 'delta-good' : 'delta-bad'}">${escapeHtml(sub)}</div>
          </div>`
        )
        .join('')}</div>
    `;
    host.appendChild(card);
  }

  if (rec.image_url) {
    const card = document.createElement('div');
    card.className = 'card';
    card.innerHTML = `
      <div class="card-head">
        <h3>🖼️ Input Image (${escapeHtml(rec.source)})</h3>
        <div>
          ${rec.emotion_label ? `<span class="pill pill-amber">${escapeHtml(rec.emotion_label)}</span>` : ''}
          ${rec.scene_category ? `<span class="pill pill-cyan">${escapeHtml(rec.scene_category)}</span>` : ''}
          ${rec.prep_metrics?.image_audio_sim != null ? `<span class="pill pill-emerald">Img-Aud ${rec.prep_metrics.image_audio_sim}</span>` : ''}
        </div>
      </div>
      <img class="hero-image" src="${rec.image_url}" alt="Sample input" />
    `;
    host.appendChild(card);
  }

  if (rec.music_brief && Object.keys(rec.music_brief).length) {
    const mb = rec.music_brief;
    const visualSummary = mb.video_summary || mb.image_summary || '';
    const card = document.createElement('div');
    card.className = 'card';
    card.innerHTML = `
      <div class="card-head">
        <h3>🎼 Phase A Music Brief (VLM / Open T2M)</h3>
        <span class="pill pill-cyan">${escapeHtml(mb.genre || rec.genre_hint || '')}</span>
      </div>
      <div class="submeta" style="margin-bottom:8px;">
        ${mb.bpm ? `<span>BPM: <strong>${mb.bpm}</strong></span>` : ''}
        ${mb.key ? `<span>Key: <strong>${escapeHtml(mb.key)}</strong></span>` : ''}
        ${mb.mood ? `<span>Mood: <strong>${escapeHtml(mb.mood)}</strong></span>` : ''}
        ${mb.mix_texture ? `<span>Mix: <strong>${escapeHtml(mb.mix_texture)}</strong></span>` : ''}
      </div>
      ${visualSummary ? `<div class="thinking-box" style="margin-bottom:8px;border-left:3px solid #38bdf8;"><strong>Visual Summary:</strong> ${escapeHtml(visualSummary)}</div>` : ''}
      <div class="thinking-box">${escapeHtml(mb.music_prompt || JSON.stringify(mb, null, 2))}</div>
    `;
    host.appendChild(card);
  }

  const att = getCurrentAttempt();
  if (att?.prompts && att.prompts.length) {
    const card = document.createElement('div');
    card.className = 'card';
    card.innerHTML = `
      <div class="card-head"><h3>💬 Generated Prompt Variations (${att.prompts.length})</h3></div>
      <div class="prompt-cards">${att.prompts
        .map(
          (p) => `
          <div class="prompt-card">
            <span class="pill pill-cyan">${escapeHtml(p.style)}</span>
            <p>${escapeHtml(p.text)}</p>
          </div>`
        )
        .join('')}</div>
    `;
    host.appendChild(card);
  } else if (att?.complementary_text) {
    const card = document.createElement('div');
    card.className = 'card';
    card.innerHTML = `
      <div class="card-head"><h3>💬 Complementary / Director Text</h3></div>
      <div class="prompt-card"><p>${escapeHtml(att.complementary_text)}</p></div>
    `;
    host.appendChild(card);
  }

  if (rec.modality === 'edit' && rec.edit_diff) {
    const card = document.createElement('div');
    card.className = 'card';
    card.style.gridColumn = '1 / -1';
    card.innerHTML = `
      <div class="card-head">
        <h3>🛠️ Multi-Turn Edit Diff (v1 → v2)</h3>
        <span class="pill pill-amber">${escapeHtml(rec.extra?.edit_category || 'edit')}</span>
      </div>
      <div class="diff-block">${rec.edit_diff
        .map((row) => `<div class="diff-line diff-${row.kind}">${escapeHtml(row.text)}</div>`)
        .join('')}</div>
    `;
    host.appendChild(card);
  }
}

/* ==========================================================================
   Refinement Trajectory & Metric Diff Grid
   ========================================================================== */
function renderRefinementCard(rec) {
  const atts = rec.attempt_history || [];
  const card = $('refinement-card');
  if (!atts.length) {
    card.hidden = true;
    return;
  }
  card.hidden = false;

  const tabs = $('round-tabs');
  tabs.innerHTML = '';
  for (const a of atts) {
    const btn = document.createElement('button');
    btn.type = 'button';
    const isBest = rec.best_round_idx === a.round_idx;
    btn.className = `round-tab ${a.round_idx === state.selectedRoundIdx ? 'active' : ''}`;
    const sc = a.diff_metrics?.composite_score != null ? ` · ${a.diff_metrics.composite_score.toFixed(2)}` : '';
    const baseLabel = a.label ? a.label : `Round ${a.round_idx}${isBest ? ' ★' : ''}`;
    btn.textContent = `${baseLabel}${sc}`;
    btn.onclick = async () => {
      state.selectedRoundIdx = a.round_idx;
      renderRefinementCard(rec);
      renderModalityShowcase(rec);
      await setupAudioPlayer(rec);
    };
    tabs.appendChild(btn);
  }

  const att = getCurrentAttempt();
  const prevIdx = atts.findIndex((x) => x.round_idx === att.round_idx) - 1;
  const prevAtt = prevIdx >= 0 ? atts[prevIdx] : null;
  const dm = att.diff_metrics || {};
  const pm = prevAtt?.diff_metrics || null;

  const tileDefs = [
    ['Composite', dm.composite_score, pm?.composite_score, true, ''],
    ['BPM Error', dm.bpm_error_pct, pm?.bpm_error_pct, false, '%'],
    ['Chroma', dm.chroma_cosine_mean, pm?.chroma_cosine_mean, true, ''],
    ['Onset Corr', dm.onset_env_corr, pm?.onset_env_corr, true, ''],
    ['Energy Arc', dm.energy_env_corr, pm?.energy_env_corr, true, ''],
    ['Band L1', dm.band_energy_l1_db, pm?.band_energy_l1_db, false, ' dB'],
    ['CLAP Aud', dm.clap_audio_sim, pm?.clap_audio_sim, true, ''],
    ['MERT Aud', dm.mert_audio_sim, pm?.mert_audio_sim, true, ''],
    ['Cut Sync', dm.cut_onset_delta_ms, pm?.cut_onset_delta_ms, false, ' ms'],
    ['Round Cost', att.cost_usd, null, false, ' USD'],
  ];

  $('round-metrics-grid').innerHTML = tileDefs
    .filter(([, v]) => v != null)
    .map(([label, val, prevVal, higherBetter, unit]) => {
      let deltaHtml = '';
      if (prevVal != null && typeof val === 'number') {
        const d = val - prevVal;
        const good = higherBetter ? d >= 0 : d <= 0;
        deltaHtml = `<div class="m-delta ${good ? 'delta-good' : 'delta-bad'}">${d >= 0 ? '↑' : '↓'} ${Math.abs(d).toFixed(2)}</div>`;
      }
      const formatted = unit === ' USD' ? `$${Number(val).toFixed(4)}` : `${Number(val).toFixed(2)}${unit}`;
      return `<div class="metric-tile"><div class="m-label">${label}</div><div class="m-val">${formatted}</div>${deltaHtml}</div>`;
    })
    .join('');

  $('strudel-code-view').textContent = att.strudel_code || '// (empty)';
  $('strudel-code-view').hidden = state.showDiff;
  $('strudel-diff-view').hidden = !state.showDiff;
  $('toggle-diff-btn').hidden = !att.code_diff_vs_prev?.length;
  $('strudel-diff-view').innerHTML = (att.code_diff_vs_prev || [])
    .map((r) => `<div class="diff-line diff-${r.kind}">${escapeHtml(r.text)}</div>`)
    .join('');

  // Guardrails + audio-leak highlighting inside Thinking Trace
  const gr = att.guardrails || { passed: true, audio_leak_hits: [] };
  $('guardrail-pill').textContent = gr.passed ? '✓ Zero Audio Leak' : `⚠ ${gr.audio_leak_hits.length} Leak Hits`;
  $('guardrail-pill').className = `pill ${gr.passed ? 'pill-emerald' : 'pill-rose'}`;

  let thinkingHtml = escapeHtml(att.thinking || '(no thinking trace)');
  for (const hit of gr.audio_leak_hits || []) {
    const safe = hit.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    thinkingHtml = thinkingHtml.replace(new RegExp(safe, 'gi'), (m) => `<span class="leak-hit">${m}</span>`);
  }
  $('thinking-view').innerHTML = thinkingHtml;

  // Teacher-only Audio Analysis scratchpad (stripped before student packing)
  const aa = att.audio_analysis;
  const aaBox = $('audio-analysis-box');
  if (aa && typeof aa === 'object' && Object.keys(aa).length) {
    aaBox.hidden = false;
    const fields = [
      ['Tempo & Meter', aa.tempo_and_meter],
      ['Key & Progression', aa.key_and_progression],
      ['Audible Stems', Array.isArray(aa.audible_stems) ? aa.audible_stems.join('\n• ') : aa.audible_stems],
      ['Groove & Melody', aa.groove_and_melody],
      ['Mix & Space', aa.mix_and_space],
      ['Section Timeline', aa.section_timeline],
    ].filter(([, v]) => v);
    $('audio-analysis-body').innerHTML = fields
      .map(([k, v]) => {
        const text = k === 'Audible Stems' && Array.isArray(aa.audible_stems) ? `• ${v}` : String(v);
        return `<div class="analysis-row"><strong>${escapeHtml(k)}:</strong> <span>${escapeHtml(text)}</span></div>`;
      })
      .join('');
  } else {
    aaBox.hidden = true;
  }

  if (att.diagnostic_feedback) {
    $('diagnostics-box').hidden = false;
    $('diagnostics-text').textContent = att.diagnostic_feedback;
  } else {
    $('diagnostics-box').hidden = true;
  }
}

/* ==========================================================================
   Structured Metadata & Token/Cost Inspector
   ========================================================================== */
function renderMetadataCard(rec) {
  const att = getCurrentAttempt();
  const u = att?.usage || {};
  const entries = [
    ['Sample ID', rec.sample_id],
    ['Seed ID', rec.seed_id],
    ['Artist ID', rec.artist_id || '—'],
    ['License', rec.license],
    ['Cluster ID', rec.cluster_id ?? '—'],
    ['Duration', `${Number(rec.duration_sec || 0).toFixed(2)}s`],
    ['Intro Trimmed', rec.prep_metrics?.intro_trimmed_sec != null ? `${rec.prep_metrics.intro_trimmed_sec}s` : '—'],
    ['Demucs Retention', rec.prep_metrics?.clean_energy_retention != null ? `${(Number(rec.prep_metrics.clean_energy_retention) * 100).toFixed(1)}%` : '—'],
    ['Silence Holes', rec.prep_metrics?.quiet_frame_fraction != null ? `${(Number(rec.prep_metrics.quiet_frame_fraction) * 100).toFixed(1)}%` : '—'],
    ['Harmonicity', rec.prep_metrics?.harmonic_ratio != null ? Number(rec.prep_metrics.harmonic_ratio).toFixed(3) : '—'],
    ['Demucs M/V Ratio', rec.prep_metrics?.music_to_vocal_ratio ?? '—'],
    ['Scene Cuts', (rec.scene_cuts || []).length || rec.prep_metrics?.num_cuts || '—'],
    ['Cross-Modal Sim', rec.prep_metrics?.video_audio_sim ?? rec.prep_metrics?.image_audio_sim ?? '—'],
    ['T2M Backend', rec.prep_metrics?.t2m_backend ?? '—'],
    ['Teacher Model', att?.model ?? '—'],
    ['Cache Hit', u.cache_hit_ratio != null ? `${Math.round(u.cache_hit_ratio * 100)}%` : '—'],
    ['Tokens (In/Out)', u.total_tokens ? `${u.prompt_tokens} / ${u.output_tokens + (u.thoughts_tokens || 0)}` : '—'],
    ['Total Cost', `$${Number(rec.total_cost_usd || 0).toFixed(5)}`],
  ];
  $('metadata-grid').innerHTML = entries
    .map(([k, v]) => `<div class="meta-kv"><span>${escapeHtml(k)}</span><strong>${escapeHtml(v)}</strong></div>`)
    .join('');
  $('raw-json-view').textContent = JSON.stringify(rec, null, 2);
}

/* ==========================================================================
   Event Wiring & Keyboard Shortcuts
   ========================================================================== */
function bindEvents() {
  $('toggle-analytics').onclick = () => { $('analytics-panel').hidden = !$('analytics-panel').hidden; };
  $('clear-chart-filters').onclick = () => {
    state.chartFilters = { min_score: null, max_score: null, min_dur: null, max_dur: null };
    loadSampleList();
  };
  $('show-shortcuts').onclick = () => $('shortcuts-dialog').showModal();
  $('close-shortcuts').onclick = () => $('shortcuts-dialog').close();

  for (const id of ['search-input', 'filter-status', 'filter-source', 'filter-qa', 'sort-select']) {
    $(id).addEventListener(id === 'search-input' ? 'input' : 'change', () => {
      state.offset = 0;
      loadSampleList();
    });
  }
  $('prev-page').onclick = () => { state.offset = Math.max(0, state.offset - state.limit); loadSampleList(); };
  $('next-page').onclick = () => { state.offset += state.limit; loadSampleList(); };

  document.querySelectorAll('.qa-btn').forEach((btn) => {
    btn.onclick = () => {
      if (!state.detail) return;
      saveQa({ verdict: btn.dataset.verdict, tags: state.detail.qa.tags || [], notes: $('qa-notes').value });
    };
  });
  $('qa-notes').addEventListener('blur', () => {
    if (state.detail) saveQa({ verdict: state.detail.qa.verdict, tags: state.detail.qa.tags || [], notes: $('qa-notes').value });
  });
  $('qa-notes').addEventListener('keydown', (e) => { if (e.key === 'Enter') e.target.blur(); });

  $('play-toggle').onclick = () => (state.isPlaying ? stopAudio() : startAudio());
  $('btn-track-a').onclick = () => switchTrack('a');
  $('btn-track-b').onclick = () => switchTrack('b');

  // Click-to-seek on either waveform canvas
  for (const laneId of ['wave-a', 'wave-b']) {
    $(laneId).addEventListener('click', (e) => {
      const rect = e.target.getBoundingClientRect();
      const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
      const dur = state.bufA?.duration || state.bufB?.duration || state.detail?.duration_sec || 30;
      const targetSec = frac * dur;
      state.playOffsetSec = targetSec;
      if (state.isPlaying) startAudio(targetSec);
      else redrawWaveforms();
    });
  }

  $('render-ondemand-btn').onclick = async () => {
    const att = getCurrentAttempt();
    if (!state.detail || !att) return;
    $('render-ondemand-btn').disabled = true;
    $('render-status-msg').textContent = '(rendering via Node Superdough…)';
    try {
      const res = await api(`/api/stages/${state.stageId}/samples/${state.detail.sample_id}/render`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ round_idx: att.round_idx }),
      });
      att.rendered_audio_url = res.audio_url;
      state.bufB = await decodeAudioUrl(res.audio_url);
      $('render-status-msg').textContent = `(RMS ${res.stats.rms_dbfs} dBFS · ${res.stats.render_ms}ms)`;
      updateTrackButtons();
      redrawWaveforms();
      switchTrack('b');
    } catch (err) {
      $('render-status-msg').textContent = `(render failed: ${err.message})`;
    } finally {
      $('render-ondemand-btn').disabled = false;
    }
  };

  $('toggle-repl-btn').onclick = () => {
    const att = getCurrentAttempt();
    const drawer = $('repl-drawer');
    drawer.hidden = !drawer.hidden;
    if (!drawer.hidden && att?.strudel_code) {
      const encoded = btoa(unescape(encodeURIComponent(att.strudel_code)));
      $('repl-iframe').src = `https://strudel.cc/#${encoded}`;
    }
  };

  $('toggle-diff-btn').onclick = () => {
    state.showDiff = !state.showDiff;
    $('strudel-code-view').hidden = state.showDiff;
    $('strudel-diff-view').hidden = !state.showDiff;
  };
  $('copy-code-btn').onclick = () => {
    const att = getCurrentAttempt();
    if (att?.strudel_code) navigator.clipboard.writeText(att.strudel_code);
  };
  $('toggle-raw-json').onclick = () => { $('raw-json-view').hidden = !$('raw-json-view').hidden; };

  let resizeTimer = null;
  window.addEventListener('resize', () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => redrawWaveforms(), 80);
  });

  // Global Keyboard Shortcuts
  window.addEventListener('keydown', (e) => {
    if (['INPUT', 'TEXTAREA', 'SELECT'].includes(document.activeElement?.tagName)) return;
    if (e.key === '?') {
      const dlg = $('shortcuts-dialog');
      dlg.open ? dlg.close() : dlg.showModal();
    } else if (e.key === 'j' || e.key === 'k') {
      const idx = state.items.findIndex((x) => x.sample_id === state.selectedId);
      const next = e.key === 'j' ? idx + 1 : idx - 1;
      if (next >= 0 && next < state.items.length) selectSample(state.items[next].sample_id);
    } else if (e.key === ' ') {
      e.preventDefault();
      state.isPlaying ? stopAudio() : startAudio();
    } else if (e.key === 'a') {
      switchTrack('a');
    } else if (e.key === 'b') {
      switchTrack('b');
    } else if (e.key === '1' && !state.overview?.read_only) {
      document.querySelector('.qa-approve')?.click();
    } else if (e.key === '2' && !state.overview?.read_only) {
      document.querySelector('.qa-flag')?.click();
    } else if (e.key === '3' && !state.overview?.read_only) {
      document.querySelector('.qa-reject')?.click();
    }
  });
}

(async function init() {
  bindEvents();
  await loadOverview();
  await selectStage(state.stageId);
})();
