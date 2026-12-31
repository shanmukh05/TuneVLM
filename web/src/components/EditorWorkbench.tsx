"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import {
  Check,
  Code2,
  Columns2,
  Copy,
  Cpu,
  Download,
  ExternalLink,
  GitCompare,
  History,
  Layers,
  Loader2,
  Pause,
  Play,
  Repeat,
  Square,
  User,
  X,
  Zap,
} from "lucide-react";
import { buildStrudelCcUrl } from "@/lib/strudel-parse";
import type { EditorView, StudioSession } from "@/lib/types";

interface EditorWorkbenchProps {
  session: StudioSession;
  takeIdx: number;
  candIdx: number;
  editorView: EditorView;
  renderState?: "idle" | "rendering" | "ready" | "error";
  activeTrackId: "mix" | string;
  diffMode: boolean;
  notesOpen: boolean;
  historyOpen: boolean;
  playing: boolean;
  loop: boolean;
  playTime: number;
  onSelectTake: (idx: number, openDiff?: boolean) => void;
  onSelectCand: (idx: number) => void;
  onSelectView: (view: EditorView) => void;
  onToggleDiff: () => void;
  onToggleNotes: () => void;
  onToggleHistory: () => void;
  onTogglePlayMix: () => void;
  onTogglePlayStem: (stemId: string) => void;
  onToggleLoop: () => void;
  onSeek: (timeSec: number) => void;
  onOpenExport: () => void;
}

function formatTime(sec: number) {
  const rounded = Math.max(0, Math.floor(sec));
  const m = Math.floor(rounded / 60);
  const s = String(rounded % 60).padStart(2, "0");
  return `${m}:${s}`;
}

function formatTimePrecise(sec: number) {
  const m = Math.floor(sec / 60);
  const s = (sec % 60).toFixed(1).padStart(4, "0");
  return `${m}:${s}`;
}

/**
 * Exact TuneLM real PCM min/max waveform painter.
 * Renders crisp 1px vertical min-to-max spikes over a subtle center hairline.
 */
function RealWaveformCanvas({
  peaks,
  color,
  cuts,
  duration,
}: {
  peaks?: number[];
  color: string;
  cuts?: number[];
  duration: number;
}) {
  const ref = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = ref.current;
    if (!canvas || !peaks || peaks.length < 2) return;
    const width = 800;
    const height = 96;
    if (canvas.width !== width) canvas.width = width;
    if (canvas.height !== height) canvas.height = height;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    ctx.clearRect(0, 0, width, height);
    const mid = height / 2;
    const scale = mid * 0.84;

    // Subtle center baseline (exact TuneLM alpha 0.17)
    ctx.fillStyle = color;
    ctx.globalAlpha = 0.18;
    ctx.fillRect(0, mid - 0.75, width, 1.5);

    // Continuous 1px real PCM min/max waveform envelope
    const buckets = Math.floor(peaks.length / 2);
    ctx.globalAlpha = 0.9;
    for (let x = 0; x < width; x++) {
      const b = Math.min(buckets - 1, Math.floor((x / width) * buckets));
      const mn = (peaks[b * 2] ?? 0) / 100;
      const mx = (peaks[b * 2 + 1] ?? 0) / 100;
      const top = mid - mx * scale;
      const h = Math.max(0, (mx - mn) * scale);
      if (h > 0.35) {
        ctx.fillRect(x, top, 1.15, Math.max(1.2, h));
      }
    }

    // Subtle amber video scene-cut hairlines
    if (cuts && cuts.length > 0 && duration > 0) {
      ctx.globalAlpha = 0.48;
      ctx.fillStyle = "#d49a3a";
      for (const ct of cuts) {
        const cx = (ct / duration) * width;
        ctx.fillRect(cx, 0, 1.5, height);
      }
    }
    ctx.globalAlpha = 1;
  }, [peaks, color, cuts, duration]);

  if (!peaks || peaks.length < 2) return null;

  return (
    <canvas
      ref={ref}
      className="pointer-events-none absolute inset-0 h-full w-full"
    />
  );
}

function renderSyntaxTokens(line: string) {
  if (/^\s*\/\//.test(line)) {
    return <span className="italic text-[#8d9382]">{line}</span>;
  }
  const parts = line.split(
    /("(?:[^"\\]|\\.)*"|\b(?:const|setcpm|arrange|stack|note|s|silence)\b|\b\d+(?:\.\d+)?\b)/g,
  );
  return parts.map((part, i) => {
    if (/^"/.test(part)) {
      return (
        <span key={i} className="text-[#8cc99b]">
          {part}
        </span>
      );
    }
    if (/^(const|setcpm|arrange|stack|note|s|silence)$/.test(part)) {
      return (
        <span key={i} className="font-semibold text-[#e88961]">
          {part}
        </span>
      );
    }
    if (/^\d+(?:\.\d+)?$/.test(part)) {
      return (
        <span key={i} className="text-[#e3b868]">
          {part}
        </span>
      );
    }
    return <span key={i}>{part}</span>;
  });
}

export function EditorWorkbench({
  session,
  takeIdx,
  candIdx,
  editorView,
  renderState = "idle",
  activeTrackId,
  diffMode,
  notesOpen,
  historyOpen,
  playing,
  loop,
  playTime,
  onSelectTake,
  onSelectCand,
  onSelectView,
  onToggleDiff,
  onToggleNotes,
  onToggleHistory,
  onTogglePlayMix,
  onTogglePlayStem,
  onToggleLoop,
  onSeek,
  onOpenExport,
}: EditorWorkbenchProps) {
  const [copied, setCopied] = useState(false);
  const [draggingScrub, setDraggingScrub] = useState(false);
  const scrubRef = useRef<HTMLDivElement | null>(null);

  const take = session.takes[Math.min(takeIdx, session.takes.length - 1)];
  const canDiff = session.takes.length > 1;
  const playheadPct = Math.min(
    100,
    Math.max(0, (playTime / Math.max(session.duration, 0.1)) * 100),
  );
  const liveCode = take.code;
  const cycles = Math.max(1, (session.duration * session.bpm) / 240);
  const stepPct = `${100 / cycles}%`;
  const stemPlaying = playing && activeTrackId !== "mix";
  const mixPlaying = playing && activeTrackId === "mix";

  const diffRows = useMemo(() => {
    if (!diffMode || !canDiff) return null;
    const baseTake =
      takeIdx === 0 ? session.takes[0] : session.takes[Math.max(0, takeIdx - 1)];
    const targetTake = takeIdx === 0 ? session.takes[1] : take;
    const baseLines = baseTake.code.split("\n");
    const targetLines = targetTake.code.split("\n");
    const baseSet = new Set(baseLines);
    const targetSet = new Set(targetLines);

    const out: Array<{ kind: "same" | "add" | "del"; text: string }> = [];
    for (const line of targetLines) {
      out.push({ kind: baseSet.has(line) ? "same" : "add", text: line });
    }
    for (const line of baseLines) {
      if (!targetSet.has(line) && line.trim()) {
        out.push({ kind: "del", text: line });
      }
    }
    return {
      title: `Diff: ${baseTake.id} → ${targetTake.id}`,
      rows: out,
    };
  }, [diffMode, canDiff, takeIdx, session, take]);

  const effectiveView: EditorView =
    diffMode && editorView === "mixer" ? "split" : editorView;

  const videoCutTimes =
    session.id === "video" ? (session.cuts ?? []).map((c) => c.t) : undefined;

  function seekFromPointer(clientX: number) {
    const el = scrubRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    if (!rect.width) return;
    const pct = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
    onSeek(pct * session.duration);
  }

  return (
    <section className="studio-card overflow-hidden rounded-2xl">
      {/* ROW A: HISTORY, DIFF, TELEMETRY, VIEW, NOTES, STRUDEL.CC & EXPORT */}
      <div className="flex flex-wrap items-center justify-between gap-2.5 border-b border-[var(--line)] bg-[var(--panel-recessed)] px-3.5 py-2.5">
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={onToggleHistory}
            className={`inline-flex items-center gap-1.5 rounded-xl border px-2.5 py-1.5 text-xs font-semibold transition-colors ${
              historyOpen
                ? "border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]"
                : "border-[var(--line)] bg-[var(--panel)] text-[var(--ink)] hover:border-[var(--accent)]"
            }`}
          >
            <History className="h-3.5 w-3.5" />
            <span>
              {take.label} · History ({session.takes.length})
            </span>
          </button>

          <button
            type="button"
            disabled={!canDiff}
            onClick={onToggleDiff}
            className={`inline-flex items-center gap-1.5 rounded-xl border px-2.5 py-1.5 text-xs font-semibold transition-colors ${
              !canDiff
                ? "cursor-not-allowed border-[var(--line)] bg-[var(--panel)] text-[var(--muted)] opacity-45"
                : diffMode
                  ? "border-[var(--accent)] bg-[var(--accent)] text-[var(--accent-ink)]"
                  : "border-[var(--line)] bg-[var(--panel)] text-[var(--ink)] hover:border-[var(--accent)]"
            }`}
          >
            <GitCompare className="h-3.5 w-3.5" />
            <span>Diff</span>
          </button>

          {renderState === "rendering" && (
            <span className="inline-flex items-center gap-1.5 rounded-xl border border-[var(--line)] bg-[var(--panel)] px-2.5 py-1 font-mono text-[11px] text-[var(--muted)]">
              <Loader2 className="h-3 w-3 animate-spin text-[var(--accent)]" />
              <span>Rendering stems…</span>
            </span>
          )}
        </div>

        <div className="ml-auto flex items-center gap-1.5">
          <div className="flex items-center gap-0.5 rounded-xl border border-[var(--line)] bg-[var(--panel-recessed)] p-0.5">
            {(
              [
                { id: "mixer", label: "Mixer", Icon: Layers },
                { id: "split", label: "Split", Icon: Columns2 },
                { id: "code", label: "Code", Icon: Code2 },
              ] as const
            ).map(({ id, label, Icon }) => (
              <button
                key={id}
                type="button"
                onClick={() => onSelectView(id)}
                className={`inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1 text-xs font-semibold transition-colors ${
                  editorView === id
                    ? "bg-[var(--accent)] text-[var(--accent-ink)]"
                    : "text-[var(--ink-soft)] hover:text-[var(--accent)]"
                }`}
              >
                <Icon className="h-3.5 w-3.5" />
                <span className="hidden sm:inline">{label}</span>
              </button>
            ))}
          </div>

          <button
            type="button"
            onClick={onToggleNotes}
            className={`inline-flex items-center gap-1.5 rounded-xl border px-2.5 py-1.5 text-xs font-semibold transition-colors ${
              notesOpen
                ? "border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]"
                : "border-[var(--line)] bg-[var(--panel)] text-[var(--ink)] hover:border-[var(--accent)]"
            }`}
          >
            <Cpu className="h-3.5 w-3.5" />
            <span className="hidden sm:inline">Notes</span>
          </button>

          <a
            href={buildStrudelCcUrl(liveCode)}
            target="_blank"
            rel="noreferrer"
            title="Open this Strudel code live in strudel.cc"
            className="inline-flex items-center gap-1.5 rounded-xl border border-[var(--line)] bg-[var(--panel)] px-2.5 py-1.5 text-xs font-semibold text-[var(--ink)] transition-colors hover:border-[var(--accent)] hover:text-[var(--accent)]"
          >
            <ExternalLink className="h-3.5 w-3.5" />
            <span className="hidden lg:inline">Strudel.cc</span>
          </a>

          <button
            type="button"
            onClick={onOpenExport}
            className="inline-flex items-center gap-1.5 rounded-xl border border-[var(--line)] bg-[var(--panel)] px-2.5 py-1.5 text-xs font-semibold text-[var(--ink)] transition-colors hover:border-[var(--accent)] hover:text-[var(--accent)]"
          >
            <Download className="h-3.5 w-3.5" />
            <span className="hidden sm:inline">Export</span>
          </button>
        </div>
      </div>

      {/* ACTIVE REQUEST STRIP & EXPANDABLE EDIT HISTORY LOG */}
      <div className="border-b border-[var(--line)] bg-[#141411]">
        <button
          type="button"
          onClick={onToggleHistory}
          className="flex w-full items-center justify-between gap-3 px-3.5 py-2 text-left transition-colors hover:bg-[var(--panel-recessed)]/50"
        >
          <div className="flex min-w-0 items-center gap-2 text-xs">
            <User className="h-3.5 w-3.5 shrink-0 text-[var(--muted)]" />
            <span className="shrink-0 rounded-md border border-[var(--line)] bg-[var(--panel)] px-1.5 py-0.5 font-mono text-[11px] font-semibold text-[var(--accent)]">
              {takeIdx === 0 ? `${take.label} · Initial` : `${take.label} · Edit`}
            </span>
            <span className="truncate text-[var(--ink)]">{take.request}</span>
          </div>
          <span className="shrink-0 font-mono text-[11px] text-[var(--muted)]">
            {historyOpen
              ? "Hide"
              : session.takes.length > 1
                ? `${session.takes.length} turns`
                : "1 turn"}
          </span>
        </button>

        {historyOpen && (
          <div className="space-y-1.5 border-t border-[var(--line)] bg-[var(--panel-recessed)]/45 px-3.5 pt-2 pb-3">
            {session.takes.map((tk, idx) => {
              const active = idx === takeIdx;
              return (
                <div
                  key={tk.id}
                  onClick={() => onSelectTake(idx)}
                  className={`flex cursor-pointer items-center justify-between gap-3 rounded-xl border px-3 py-2 transition-colors ${
                    active
                      ? "border-[var(--accent)] bg-[var(--panel)]"
                      : "border-[var(--line)] bg-[#11110f] hover:border-[var(--accent)]"
                  }`}
                >
                  <div className="flex min-w-0 items-center gap-2.5">
                    <span
                      className={`shrink-0 rounded-md px-1.5 py-0.5 font-mono text-xs font-bold ${
                        active
                          ? "bg-[var(--accent)] text-[var(--accent-ink)]"
                          : "bg-[var(--panel-recessed)] text-[var(--ink-soft)]"
                      }`}
                    >
                      {tk.label}
                    </span>
                    <div className="min-w-0">
                      <div className="truncate text-xs font-medium text-[var(--ink)]">
                        {tk.request}
                      </div>
                      <div className="font-mono text-[11px] text-[var(--muted)]">
                        {idx === 0 ? "Initial prompt" : `Revision turn ${idx}`} ·{" "}
                        {tk.stems.length} stems
                      </div>
                    </div>
                  </div>
                  {idx > 0 ? (
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        onSelectTake(idx, true);
                      }}
                      className="shrink-0 rounded-lg border border-[var(--line)] bg-[var(--panel)] px-2 py-1 text-xs font-semibold text-[var(--ink-soft)] hover:border-[var(--accent)] hover:text-[var(--accent)]"
                    >
                      View Diff
                    </button>
                  ) : (
                    <span className="shrink-0 font-mono text-[11px] text-[var(--muted)]">
                      Base
                    </span>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </div>

      {/* COLLAPSIBLE GEMMA 4 CONDUCTOR NOTES DRAWER */}
      {notesOpen && (
        <div className="border-b border-[var(--line)] bg-[#10100e]">
          <div className="flex items-center justify-between gap-2 border-b border-[var(--line)] px-4 py-2">
            <div className="flex items-center gap-2 text-xs font-semibold text-[var(--ink)]">
              <span className="h-2 w-2 rounded-full bg-[var(--accent)]" />
              <span>Gemma 4 Composition Notes</span>
              <span className="font-mono text-[11px] text-[var(--muted)]">
                &lt;|channel&gt;thought
              </span>
            </div>
            <button
              type="button"
              onClick={onToggleNotes}
              className="rounded p-1 text-[var(--muted)] hover:text-[var(--ink)]"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
          <p className="whitespace-pre-wrap px-4 py-3 font-mono text-xs leading-relaxed text-[var(--ink-soft)]">
            {take.thought}
          </p>
        </div>
      )}

      {/* ROW B: CLEAN TRANSPORT BAR */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--line)] bg-[var(--panel)] px-3.5 py-2.5">
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={onTogglePlayMix}
            className="inline-flex h-9 items-center gap-2 rounded-xl bg-[var(--accent)] px-4 text-xs font-semibold text-[var(--accent-ink)] shadow-sm transition-colors hover:bg-[var(--accent-hover)]"
          >
            {mixPlaying ? (
              <Pause className="h-3.5 w-3.5 fill-current" />
            ) : (
              <Play className="h-3.5 w-3.5 fill-current" />
            )}
            <span>{mixPlaying ? "Stop mix" : "Play mix"}</span>
          </button>

          <div className="mono-nums rounded-xl border border-[var(--line)] bg-[var(--paper)] px-2.5 py-1.5 font-mono text-xs text-[var(--ink)]">
            <span>{formatTimePrecise(playTime)}</span>
            <span className="text-[var(--muted)]"> / </span>
            <span className="text-[var(--muted)]">
              {formatTimePrecise(session.duration)}
            </span>
          </div>

          <button
            type="button"
            onClick={onToggleLoop}
            className={`inline-flex h-9 items-center gap-1.5 rounded-xl border px-2.5 text-xs font-semibold transition-colors ${
              loop
                ? "border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]"
                : "border-[var(--line)] bg-[var(--paper)] text-[var(--muted)]"
            }`}
          >
            <Repeat className="h-3.5 w-3.5" />
            <span className="hidden sm:inline">Loop</span>
          </button>
        </div>

        <div className="flex flex-wrap items-center gap-2 font-mono text-xs text-[var(--muted)]">
          {take.decodeTokPerSec && (
            <span
              title={
                take.ttftMs
                  ? `Decode speed: ${take.decodeTokPerSec} tok/s · TTFT: ${take.ttftMs}ms${take.outputTokens ? ` · ${take.outputTokens} tokens` : ""}`
                  : `Decode speed: ${take.decodeTokPerSec} tok/s`
              }
              className="inline-flex items-center gap-1 rounded-lg border border-[var(--sage)]/35 bg-[var(--sage)]/10 px-2.5 py-1 text-[var(--sage)]"
            >
              <Zap className="h-3 w-3" />
              <span className="mono-nums font-semibold">
                {take.decodeTokPerSec} tok/s
              </span>
              {take.ttftMs ? (
                <span className="hidden text-[11px] opacity-80 sm:inline">
                  · {take.ttftMs}ms TTFT
                </span>
              ) : null}
            </span>
          )}
          <span className="rounded-lg border border-[var(--line)] bg-[var(--paper)] px-2.5 py-1 text-[var(--ink-soft)]">
            {session.bpm} BPM
          </span>
          <span className="hidden rounded-lg border border-[var(--line)] bg-[var(--paper)] px-2.5 py-1 sm:inline-block">
            {take.mixPeaks
              ? `${take.cycles ?? 16} cycles · ${take.stems.length} ${take.stems.length === 1 ? "stem" : "stems"}`
              : renderState === "rendering"
                ? "Separating stems…"
                : `${take.cycles ?? 16} cycles`}
          </span>
        </div>
      </div>

      {/* EDITOR BODY: TUNELM-STYLE MULTI-STEM REAL WAVEFORM TIMELINE + STRUDEL CODE */}
      <div className="grid grid-cols-1 lg:grid-cols-12">
        {effectiveView !== "code" && (
          <div
            className={`${
              effectiveView === "mixer" ? "lg:col-span-12" : "lg:col-span-7"
            } min-w-0 p-3.5`}
          >
            {/* Unified TuneLM DAW Timeline Container */}
            <div className="relative overflow-hidden rounded-xl border border-[var(--line)] bg-[#131310]">
              {/* Top Ruler Row */}
              <div className="grid grid-cols-[156px_minmax(0,1fr)] border-b border-[var(--line)] bg-[#171713] sm:grid-cols-[190px_minmax(0,1fr)]">
                <div className="flex items-center px-3 py-1.5 font-mono text-[10px] font-semibold uppercase tracking-wider text-[var(--muted)]">
                  <span>Tracks</span>
                </div>
                <div className="relative h-7 border-l border-[var(--line)] font-mono text-[10px] text-[var(--muted)] select-none">
                  {[0, 1, 2, 3, 4].map((i) => (
                    <span
                      key={i}
                      className={`absolute top-1.5 ${
                        i === 0
                          ? "left-2"
                          : i === 4
                            ? "right-2"
                            : "-translate-x-1/2"
                      }`}
                      style={
                        i > 0 && i < 4
                          ? { left: `${(i / 4) * 100}%` }
                          : undefined
                      }
                    >
                      {formatTime((session.duration * i) / 4)}
                    </span>
                  ))}
                </div>
              </div>

              {/* Arrangement Section Ribbon (aligned 1:1 with waveforms) */}
              {(session.sections?.length ?? 0) > 0 && (
                <div className="grid grid-cols-[156px_minmax(0,1fr)] border-b border-[var(--line)] bg-[#141411] sm:grid-cols-[190px_minmax(0,1fr)]">
                  <div className="flex items-center px-3 py-1 font-mono text-[9px] uppercase tracking-wider text-[var(--muted)]/80">
                    <span>Form</span>
                  </div>
                  <div className="relative h-6 border-l border-[var(--line)] select-none">
                    {(session.sections ?? []).map((sec, idx) => {
                      const pct =
                        (playTime / Math.max(session.duration, 0.1)) * 100;
                      const isCurrent =
                        pct >= sec.startPct && pct < sec.endPct;
                      return (
                        <button
                          key={`${sec.name}-${idx}`}
                          type="button"
                          onClick={() =>
                            onSeek((sec.startPct / 100) * session.duration)
                          }
                          title={`${sec.name} (${sec.bars}) — ${sec.desc}`}
                          style={{
                            left: `${sec.startPct}%`,
                            width: `${Math.max(4, sec.endPct - sec.startPct)}%`,
                          }}
                          className={`absolute top-0 bottom-0 z-20 flex items-center truncate px-2 text-left font-mono text-[10px] transition-colors ${
                            idx > 0
                              ? "border-l border-dashed border-[var(--ink)]/30"
                              : ""
                          } ${
                            isCurrent
                              ? "bg-[var(--accent-soft)] font-semibold text-[var(--accent)]"
                              : "text-[var(--muted)] hover:bg-white/[0.04] hover:text-[var(--ink)]"
                          }`}
                        >
                          <span className="truncate">{sec.name}</span>
                        </button>
                      );
                    })}
                  </div>
                </div>
              )}

              {/* Lane 0: FULL MIX (TuneLM style taller top master lane) */}
              <div
                className={`grid grid-cols-[156px_minmax(0,1fr)] border-b border-[var(--line)] transition-opacity sm:grid-cols-[190px_minmax(0,1fr)] ${
                  stemPlaying ? "opacity-45" : "opacity-100"
                }`}
              >
                <div className="flex min-w-0 items-center gap-2 bg-[#161512] px-3 py-2">
                  <span className="h-2 w-2 shrink-0 rounded-full bg-[#e05a2b]" />
                  <span className="min-w-0 flex-1 truncate text-xs font-bold text-[var(--ink)]">
                    Full mix
                  </span>
                  <button
                    type="button"
                    onClick={onTogglePlayMix}
                    title={mixPlaying ? "Stop full mix" : "Play full mix"}
                    aria-label={mixPlaying ? "Stop full mix" : "Play full mix"}
                    aria-pressed={mixPlaying}
                    className={`flex h-6 w-6 shrink-0 items-center justify-center rounded-md border transition-colors ${
                      mixPlaying
                        ? "border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]"
                        : "border-[var(--line-strong)] bg-[var(--panel)] text-[var(--ink-soft)] hover:border-[var(--accent)] hover:text-[var(--accent)]"
                    }`}
                  >
                    {mixPlaying ? (
                      <Square className="h-2.5 w-2.5 fill-current" />
                    ) : (
                      <Play className="h-2.5 w-2.5 fill-current" />
                    )}
                  </button>
                </div>

                <div
                  className="relative h-14 overflow-hidden border-l border-[var(--line)]"
                  style={{
                    backgroundImage: `repeating-linear-gradient(to right, rgba(240, 237, 230, 0.07) 0 1px, transparent 1px ${stepPct})`,
                    backgroundColor: "rgba(224, 90, 43, 0.08)",
                  }}
                >
                  <RealWaveformCanvas
                    peaks={take.mixPeaks}
                    color="#d96b43"
                    cuts={videoCutTimes}
                    duration={session.duration}
                  />
                  {!take.mixPeaks && (
                    <span className="pointer-events-none absolute inset-0 flex items-center px-3 font-mono text-[10px] text-[var(--muted)]">
                      {renderState === "error"
                        ? "Waveform unavailable"
                        : "Rendering waveform…"}
                    </span>
                  )}
                </div>
              </div>

              {/* Scrollable Individual Stem Lanes (keeps Full mix + Ruler pinned on top) */}
              <div className="relative max-h-[280px] overflow-y-auto">
                {!take.mixPeaks && renderState === "rendering" ? (
                  Array.from({ length: 4 }).map((_, idx) => (
                    <div
                      key={`skeleton-${idx}`}
                      className="grid grid-cols-[156px_minmax(0,1fr)] border-b border-[var(--line)] last:border-b-0 sm:grid-cols-[190px_minmax(0,1fr)]"
                    >
                      <div className="flex items-center gap-2 bg-[#141411] px-3 py-2.5">
                        <span className="h-2 w-2 shrink-0 rounded-full bg-[var(--line-strong)] animate-pulse" />
                        <span className="h-2.5 w-24 rounded bg-[var(--panel-recessed)] animate-pulse" />
                      </div>
                      <div
                        className="relative flex h-11 items-center border-l border-[var(--line)] px-3"
                        style={{
                          backgroundImage: `repeating-linear-gradient(to right, rgba(240, 237, 230, 0.05) 0 1px, transparent 1px ${stepPct})`,
                        }}
                      >
                        <div className="h-1.5 w-full rounded-full bg-[var(--panel-recessed)]/70 animate-pulse" />
                      </div>
                    </div>
                  ))
                ) : (
                  take.stems.map((stem) => {
                  const isThisPlaying = playing && activeTrackId === stem.id;
                  const dimmed = stemPlaying && !isThisPlaying;
                  return (
                    <div
                      key={stem.id}
                      className={`grid grid-cols-[156px_minmax(0,1fr)] border-b border-[var(--line)] last:border-b-0 transition-opacity sm:grid-cols-[190px_minmax(0,1fr)] ${
                        dimmed ? "opacity-40" : "opacity-100"
                      }`}
                    >
                      <div className="flex min-w-0 items-center gap-2 bg-[#141411] px-3 py-1.5">
                        <span
                          className="h-2 w-2 shrink-0 rounded-full"
                          style={{ backgroundColor: stem.color }}
                        />
                        <span
                          title={`${stem.name} (${stem.sound})`}
                          className="min-w-0 flex-1 truncate text-xs font-semibold text-[var(--ink)]"
                        >
                          {stem.name}
                        </span>
                        <button
                          type="button"
                          onClick={() => onTogglePlayStem(stem.id)}
                          title={
                            isThisPlaying
                              ? `Stop ${stem.name}`
                              : `Solo ${stem.name}`
                          }
                          aria-label={
                            isThisPlaying
                              ? `Stop ${stem.name}`
                              : `Solo ${stem.name}`
                          }
                          aria-pressed={isThisPlaying}
                          className={`flex h-6 w-6 shrink-0 items-center justify-center rounded-md border transition-colors ${
                            isThisPlaying
                              ? "border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]"
                              : "border-[var(--line-strong)] bg-[var(--panel)] text-[var(--ink-soft)] hover:border-[var(--accent)] hover:text-[var(--accent)]"
                          }`}
                        >
                          {isThisPlaying ? (
                            <Square className="h-2.5 w-2.5 fill-current" />
                          ) : (
                            <Play className="h-2.5 w-2.5 fill-current" />
                          )}
                        </button>
                      </div>

                      <div
                        className="relative h-11 overflow-hidden border-l border-[var(--line)]"
                        style={{
                          backgroundImage: `repeating-linear-gradient(to right, rgba(240, 237, 230, 0.06) 0 1px, transparent 1px ${stepPct})`,
                          backgroundColor: stem.tint,
                        }}
                      >
                        <RealWaveformCanvas
                          peaks={stem.peaks}
                          color={stem.color}
                          cuts={videoCutTimes}
                          duration={session.duration}
                        />
                        {!stem.peaks ? (
                          <span className="pointer-events-none absolute inset-0 flex items-center px-3 font-mono text-[10px] text-[var(--muted)]">
                            {renderState === "error"
                              ? "Waveform unavailable"
                              : "Rendering waveform…"}
                          </span>
                        ) : stem.peaks.every((p) => p === 0) ? (
                          <span className="pointer-events-none absolute inset-0 flex items-center px-3 font-mono text-[10px] text-[var(--muted)]">
                            Silent in preview window
                          </span>
                        ) : null}
                      </div>
                    </div>
                  );
                })
                )}
              </div>

              {/* Vertical Arrangement Section Separation Lines across Full Mix + All Stems */}
              {(session.sections?.length ?? 0) > 1 && (
                <div className="pointer-events-none absolute top-[52px] right-0 bottom-0 left-[156px] z-[5] sm:left-[190px]">
                  {(session.sections ?? []).slice(1).map((sec, idx) => (
                    <div
                      key={`sep-${sec.name}-${idx}`}
                      style={{ left: `${sec.startPct}%` }}
                      className="absolute top-0 bottom-0 border-l border-dashed border-[var(--ink)]/35"
                    />
                  ))}
                </div>
              )}

              {/* Unified TuneLM Drag-to-Scrub Overlay & Playhead with Top Cap */}
              <div
                ref={scrubRef}
                role="slider"
                tabIndex={0}
                aria-label="Timeline playhead"
                aria-valuemin={0}
                aria-valuemax={Math.round(session.duration)}
                aria-valuenow={Math.round(playTime)}
                onPointerDown={(e) => {
                  if (e.button !== 0) return;
                  e.currentTarget.setPointerCapture(e.pointerId);
                  setDraggingScrub(true);
                  seekFromPointer(e.clientX);
                }}
                onPointerMove={(e) => {
                  if (!draggingScrub) return;
                  seekFromPointer(e.clientX);
                }}
                onPointerUp={(e) => {
                  if (!draggingScrub) return;
                  setDraggingScrub(false);
                  seekFromPointer(e.clientX);
                }}
                onPointerCancel={() => setDraggingScrub(false)}
                className="absolute top-[52px] right-0 bottom-0 left-[156px] z-10 cursor-ew-resize touch-pan-y select-none sm:left-[190px]"
              >
                <div
                  className="pointer-events-none absolute top-0 bottom-0 w-[1.5px] bg-[var(--accent)]"
                  style={{ left: `${playheadPct}%` }}
                >
                  <span className="absolute -top-1 -left-[5.5px] block h-2 w-3 rounded-t-[4px] rounded-b-[2px] bg-[var(--accent)] shadow-sm" />
                </div>
              </div>
            </div>
          </div>
        )}

        {/* Warm Charcoal Live Strudel Code / Diff Pane */}
        {effectiveView !== "mixer" && (
          <div
            className={`${
              effectiveView === "code"
                ? "lg:col-span-12"
                : "border-t border-[var(--line)] lg:col-span-5 lg:border-t-0 lg:border-l"
            } flex min-w-0 flex-col bg-[var(--code-bg)] text-[var(--code-ink)]`}
          >
            <div className="flex items-center justify-between gap-2 border-b border-[var(--code-border)] px-3.5 py-2">
              <div className="flex items-center gap-2 text-xs">
                <span className="font-mono font-semibold">
                  {diffRows
                    ? diffRows.title
                    : `strudel.js · ${take.id}${candIdx === 1 ? " (Draft 2)" : ""}`}
                </span>
                {renderState === "error" ? (
                  <span className="inline-flex items-center gap-1 rounded border border-red-500/40 bg-red-500/10 px-1.5 py-0.5 font-mono text-[11px] text-red-300">
                    <X className="h-3 w-3" />
                    <span>AST Error</span>
                  </span>
                ) : renderState === "rendering" ? (
                  <span className="inline-flex items-center gap-1 rounded border border-[var(--line)] bg-[var(--panel)] px-1.5 py-0.5 font-mono text-[11px] text-[var(--muted)]">
                    <Loader2 className="h-3 w-3 animate-spin" />
                    <span>Checking…</span>
                  </span>
                ) : (
                  <span className="inline-flex items-center gap-1 rounded border border-[#324a38] bg-[#162119] px-1.5 py-0.5 font-mono text-[11px] text-[#7bc292]">
                    <Check className="h-3 w-3" />
                    <span>AST OK</span>
                  </span>
                )}
              </div>

              <button
                type="button"
                onClick={() => {
                  void navigator.clipboard?.writeText(liveCode);
                  setCopied(true);
                  setTimeout(() => setCopied(false), 1300);
                }}
                className="inline-flex items-center gap-1 rounded-md border border-[var(--code-border)] bg-[#1a1a16] px-2 py-1 text-xs font-medium text-[var(--code-ink)] transition-colors hover:border-[var(--accent)]"
              >
                <Copy className="h-3 w-3" />
                <span>{copied ? "Copied" : "Copy"}</span>
              </button>
            </div>

            <div className="max-h-[400px] overflow-auto p-3.5 font-mono text-xs leading-relaxed whitespace-pre">
              {diffRows
                ? diffRows.rows.map((row, idx) => (
                    <div
                      key={idx}
                      className={`px-2 ${
                        row.kind === "add"
                          ? "code-line-add"
                          : row.kind === "del"
                            ? "code-line-del"
                            : ""
                      }`}
                    >
                      <span
                        className={`inline-block w-4 select-none ${
                          row.kind === "add"
                            ? "font-bold text-[#a8c996]"
                            : row.kind === "del"
                              ? "font-bold text-[#e58b80]"
                              : "text-[var(--code-muted)]"
                        }`}
                      >
                        {row.kind === "add" ? "+" : row.kind === "del" ? "-" : " "}
                      </span>
                      {renderSyntaxTokens(row.text)}
                    </div>
                  ))
                : liveCode.split("\n").map((line, idx) => (
                    <div
                      key={idx}
                      className="flex gap-3 rounded px-1 hover:bg-white/[0.03]"
                    >
                      <span className="mono-nums w-5 shrink-0 text-right text-[var(--code-muted)]/65 select-none">
                        {idx + 1}
                      </span>
                      <span className="flex-1">{renderSyntaxTokens(line)}</span>
                    </div>
                  ))}
            </div>
          </div>
        )}
      </div>
    </section>
  );
}
