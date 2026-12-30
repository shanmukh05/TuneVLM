"use client";

import {
  AlignLeft,
  ArrowRight,
  Cpu,
  Film,
  Image as ImageIcon,
  RefreshCw,
  X,
} from "lucide-react";
import { TuneVLMLogo } from "./TuneVLMLogo";

interface InfoModalProps {
  open: boolean;
  onClose: () => void;
}

export function InfoModal({ open, onClose }: InfoModalProps) {
  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-3 backdrop-blur-md sm:p-5"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="studio-card flex max-h-[90vh] w-full max-w-4xl flex-col overflow-hidden rounded-2xl">
        {/* Header */}
        <div className="flex items-center justify-between gap-3 border-b border-[var(--line)] bg-[var(--panel-recessed)] px-5 py-4">
          <div className="flex items-center gap-3">
            <TuneVLMLogo size={32} />
            <div>
              <h2 className="font-display text-2xl leading-none text-[var(--ink)]">
                How TuneVLM <em className="text-[var(--accent)]">works</em>
              </h2>
              <p className="mt-0.5 text-xs text-[var(--muted)]">
                Multimodal music written directly as executable Strudel code
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close"
            className="rounded-lg border border-[var(--line)] bg-[var(--panel)] p-1.5 text-[var(--muted)] transition-colors hover:border-[var(--accent)] hover:text-[var(--accent)]"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* Visual Architecture Walkthrough (No Specs — Paper-Aligned Workflows) */}
        <div className="space-y-6 overflow-y-auto bg-[#11110f]/95 p-5">
          {/* End-to-End Inference Flow */}
          <div className="rounded-2xl border border-[var(--line)] bg-[var(--panel)] p-4">
            <div className="grid grid-cols-1 items-center gap-3 md:grid-cols-11">
              <div className="space-y-1.5 md:col-span-3">
                <div className="font-mono text-[11px] uppercase tracking-wider text-[var(--muted)]">
                  Any Input
                </div>
                <div className="flex items-center gap-2 rounded-lg border border-[var(--line)] bg-[var(--sage-soft)]/50 px-2.5 py-1.5 text-xs font-medium text-[var(--ink)]">
                  <Film className="h-3.5 w-3.5 text-[var(--sage)]" />
                  <span>Silent Video + Cuts</span>
                </div>
                <div className="flex items-center gap-2 rounded-lg border border-[var(--line)] bg-[var(--clay-soft)]/55 px-2.5 py-1.5 text-xs font-medium text-[var(--ink)]">
                  <ImageIcon className="h-3.5 w-3.5 text-[var(--clay)]" />
                  <span>Photos &amp; Artwork</span>
                </div>
                <div className="flex items-center gap-2 rounded-lg border border-[var(--line)] bg-[var(--plum-soft)]/55 px-2.5 py-1.5 text-xs font-medium text-[var(--ink)]">
                  <AlignLeft className="h-3.5 w-3.5 text-[var(--plum)]" />
                  <span>Text &amp; Follow-up Edits</span>
                </div>
              </div>

              <div className="hidden justify-center text-[var(--muted)] md:col-span-1 md:flex">
                <ArrowRight className="h-4 w-4" />
              </div>

              <div className="space-y-1.5 rounded-xl border border-[var(--accent)]/45 bg-[var(--accent-soft)]/50 p-3.5 text-center md:col-span-3">
                <div className="mx-auto flex h-9 w-9 items-center justify-center rounded-xl bg-[var(--accent)] text-[var(--accent-ink)] shadow-sm">
                  <Cpu className="h-4 w-4" />
                </div>
                <div className="text-xs font-bold text-[var(--ink)]">
                  TuneVLM (Gemma 4)
                </div>
                <p className="text-xs leading-snug text-[var(--muted)]">
                  Plans tempo, harmony &amp; cut timing, then writes live Strudel JS
                </p>
              </div>

              <div className="hidden justify-center text-[var(--muted)] md:col-span-1 md:flex">
                <ArrowRight className="h-4 w-4" />
              </div>

              <div className="space-y-2 rounded-xl border border-[var(--line)] bg-[var(--panel-recessed)]/70 p-3.5 md:col-span-3">
                <div className="font-mono text-[11px] uppercase tracking-wider text-[var(--muted)]">
                  Browser Audio
                </div>
                <div className="flex h-8 items-end gap-1 pt-1">
                  {[42, 85, 58, 95, 48, 76, 38, 66].map((h, i) => (
                    <span
                      key={i}
                      className="flex-1 rounded-sm"
                      style={{
                        height: `${h}%`,
                        background:
                          i % 3 === 0
                            ? "var(--sage)"
                            : i % 3 === 1
                              ? "var(--accent)"
                              : "var(--slate)",
                        opacity: 0.82,
                      }}
                    />
                  ))}
                </div>
                <p className="text-xs leading-snug text-[var(--muted)]">
                  Superdough renders editable stems &amp; WAV audio locally
                </p>
              </div>
            </div>
          </div>

          {/* Part 1: Data Pipeline (from Paper Overview Diagram) */}
          <div className="space-y-2.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h3 className="text-xs font-bold uppercase tracking-wider text-[var(--ink-soft)]">
                Part 1 · Multimodal Data Pipeline
              </h3>
              <span className="text-xs text-[var(--muted)]">
                Self-correcting audio-to-code distillation
              </span>
            </div>

            <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
              <div className="space-y-2.5 rounded-xl border border-[var(--line)] bg-[var(--panel)] p-3.5">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-bold">1. Multimodal Sources</span>
                  <span className="rounded bg-[var(--sage-soft)] px-1.5 py-0.5 font-mono text-[11px] font-medium text-[var(--sage)]">
                    Inputs
                  </span>
                </div>
                <div className="grid grid-cols-2 gap-1.5 text-[11px] font-medium">
                  <div className="flex items-center gap-1.5 rounded-lg border border-[var(--line)] bg-[var(--paper)] px-2 py-1.5">
                    <span className="h-2 w-2 rounded-full bg-[var(--sage)]" />
                    Text Briefs
                  </div>
                  <div className="flex items-center gap-1.5 rounded-lg border border-[var(--line)] bg-[var(--paper)] px-2 py-1.5">
                    <span className="h-2 w-2 rounded-full bg-[var(--clay)]" />
                    4-Turn Edits
                  </div>
                  <div className="flex items-center gap-1.5 rounded-lg border border-[var(--line)] bg-[var(--paper)] px-2 py-1.5">
                    <span className="h-2 w-2 rounded-full bg-[var(--plum)]" />
                    Photographs
                  </div>
                  <div className="flex items-center gap-1.5 rounded-lg border border-[var(--line)] bg-[var(--paper)] px-2 py-1.5">
                    <span className="h-2 w-2 rounded-full bg-[var(--slate)]" />
                    Silent Videos
                  </div>
                </div>
              </div>

              <div className="space-y-2.5 rounded-xl border border-[var(--line)] bg-[var(--panel)] p-3.5">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-bold">2. Curate &amp; Align</span>
                  <span className="rounded bg-[var(--slate-soft)] px-1.5 py-0.5 font-mono text-[11px] font-medium text-[var(--slate)]">
                    Phase A
                  </span>
                </div>
                <div className="space-y-1.5 text-xs">
                  <div className="flex items-center justify-between rounded-lg border border-[var(--line)] bg-[var(--paper)] px-2.5 py-1.5">
                    <span className="font-medium text-[var(--ink)]">
                      Visual → Music Briefs
                    </span>
                    <span className="font-mono text-[11px] text-[var(--muted)]">
                      VLM
                    </span>
                  </div>
                  <div className="flex items-center justify-between rounded-lg border border-[var(--line)] bg-[var(--paper)] px-2.5 py-1.5">
                    <span className="font-medium text-[var(--ink)]">
                      Vocal-Free &amp; Scene Cuts
                    </span>
                    <span className="font-mono text-[11px] text-[var(--muted)]">
                      Gated
                    </span>
                  </div>
                </div>
              </div>

              <div className="space-y-2.5 rounded-xl border border-[var(--line)] bg-[var(--panel)] p-3.5">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-bold">3. Audio-to-Code Loop</span>
                  <span className="inline-flex items-center gap-1 rounded bg-[var(--ochre-soft)] px-1.5 py-0.5 font-mono text-[11px] font-medium text-[var(--ochre)]">
                    <RefreshCw className="h-2.5 w-2.5" />
                    Self-Correct
                  </span>
                </div>
                <div className="space-y-1 rounded-lg border border-dashed border-[var(--ochre)]/60 bg-[var(--ochre-soft)]/35 p-2.5 font-mono text-[11px]">
                  <div className="flex justify-between">
                    <span className="font-semibold text-[var(--ink)]">
                      Teacher LLM
                    </span>
                    <span className="text-[var(--muted)]">writes Strudel</span>
                  </div>
                  <div className="text-center leading-none text-[var(--muted)]">
                    ↓
                  </div>
                  <div className="flex justify-between">
                    <span className="font-semibold text-[var(--ink)]">
                      Node Superdough
                    </span>
                    <span className="text-[var(--muted)]">renders WAV</span>
                  </div>
                  <div className="text-center leading-none text-[var(--muted)]">
                    ↓
                  </div>
                  <div className="flex justify-between">
                    <span className="font-semibold text-[var(--sage)]">
                      Audio &amp; Cut Diff
                    </span>
                    <span className="text-[var(--muted)]">refines code</span>
                  </div>
                </div>
              </div>
            </div>
          </div>

          {/* Part 2: Three-Stage Training Curriculum (from Paper fig2) */}
          <div className="space-y-2.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h3 className="text-xs font-bold uppercase tracking-wider text-[var(--ink-soft)]">
                Part 2 · Three-Stage Training Curriculum
              </h3>
              <span className="text-xs text-[var(--muted)]">
                Progressive capability ladder on Gemma 4
              </span>
            </div>

            <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
              {/* Stage 1 */}
              <div className="space-y-3 rounded-xl border border-[var(--line)] bg-[var(--panel)] p-3.5">
                <div>
                  <div className="font-mono text-[11px] font-bold uppercase text-[var(--slate)]">
                    Stage 1
                  </div>
                  <div className="mt-0.5 text-xs font-bold">
                    Syntax &amp; Multi-Turn Edit SFT
                  </div>
                </div>
                <div className="space-y-1.5 rounded-lg border border-[var(--line)] bg-[var(--paper)] p-2.5">
                  <div className="grid grid-cols-5 gap-1 text-center font-mono text-[10px]">
                    <span className="rounded border border-[var(--line)] bg-[var(--panel)] py-1 text-[var(--muted)]">
                      SYS
                    </span>
                    <span className="rounded border border-[var(--line)] bg-[var(--panel)] py-1 text-[var(--muted)]">
                      v1
                    </span>
                    <span className="rounded border border-[var(--line)] bg-[var(--panel)] py-1 text-[var(--muted)]">
                      EDIT
                    </span>
                    <span className="rounded border border-[var(--slate)]/50 bg-[var(--slate-soft)] py-1 font-bold text-[var(--slate)]">
                      think
                    </span>
                    <span className="rounded bg-[var(--slate)] py-1 font-bold text-white">
                      v2 JS
                    </span>
                  </div>
                  <div className="flex justify-between font-mono text-[10px] text-[var(--muted)]">
                    <span>masked history</span>
                    <span className="font-semibold text-[var(--slate)]">
                      loss active
                    </span>
                  </div>
                </div>
                <p className="text-xs leading-relaxed text-[var(--muted)]">
                  Learns valid Strudel live-coding syntax, musical planning thoughts,
                  and conversational revisions.
                </p>
              </div>

              {/* Stage 2 */}
              <div className="space-y-3 rounded-xl border border-[var(--line)] bg-[var(--panel)] p-3.5">
                <div>
                  <div className="font-mono text-[11px] font-bold uppercase text-[var(--sage)]">
                    Stage 2
                  </div>
                  <div className="mt-0.5 text-xs font-bold">
                    Multimodal SFT + Replay
                  </div>
                </div>
                <div className="space-y-2 rounded-lg border border-[var(--line)] bg-[var(--paper)] p-2.5">
                  <div className="flex items-center gap-1.5">
                    <div className="flex h-7 w-8 items-center justify-center rounded border border-[var(--sage)]/50 bg-[var(--sage-soft)] text-[var(--sage)]">
                      <ImageIcon className="h-3.5 w-3.5" />
                    </div>
                    <div className="flex h-7 flex-1 overflow-hidden rounded border border-[var(--line)] bg-[var(--panel)]">
                      <span className="flex-1 border-r border-[var(--line)] bg-[var(--sage-soft)]/70" />
                      <span className="flex-1 border-r-2 border-[var(--accent)] bg-[var(--clay-soft)]/70" />
                      <span className="flex-1 border-r border-[var(--line)] bg-[var(--slate-soft)]/70" />
                      <span className="flex-1 bg-[var(--plum-soft)]/70" />
                    </div>
                  </div>
                  <div className="flex h-2 w-full overflow-hidden rounded-full">
                    <span style={{ width: "44%", background: "var(--clay)" }} />
                    <span style={{ width: "16%", background: "var(--sage)" }} />
                    <span style={{ width: "40%", background: "var(--slate)" }} />
                  </div>
                  <div className="flex justify-between font-mono text-[10px] text-[var(--muted)]">
                    <span>Images &amp; 1fps Video</span>
                    <span>Text Replay</span>
                  </div>
                </div>
                <p className="text-xs leading-relaxed text-[var(--muted)]">
                  Grounds music directly in photos and silent 1 FPS videos while
                  replaying text edits to keep coding sharp.
                </p>
              </div>

              {/* Stage 3 */}
              <div className="space-y-3 rounded-xl border border-[var(--line)] bg-[var(--panel)] p-3.5">
                <div>
                  <div className="font-mono text-[11px] font-bold uppercase text-[var(--accent)]">
                    Stage 3
                  </div>
                  <div className="mt-0.5 text-xs font-bold">
                    Audio-Reward RL (GRPO)
                  </div>
                </div>
                <div className="space-y-1.5 rounded-lg border border-[var(--line)] bg-[var(--paper)] p-2.5 font-mono text-[10px]">
                  <div className="flex items-center justify-between text-[var(--berry)]">
                    <span>rollout 1 · syntax fail</span>
                    <span className="h-1.5 w-5 rounded bg-[var(--berry)]/40" />
                  </div>
                  <div className="flex items-center justify-between text-[var(--ochre)]">
                    <span>rollout 2 · silent clip</span>
                    <span className="h-1.5 w-9 rounded bg-[var(--ochre)]/50" />
                  </div>
                  <div className="flex items-center justify-between font-bold text-[var(--sage)]">
                    <span>rollout 3 · best mix &amp; sync</span>
                    <span className="h-1.5 w-16 rounded bg-[var(--sage)]" />
                  </div>
                </div>
                <p className="text-xs leading-relaxed text-[var(--muted)]">
                  Renders live WAV rollouts during training and rewards clean sound,
                  visual-mood fit, and tight video cut sync.
                </p>
              </div>
            </div>
          </div>

          {/* Part 3: Interactive Inference Optimization */}
          <div className="space-y-2.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h3 className="text-xs font-bold uppercase tracking-wider text-[var(--ink-soft)]">
                Part 3 · Interactive Inference Optimization
              </h3>
              <span className="text-xs text-[var(--muted)]">
                8.5× faster decoding for live co-creation (14× on edits)
              </span>
            </div>

            <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
              {/* Opt 1: Domain-Calibrated W4A16 GPTQ */}
              <div className="space-y-2.5 rounded-xl border border-[var(--line)] bg-[var(--panel)] p-3.5">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-bold">1. Strudel-Calibrated INT4</span>
                  <span className="rounded bg-[var(--slate-soft)] px-1.5 py-0.5 font-mono text-[11px] font-medium text-[var(--slate)]">
                    3.3× smaller
                  </span>
                </div>
                <div className="space-y-1.5 rounded-lg border border-[var(--line)] bg-[var(--paper)] p-2.5 font-mono text-[10px]">
                  <div className="flex items-center justify-between text-[var(--muted)]">
                    <span>BF16 weights</span>
                    <span>24.2 GB</span>
                  </div>
                  <div className="h-1.5 w-full overflow-hidden rounded-full bg-[var(--panel)]">
                    <div className="h-full w-full bg-[var(--muted)]/40" />
                  </div>
                  <div className="flex items-center justify-between font-semibold text-[var(--ink)]">
                    <span>W4A16 GPTQ (Marlin)</span>
                    <span className="text-[var(--slate)]">7.24 GB</span>
                  </div>
                  <div className="h-1.5 w-full overflow-hidden rounded-full bg-[var(--panel)]">
                    <div className="h-full w-[30%] bg-[var(--slate)]" />
                  </div>
                </div>
                <p className="text-xs leading-relaxed text-[var(--muted)]">
                  Quantizes language layers using 128 Strudel scripts while keeping
                  vision, embeddings, and output head in full BF16.
                </p>
              </div>

              {/* Opt 2: Lossless SuffixDecoding + FP8 KV */}
              <div className="space-y-2.5 rounded-xl border border-[var(--line)] bg-[var(--panel)] p-3.5">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-bold">2. SuffixDecoding + FP8 KV</span>
                  <span className="rounded bg-[var(--sage-soft)] px-1.5 py-0.5 font-mono text-[11px] font-medium text-[var(--sage)]">
                    Lossless
                  </span>
                </div>
                <div className="space-y-1.5 rounded-lg border border-[var(--line)] bg-[var(--paper)] p-2.5 font-mono text-[10px]">
                  <div className="flex items-center justify-between text-[var(--muted)]">
                    <span>BF16 baseline</span>
                    <span>29.2 tok/s</span>
                  </div>
                  <div className="flex items-center justify-between text-[var(--ink)]">
                    <span>Median compose</span>
                    <span className="font-bold text-[var(--sage)]">247.6 tok/s</span>
                  </div>
                  <div className="flex items-center justify-between text-[var(--ink)]">
                    <span>Multi-turn edits</span>
                    <span className="font-bold text-[var(--accent)]">400.3 tok/s</span>
                  </div>
                </div>
                <p className="text-xs leading-relaxed text-[var(--muted)]">
                  Draft-free suffix tree speculates repeating bar patterns and prior
                  edit code with zero extra VRAM and exact output distribution.
                </p>
              </div>

              {/* Opt 3: Snapshots & Cost */}
              <div className="space-y-2.5 rounded-xl border border-[var(--line)] bg-[var(--panel)] p-3.5">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-bold">3. GPU Memory Snapshots</span>
                  <span className="rounded bg-[var(--ochre-soft)] px-1.5 py-0.5 font-mono text-[11px] font-medium text-[var(--ochre)]">
                    38ms TTFT
                  </span>
                </div>
                <div className="grid grid-cols-2 gap-1.5 rounded-lg border border-[var(--line)] bg-[var(--paper)] p-2.5 font-mono text-[10px]">
                  <div>
                    <div className="text-[var(--muted)]">Median E2E</div>
                    <div className="text-xs font-bold text-[var(--ink)]">9.3 s</div>
                  </div>
                  <div>
                    <div className="text-[var(--muted)]">4× Batch</div>
                    <div className="text-xs font-bold text-[var(--ink)]">697 tok/s</div>
                  </div>
                  <div className="col-span-2 border-t border-[var(--line)] pt-1.5">
                    <span className="text-[var(--muted)]">Serving cost: </span>
                    <span className="font-bold text-[var(--ochre)]">$2.34–$6.07 / 1k tracks</span>
                  </div>
                </div>
                <p className="text-xs leading-relaxed text-[var(--muted)]">
                  Pre-warms CUDA graphs and prefix caches inside serverless snapshots
                  for near-instant streaming on L40S.
                </p>
              </div>
            </div>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2 border-t border-[var(--line)] pt-3 text-xs text-[var(--muted)]">
            <span>Powered by Gemma 4 12B · Strudel · Superdough</span>
            <span className="font-mono">Single-page multimodal scoring studio</span>
          </div>
        </div>
      </div>
    </div>
  );
}
