"use client";

import { useEffect, useState } from "react";
import {
  AlignLeft,
  ArrowUpRight,
  AudioWaveform,
  Check,
  ChevronLeft,
  ChevronRight,
  Code2,
  Cpu,
  Film,
  Image as ImageIcon,
  Zap,
} from "lucide-react";
import { MUSIC_FACTS } from "@/lib/mock-data";
import type { Modality } from "@/lib/types";

interface WaitingStageProps {
  modality: Modality;
  backendMode: "mock" | "live";
  activeStep: number; // 0..3
  elapsedSec: number;
  liveTokPerSec?: number | null;
  thoughtStream: string;
  codeStream?: string;
  statusTitle: string;
  activePrompt?: string;
  isEdit?: boolean;
}

export function WaitingStage({
  modality,
  backendMode,
  activeStep,
  elapsedSec,
  liveTokPerSec,
  thoughtStream,
  codeStream,
  statusTitle,
  activePrompt,
  isEdit = false,
}: WaitingStageProps) {
  const [factIdx, setFactIdx] = useState(() =>
    Math.floor(Math.random() * MUSIC_FACTS.length),
  );
  const [factProgress, setFactProgress] = useState(0);

  const fact = MUSIC_FACTS[factIdx];

  // Smooth auto-rotate every 6.5s
  useEffect(() => {
    const id = setInterval(() => {
      setFactProgress((prev) => {
        if (prev >= 100) {
          setFactIdx((curr) => (curr + 1) % MUSIC_FACTS.length);
          return 0;
        }
        return prev + 1.6;
      });
    }, 100);
    return () => clearInterval(id);
  }, []);

  const stepNodes = [
    {
      title:
        modality === "video"
          ? "Analyze Cuts"
          : modality === "image"
            ? "Read Visuals"
            : "Parse Brief",
      sub:
        modality === "video"
          ? "1 FPS & shots"
          : modality === "image"
            ? "Mood & depth"
            : "Tempo & key",
      Icon: modality === "video" ? Film : modality === "image" ? ImageIcon : AlignLeft,
    },
    {
      title: "Gemma 4 Plan",
      sub: "Musical sketch",
      Icon: Cpu,
    },
    {
      title: "Write Strudel",
      sub: "Multi-voice JS",
      Icon: Code2,
    },
    {
      title: "Render Stems",
      sub: "Superdough audio",
      Icon: AudioWaveform,
    },
  ];

  const railPercent = Math.min(100, (activeStep / (stepNodes.length - 1)) * 100);

  function goFact(delta: number) {
    setFactProgress(0);
    setFactIdx((curr) => (curr + delta + MUSIC_FACTS.length) % MUSIC_FACTS.length);
  }

  return (
    <section className="studio-card overflow-hidden rounded-2xl">
      {/* TOP: COMPACT PIPELINE PROGRESS HEADER */}
      <div className="border-b border-[var(--line)] bg-[var(--panel-recessed)] px-5 py-3.5">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <span className="loading-wave text-[var(--accent)]" aria-hidden="true">
              {[0, 1, 2, 3, 4, 5].map((bar) => (
                <i key={bar} style={{ ["--bar" as string]: bar }} />
              ))}
            </span>
            <div>
              <div className="text-sm font-bold text-[var(--ink)]">{statusTitle}</div>
              <div className="font-mono text-[11px] text-[var(--muted)]">
                {backendMode === "live"
                  ? "Gemma 4 12B · Streaming live"
                  : "Studio Preview · Simulated stream"}
              </div>
            </div>
          </div>

          <div className="flex items-center gap-2">
            {liveTokPerSec && liveTokPerSec > 0 ? (
              <span className="mono-nums inline-flex items-center gap-1 rounded-lg border border-[var(--sage)]/35 bg-[var(--sage)]/10 px-2.5 py-1 font-mono text-xs font-semibold text-[var(--sage)]">
                <Zap className="h-3 w-3" />
                <span>{liveTokPerSec} tok/s</span>
              </span>
            ) : null}
            <span className="mono-nums rounded-lg border border-[var(--line)] bg-[var(--panel-recessed)] px-2.5 py-1 font-mono text-xs font-medium text-[var(--ink-soft)]">
              {elapsedSec.toFixed(1)}s
            </span>
          </div>
        </div>

        {/* Active Prompt / Edit Instruction Banner */}
        {activePrompt && (
          <div className="mb-3 flex items-start gap-2.5 rounded-xl border border-[var(--line)] bg-[var(--paper)]/85 px-3.5 py-2">
            <span className="mt-0.5 shrink-0 rounded-md border border-[var(--accent)]/35 bg-[var(--accent-soft)] px-1.5 py-0.5 font-mono text-[10px] font-semibold uppercase tracking-wide text-[var(--accent)]">
              {isEdit ? "Edit Request" : "Prompt"}
            </span>
            <p className="text-xs leading-relaxed text-[var(--ink)] sm:text-sm">
              {activePrompt}
            </p>
          </div>
        )}

        {/* Connected Node Rail */}
        <div className="relative mx-auto max-w-3xl pt-0.5 pb-0.5">
          <div className="absolute top-[20px] right-10 left-10 hidden h-[2px] bg-[var(--line)] sm:block">
            <div
              className="h-full bg-[var(--accent)] transition-all duration-500 ease-out"
              style={{ width: `${railPercent}%` }}
            />
          </div>

          <div className="relative grid grid-cols-2 gap-3 sm:grid-cols-4 sm:gap-2">
            {stepNodes.map((node, idx) => {
              const done = idx < activeStep;
              const active = idx === activeStep;
              const Icon = node.Icon;
              return (
                <div
                  key={node.title}
                  className="flex flex-row items-center gap-2.5 sm:flex-col sm:text-center"
                >
                  <div
                    className={`relative z-10 flex h-8 w-8 shrink-0 items-center justify-center rounded-full border-2 transition-all duration-300 ${
                      done
                        ? "border-[var(--sage)] bg-[var(--sage)] text-white"
                        : active
                          ? "node-pulse border-[var(--accent)] bg-[var(--accent)] text-[var(--accent-ink)]"
                          : "border-[var(--line-strong)] bg-[var(--panel)] text-[var(--muted)]"
                    }`}
                  >
                    {done ? (
                      <Check className="h-3.5 w-3.5" strokeWidth={2.5} />
                    ) : (
                      <Icon className="h-3.5 w-3.5" />
                    )}
                  </div>
                  <div className="min-w-0">
                    <div
                      className={`text-xs font-bold leading-tight ${
                        active
                          ? "text-[var(--accent)]"
                          : done
                            ? "text-[var(--ink)]"
                            : "text-[var(--muted)]"
                      }`}
                    >
                      {node.title}
                    </div>
                    <div className="font-mono text-[10px] text-[var(--muted)]">
                      {node.sub}
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </div>

      {/* CENTERPIECE: RESIZED EDITORIAL MUSIC FACT CARD WITH LARGE ARTWORK */}
      <div
        className="grid grid-cols-1 items-center gap-7 p-6 transition-colors duration-500 md:grid-cols-12 sm:p-8"
        style={{ backgroundColor: fact.paper }}
      >
        <div className="flex min-w-0 flex-col justify-between gap-5 md:col-span-7">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2 font-mono text-xs">
              <span
                className="rounded-md px-2 py-0.5 text-[11px] font-semibold uppercase tracking-wide"
                style={{
                  backgroundColor: "rgba(18, 18, 16, 0.78)",
                  color: fact.mark,
                  border: "1px solid rgba(240, 237, 230, 0.14)",
                }}
              >
                While you wait
              </span>
              <span style={{ color: fact.mark }}>{fact.category}</span>
            </div>

            <div className="flex items-center gap-1">
              <button
                type="button"
                onClick={() => goFact(-1)}
                aria-label="Previous fact"
                className="flex h-7 w-7 items-center justify-center rounded-lg border border-[var(--line-strong)] bg-[var(--panel-recessed)] text-[var(--ink)] transition-colors hover:border-[var(--accent)]"
              >
                <ChevronLeft className="h-4 w-4" />
              </button>
              <button
                type="button"
                onClick={() => goFact(1)}
                aria-label="Next fact"
                className="flex h-7 w-7 items-center justify-center rounded-lg border border-[var(--line-strong)] bg-[var(--panel-recessed)] text-[var(--ink)] transition-colors hover:border-[var(--accent)]"
              >
                <ChevronRight className="h-4 w-4" />
              </button>
            </div>
          </div>

          <blockquote className="font-display min-h-[104px] text-[28px] leading-[1.14] tracking-[-0.014em] text-[var(--ink)] sm:text-[36px]">
            {fact.copy}
          </blockquote>

          <div className="pt-1">
            <a
              href={fact.source}
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1 text-xs font-semibold hover:underline"
              style={{ color: fact.mark }}
            >
              <span>Read story</span>
              <ArrowUpRight className="h-3.5 w-3.5" />
            </a>
          </div>
        </div>

        {/* Large Gallery-Sized Editorial Artwork */}
        <div className="flex justify-center md:col-span-5 md:justify-end">
          <div className="relative h-64 w-64 shrink-0 overflow-hidden rounded-2xl border border-white/14 bg-[#121210] shadow-2xl sm:h-72 sm:w-72 lg:h-80 lg:w-80">
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img
              key={fact.image}
              src={fact.image}
              alt={fact.category}
              className="h-full w-full object-cover"
            />
          </div>
        </div>
      </div>

      {/* Subtle Fact Auto-Rotation Bar */}
      <div className="h-[3px] w-full bg-[var(--line)]/60">
        <div
          className="h-full transition-all duration-100"
          style={{ width: `${factProgress}%`, backgroundColor: fact.mark }}
        />
      </div>

      {/* BOTTOM STRIP: LIVE GEMMA 4 THOUGHT / CODE STREAM */}
      <div className="flex items-start gap-2.5 border-t border-[var(--line)] bg-[var(--panel-recessed)] px-5 py-3">
        <span className="mt-1.5 h-2 w-2 shrink-0 rounded-full bg-[var(--accent)]" />
        <div className="min-w-0 flex-1">
          <div className="font-mono text-[10px] font-semibold uppercase tracking-wider text-[var(--muted)]">
            {codeStream
              ? `Streaming Strudel Code (${codeStream.split("\n").length} lines)`
              : "Live Gemma 4 Thought Stream"}
          </div>
          <div className="truncate font-mono text-xs text-[var(--ink)]">
            {codeStream
              ? codeStream.trim().split("\n").slice(-1)[0] ||
                "Writing Strudel voices..."
              : thoughtStream || "Mapping musical tempo & instrumentation..."}
          </div>
        </div>
      </div>
    </section>
  );
}
