"use client";

import { Sliders } from "lucide-react";
import type { StudioSession } from "@/lib/types";

interface ModalityInspectorProps {
  session: StudioSession;
  playTime: number;
  onSeek: (timeSec: number) => void;
}

export function ModalityInspector({
  session,
  playTime,
  onSeek,
}: ModalityInspectorProps) {
  const sections = session.sections ?? [];
  if (sections.length === 0) return null;

  const pct = (playTime / Math.max(session.duration, 0.1)) * 100;

  return (
    <section className="studio-card rounded-2xl px-4 py-3">
      <div className="space-y-2.5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Sliders className="h-3.5 w-3.5 text-[var(--accent)]" />
            <h2 className="text-[11px] font-bold uppercase tracking-wider text-[var(--ink)]">
              Arrangement Structure
            </h2>
            <span className="rounded bg-[var(--panel-recessed)] px-1.5 py-0.5 font-mono text-[10px] text-[var(--muted)]">
              {sections.length} sections
            </span>
          </div>
          <span className="font-mono text-[11px] text-[var(--muted)]">
            Click any section to jump playhead
          </span>
        </div>

        <div
          className="grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-4"
        >
          {sections.map((sec, idx) => {
            const active =
              pct >= sec.startPct &&
              (idx === sections.length - 1 ? pct <= sec.endPct : pct < sec.endPct);
            const startSec = (sec.startPct / 100) * session.duration;
            return (
              <button
                key={`${sec.name}-${idx}`}
                type="button"
                onClick={() => onSeek(startSec)}
                className={`rounded-xl border p-2.5 text-left transition-colors ${
                  active
                    ? "border-[var(--accent)] bg-[var(--accent-soft)]/55"
                    : "border-[var(--line)] bg-[var(--paper)] hover:border-[var(--accent)]/70"
                }`}
              >
                <div className="flex items-center justify-between gap-1.5">
                  <div className="flex min-w-0 items-center gap-1.5">
                    <span
                      className={`font-mono text-[10px] font-bold ${
                        active ? "text-[var(--accent)]" : "text-[var(--muted)]"
                      }`}
                    >
                      {String(idx + 1).padStart(2, "0")}
                    </span>
                    <span className="truncate text-xs font-bold text-[var(--ink)]">
                      {sec.name}
                    </span>
                  </div>
                  <span className="shrink-0 font-mono text-[10px] text-[var(--muted)]">
                    {sec.bars}
                  </span>
                </div>
                <div className="mt-1 truncate text-xs text-[var(--muted)]">
                  {sec.desc}
                </div>
              </button>
            );
          })}
        </div>
      </div>
    </section>
  );
}
