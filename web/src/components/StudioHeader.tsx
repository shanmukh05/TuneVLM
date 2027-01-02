"use client";

import { ArrowUpRight, AudioWaveform, Headphones, Info, Plus } from "lucide-react";
import { TuneVLMLogo } from "./TuneVLMLogo";

interface StudioHeaderProps {
  activeTab: "compose" | "judge";
  inEditor: boolean;
  onGoHome: () => void;
  onOpenJudge: () => void;
  onOpenInfo: () => void;
}

export function StudioHeader({
  activeTab,
  inEditor,
  onGoHome,
  onOpenJudge,
  onOpenInfo,
}: StudioHeaderProps) {
  return (
    <header className="sticky top-0 z-30 border-b border-[var(--line)] bg-[#121210]/88 backdrop-blur-xl">
      <div className="mx-auto grid h-15 max-w-7xl grid-cols-[1fr_auto_1fr] items-center gap-3 px-4 sm:px-6">
        {/* Left: Brand + New button (only visible when inside an editor) */}
        <div className="flex items-center gap-2.5 justify-self-start">
          <button
            type="button"
            onClick={onGoHome}
            className="group flex items-center gap-2.5 text-left"
          >
            <TuneVLMLogo
              size={34}
              className="transition-transform group-hover:scale-[1.04]"
            />
            <span className="flex items-center gap-2">
              <span className="text-lg font-bold tracking-[-0.045em] text-[var(--ink)]">
                TuneVLM
              </span>
              <span className="hidden rounded-md border border-[var(--line)] bg-[var(--panel-recessed)] px-1.5 py-0.5 font-mono text-[11px] font-medium text-[var(--muted)] sm:inline-block">
                Gemma 4
              </span>
            </span>
          </button>

          {inEditor && (
            <button
              type="button"
              onClick={onGoHome}
              className="ml-1 inline-flex items-center gap-1.5 rounded-lg border border-[var(--line)] bg-[var(--panel)] px-2.5 py-1.5 text-xs font-semibold text-[var(--ink-soft)] transition-colors hover:border-[var(--accent)] hover:text-[var(--accent)]"
            >
              <Plus className="h-3.5 w-3.5" />
              <span>New</span>
            </button>
          )}
        </div>

        {/* Center: Primary Mode Tabs (Compose | Judge) */}
        <div
          role="tablist"
          aria-label="TuneVLM workspace tabs"
          className="inline-flex items-center justify-self-center rounded-lg border border-[var(--line)] bg-[var(--panel-recessed)] p-0.5"
        >
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === "compose"}
            onClick={onGoHome}
            className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1 text-xs font-semibold transition-colors ${
              activeTab === "compose"
                ? "bg-[var(--accent-soft)] text-[var(--accent)]"
                : "text-[var(--muted)] hover:text-[var(--ink-soft)]"
            }`}
          >
            <AudioWaveform className="h-3.5 w-3.5" />
            <span>Compose</span>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === "judge"}
            onClick={onOpenJudge}
            className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1 text-xs font-semibold transition-colors ${
              activeTab === "judge"
                ? "bg-[var(--accent-soft)] text-[var(--accent)]"
                : "text-[var(--muted)] hover:text-[var(--ink-soft)]"
            }`}
          >
            <Headphones className="h-3.5 w-3.5" />
            <span>Judge</span>
          </button>
        </div>

        {/* Right: Project Links + Info Icon */}
        <div className="flex items-center justify-self-end gap-1 sm:gap-1.5">
          <nav
            aria-label="Project links"
            className="flex items-center gap-0.5 sm:gap-1"
          >
            {[
              {
                label: "HF Model",
                href: "https://huggingface.co/tensorfiend/tunevlm-gemma4-12b",
              },
              {
                label: "Data",
                href: "https://huggingface.co/datasets/tensorfiend/code2music-omni",
              },
              {
                label: "Blog",
                href: "https://www.tensorwrites.com/posts/tunevlm",
              },
              {
                label: "Repo",
                href: "https://github.com/Tinkerability/TuneVLM",
              },
            ].map((link) => (
              <a
                key={link.label}
                href={link.href}
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-1 rounded-lg px-2 py-1.5 text-xs font-semibold text-[var(--ink-soft)] transition-colors hover:bg-[var(--panel-recessed)] hover:text-[var(--accent)] sm:px-2.5"
              >
                <span>{link.label}</span>
                <ArrowUpRight className="hidden h-3 w-3 text-[var(--muted)] sm:inline" />
              </a>
            ))}
          </nav>

          <span className="mx-1 h-4 w-px bg-[var(--line)]" />

          <button
            type="button"
            onClick={onOpenInfo}
            aria-label="About TuneVLM"
            title="How TuneVLM works"
            className="flex h-8 w-8 items-center justify-center rounded-lg border border-[var(--line)] bg-[var(--panel)] text-[var(--ink-soft)] transition-colors hover:border-[var(--accent)] hover:text-[var(--accent)]"
          >
            <Info className="h-4 w-4" />
          </button>
        </div>
      </div>
    </header>
  );
}
