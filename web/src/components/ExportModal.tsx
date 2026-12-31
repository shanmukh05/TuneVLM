"use client";

import { useState } from "react";
import {
  Code2,
  ExternalLink,
  Layers,
  Loader2,
  Music,
  X,
} from "lucide-react";
import { withBasePath } from "@/lib/config";
import { buildStrudelCcUrl } from "@/lib/strudel-parse";
import { buildZipBlob, type ZipEntry } from "@/lib/zip";
import type { StemTrack } from "@/lib/types";

interface ExportModalProps {
  open: boolean;
  title: string;
  durationSec: number;
  stems: StemTrack[];
  strudelCode: string;
  audioUrl?: string;
  onClose: () => void;
}

function safeFilePart(raw: string): string {
  return (
    raw
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "-")
      .replace(/^-|-$/g, "") || "track"
  );
}

function triggerBlobDownload(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 15000);
}

export function ExportModal({
  open,
  title,
  durationSec,
  stems,
  strudelCode,
  audioUrl,
  onClose,
}: ExportModalProps) {
  const [busyId, setBusyId] = useState<string | null>(null);
  const [doneId, setDoneId] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  if (!open) return null;

  const slug = safeFilePart(title) || "tunevlm-score";

  const items = [
    {
      id: "wav",
      Icon: Music,
      title: "Master Mix (.wav)",
      sub: "Full rendered stereo mix via Superdough",
    },
    {
      id: "stems",
      Icon: Layers,
      title: "Individual Stems (.zip)",
      sub: `${stems.length} separated stems + full mix + Strudel script`,
    },
    {
      id: "js",
      Icon: Code2,
      title: "Strudel Script (.js)",
      sub: "Editable live-coding program",
    },
    {
      id: "strudel_cc",
      Icon: ExternalLink,
      title: "Open in Strudel.cc",
      sub: "Live WebAudio Superdough REPL in browser",
    },
  ];

  async function ensureRenderedStems(): Promise<{
    mixUrl?: string;
    stemFiles: Array<{ name: string; audioUrl: string }>;
  }> {
    const existing = stems
      .filter((s) => Boolean(s.audioUrl))
      .map((s) => ({ name: s.name, audioUrl: s.audioUrl! }));
    if (existing.length > 0 && existing.length === stems.length && audioUrl) {
      return { mixUrl: audioUrl, stemFiles: existing };
    }

    const resp = await fetch(withBasePath("/api/stems"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ code: strudelCode, seconds: durationSec }),
    });
    if (!resp.ok) {
      const err = (await resp.json().catch(() => null)) as { error?: string } | null;
      throw new Error(err?.error || `Stem rendering failed (HTTP ${resp.status})`);
    }
    const manifest = (await resp.json()) as {
      mix?: { audioUrl?: string };
      stems?: Array<{ name: string; audioUrl?: string }>;
    };
    if (!manifest.stems?.length || manifest.stems.some(st => !st.audioUrl)) {
      throw new Error("Incomplete stem render. Please retry.");
    }
    return {
      mixUrl: manifest.mix?.audioUrl,
      stemFiles: (manifest.stems ?? [])
        .filter((s) => Boolean(s.audioUrl))
        .map((s) => ({ name: s.name, audioUrl: s.audioUrl! })),
    };
  }

  async function handleExport(id: string) {
    if (busyId) return;
    setErrorMsg(null);
    setBusyId(id);

    try {
      if (id === "js") {
        const blob = new Blob([strudelCode], { type: "text/javascript" });
        triggerBlobDownload(blob, `${slug}.strudel.js`);
      } else if (id === "strudel_cc") {
        window.open(
          buildStrudelCcUrl(strudelCode),
          "_blank",
          "noopener,noreferrer",
        );
      } else if (id === "wav") {
        let targetUrl = audioUrl;
        if (!targetUrl) {
          const rendered = await ensureRenderedStems();
          targetUrl = rendered.mixUrl;
        }
        if (!targetUrl) throw new Error("Audio mix is not available yet.");
        const resp = await fetch(targetUrl);
        if (!resp.ok) throw new Error(`Failed to fetch audio (${resp.status}).`);
        const blob = await resp.blob();
        const ext = targetUrl.endsWith(".mp3") ? "mp3" : "wav";
        triggerBlobDownload(blob, `${slug}-mix.${ext}`);
      } else if (id === "stems") {
        const { mixUrl, stemFiles } = await ensureRenderedStems();
        if (stemFiles.length === 0) {
          throw new Error("No separated stem audio files are available to zip.");
        }

        const entries: ZipEntry[] = [];
        const encoder = new TextEncoder();
        entries.push({
          name: `${slug}/score.strudel.js`,
          data: encoder.encode(strudelCode),
        });

        if (!mixUrl) throw new Error("Missing master mix.");
        const files = [{ name: "Full mix", audioUrl: mixUrl }, ...stemFiles];
        for (let start = 0; start < files.length; start += 4) {
          const batch = await Promise.all(files.slice(start, start + 4).map(async (st, offset) => {
            const resp = await fetch(st.audioUrl);
            if (!resp.ok) throw new Error(`Failed to download ${st.name} (HTTP ${resp.status}).`);
            const idx = String(start + offset).padStart(2, "0");
            const ext = st.audioUrl.endsWith(".mp3") ? "mp3" : "wav";
            const data = new Uint8Array(await resp.arrayBuffer());
            if (!data.length) throw new Error(`Empty audio file for ${st.name}.`);
            return { name: `${slug}/${idx}-${safeFilePart(st.name)}.${ext}`, data };
          }));
          entries.push(...batch);
        }

        const zipBlob = buildZipBlob(entries);
        triggerBlobDownload(zipBlob, `${slug}-stems.zip`);
      }

      setDoneId(id);
      setTimeout(() => {
        setDoneId(null);
        onClose();
      }, 650);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Export failed.");
    } finally {
      setBusyId(null);
    }
  }

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-md"
      onClick={(e) => {
        if (e.target === e.currentTarget && !busyId) onClose();
      }}
    >
      <div className="studio-card w-full max-w-md space-y-4 rounded-2xl p-5">
        <div className="flex items-center justify-between">
          <div>
            <h3 className="text-sm font-bold text-[var(--ink)]">
              Export Session
            </h3>
            <p className="text-xs text-[var(--muted)]">
              Superdough stereo audio &amp; editable Strudel code
            </p>
          </div>
          <button
            type="button"
            disabled={Boolean(busyId)}
            onClick={onClose}
            className="rounded-lg border border-[var(--line)] p-1.5 text-[var(--muted)] hover:border-[var(--accent)] hover:text-[var(--accent)] disabled:opacity-40"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {errorMsg && (
          <div className="rounded-xl border border-red-500/35 bg-red-500/10 px-3 py-2 text-xs text-red-200">
            {errorMsg}
          </div>
        )}

        <div className="space-y-2">
          {items.map(({ id, Icon, title: label, sub }) => {
            const isBusy = busyId === id;
            const isDone = doneId === id;
            return (
              <button
                key={id}
                type="button"
                disabled={Boolean(busyId)}
                onClick={() => void handleExport(id)}
                className="flex w-full items-center justify-between rounded-xl border border-[var(--line)] bg-[var(--paper)] p-3 text-left transition-colors hover:border-[var(--accent)] disabled:opacity-60"
              >
                <div className="flex items-center gap-3">
                  <span className="flex h-8 w-8 items-center justify-center rounded-lg border border-[var(--line)] bg-[var(--panel)] text-[var(--accent)]">
                    {isBusy ? (
                      <Loader2 className="h-4 w-4 animate-spin" />
                    ) : (
                      <Icon className="h-4 w-4" />
                    )}
                  </span>
                  <div>
                    <div className="text-xs font-bold text-[var(--ink)]">
                      {label}
                    </div>
                    <div className="text-xs text-[var(--muted)]">{sub}</div>
                  </div>
                </div>
                <span className="text-xs font-semibold text-[var(--accent)]">
                  {isBusy
                    ? "Packing…"
                    : isDone
                      ? "Done"
                      : id === "strudel_cc"
                        ? "Open"
                        : "Download"}
                </span>
              </button>
            );
          })}
        </div>
      </div>
    </div>
  );
}
