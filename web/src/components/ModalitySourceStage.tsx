"use client";

import { useEffect, useRef, useState } from "react";
import {
  ChevronDown,
  ChevronUp,
  Film,
  Image as ImageIcon,
  Plus,
  Scissors,
  Sparkles,
  Upload,
  Volume2,
  VolumeX,
  X,
} from "lucide-react";
import type { StudioSession } from "@/lib/types";

interface ModalitySourceStageProps {
  session: StudioSession;
  playTime: number;
  playing: boolean;
  abSilent: boolean;
  uploadedImageUrl: string | null;
  uploadedVideoUrl: string | null;
  onToggleSilent: (silent: boolean) => void;
  onSeek: (timeSec: number) => void;
  onReplaceImage: (file: File) => void;
  onReplaceVideo: (file: File) => void;
  onAddCut: () => void;
  onRemoveCut: (index: number) => void;
  onRescoreCuts: () => void;
}

function isUnguidedBrief(brief: string): boolean {
  const b = brief.trim();
  if (!b) return true;
  return /^(?:[\d.]+s clip, scene cuts at \[[^\]]*\]\.\s*)?(?:score this (?:silent )?video(?: clip)? in strudel|create a strudel soundtrack for this image|write a strudel composition that matches this (?:image|visual)|score this scene in strudel(?: code)?)\.?$/i.test(
    b,
  );
}

export function ModalitySourceStage({
  session,
  playTime,
  playing,
  abSilent,
  uploadedImageUrl,
  uploadedVideoUrl,
  onToggleSilent,
  onSeek,
  onReplaceImage,
  onReplaceVideo,
  onAddCut,
  onRemoveCut,
  onRescoreCuts,
}: ModalitySourceStageProps) {
  const realVideoRef = useRef<HTMLVideoElement | null>(null);
  const [filmstripFrames, setFilmstripFrames] = useState<
    Array<{ t: number; src: string }>
  >([]);
  const [cutsOpen, setCutsOpen] = useState(false);

  const activeVideoUrl = uploadedVideoUrl ?? session.videoUrl ?? null;
  const activeImageUrl = uploadedImageUrl ?? session.imageUrl ?? null;

  // Sync active real <video> element playback & seek
  useEffect(() => {
    const vid = realVideoRef.current;
    if (!vid || !activeVideoUrl || session.id !== "video") return;
    if (playing && vid.paused) void vid.play().catch(() => {});
    if (!playing && !vid.paused) vid.pause();
  }, [playing, activeVideoUrl, session.id]);

  useEffect(() => {
    const vid = realVideoRef.current;
    if (!vid || !activeVideoUrl || session.id !== "video") return;
    if (Math.abs(vid.currentTime - playTime) > 0.35) {
      vid.currentTime = playTime;
    }
  }, [playTime, activeVideoUrl, session.id]);

  // Extract REAL 1 FPS thumbnail frames directly from the original video
  useEffect(() => {
    if (session.id !== "video" || !activeVideoUrl) {
      setFilmstripFrames([]);
      return;
    }

    let cancelled = false;
    const vid = document.createElement("video");
    vid.muted = true;
    vid.playsInline = true;
    vid.preload = "auto";
    vid.crossOrigin = "anonymous";
    vid.src = activeVideoUrl;

    const extract = async () => {
      try {
        await new Promise<void>((resolve, reject) => {
          vid.onloadedmetadata = () => resolve();
          vid.onerror = () => reject(new Error("Video metadata failed"));
        });
        if (cancelled) return;

        const dur =
          Number.isFinite(vid.duration) && vid.duration > 0.5
            ? vid.duration
            : session.duration;
        const count = Math.min(16, Math.max(8, Math.round(dur / 1.5)));
        const thumbH = 64;
        const aspect =
          vid.videoWidth && vid.videoHeight
            ? vid.videoWidth / vid.videoHeight
            : 16 / 9;
        const thumbW = Math.max(48, Math.min(140, Math.round(thumbH * aspect)));

        const canvas = document.createElement("canvas");
        canvas.width = thumbW;
        canvas.height = thumbH;
        const ctx = canvas.getContext("2d");
        if (!ctx) return;

        const out: Array<{ t: number; src: string }> = [];
        for (let i = 0; i < count; i++) {
          if (cancelled) return;
          const t = Math.min(dur - 0.08, (i / count) * dur + 0.1);
          await new Promise<void>((resolve) => {
            const done = () => {
              vid.removeEventListener("seeked", done);
              resolve();
            };
            vid.addEventListener("seeked", done);
            vid.currentTime = Math.max(0, t);
          });
          if (cancelled) return;
          ctx.drawImage(vid, 0, 0, thumbW, thumbH);
          out.push({
            t: Number(t.toFixed(1)),
            src: canvas.toDataURL("image/jpeg", 0.68),
          });
        }
        if (!cancelled) setFilmstripFrames(out);
      } catch {
        if (!cancelled) setFilmstripFrames([]);
      } finally {
        vid.src = "";
      }
    };

    void extract();
    return () => {
      cancelled = true;
      vid.src = "";
    };
  }, [session.id, activeVideoUrl, session.duration]);

  const cuts = session.cuts ?? [];
  const nearCut =
    playing && cuts.some((c) => Math.abs(playTime - c.t) < 0.25);

  return (
    <section className="studio-card overflow-hidden rounded-2xl">
      {/* 1A. VIDEO SOURCE VIEW (7/5 Side-by-Side Split above Full-Width Filmstrip) */}
      {session.id === "video" && (
        <div>
          <div className="grid grid-cols-1 border-b border-[var(--line)] md:grid-cols-12">
            {/* Left (7 cols): 16:9 Video Monitor */}
            <div className="relative flex h-64 w-full items-center justify-center border-b border-[var(--line)] bg-[#090908] md:col-span-7 md:h-[300px] md:border-r md:border-b-0">
              {activeVideoUrl ? (
                <video
                  ref={realVideoRef}
                  src={activeVideoUrl}
                  muted
                  playsInline
                  className="h-full w-full object-contain"
                />
              ) : (
                <div className="flex flex-col items-center gap-2 text-xs text-[var(--muted)]">
                  <Film className="h-6 w-6 opacity-50" />
                  <span>Attach a silent video to preview</span>
                </div>
              )}

              {/* Top HUD: Timecode */}
              <div className="pointer-events-none absolute top-3 left-3 flex items-center gap-2 rounded-lg border border-white/15 bg-[#121210]/82 px-2.5 py-1 font-mono text-xs text-[#f6f4ec] backdrop-blur">
                <span className="h-2 w-2 rounded-full bg-[#d9634c]" />
                <span className="mono-nums font-semibold">
                  00:{playTime.toFixed(2).padStart(5, "0")}
                </span>
                <span className="text-white/60">
                  / 00:{session.duration.toFixed(2).padStart(5, "0")}
                </span>
              </div>

              {/* Bottom HUD: A/B Audio Toggle & Cut Sync */}
              <div className="absolute right-3 bottom-3 left-3 flex items-center justify-between gap-2">
                <div className="flex items-center gap-1 rounded-lg border border-white/15 bg-[#121210]/85 p-0.5 text-xs backdrop-blur">
                  <button
                    type="button"
                    onClick={() => onToggleSilent(false)}
                    className={`inline-flex items-center gap-1 rounded-md px-2.5 py-1 font-semibold transition-colors ${
                      !abSilent
                        ? "bg-[var(--accent)] text-[var(--accent-ink)]"
                        : "text-white/70 hover:text-white"
                    }`}
                  >
                    <Volume2 className="h-3 w-3" />
                    <span>TuneVLM Score</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => onToggleSilent(true)}
                    className={`inline-flex items-center gap-1 rounded-md px-2.5 py-1 font-semibold transition-colors ${
                      abSilent
                        ? "bg-[var(--accent)] text-[var(--accent-ink)]"
                        : "text-white/70 hover:text-white"
                    }`}
                  >
                    <VolumeX className="h-3 w-3" />
                    <span>Original (Silent)</span>
                  </button>
                </div>

                <div
                  className={`inline-flex items-center gap-1.5 rounded-lg border border-[#e6a564] bg-[#121210]/90 px-2.5 py-1 font-mono text-xs text-[#f2c480] backdrop-blur transition-opacity ${
                    nearCut ? "opacity-100" : "opacity-0"
                  }`}
                >
                  <Scissors className="h-3 w-3" />
                  <span>CUT SYNC</span>
                </div>
              </div>
            </div>

            {/* Right (5 cols): Video Input & Direction Panel (matching Image mode) */}
            <div className="flex flex-col justify-between gap-3 p-4 md:col-span-5">
              <div className="space-y-2.5">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-bold uppercase tracking-wider text-[var(--muted)]">
                    Video Input &amp; Direction
                  </span>
                  <span className="rounded-md border border-[var(--line)] bg-[var(--ochre-soft)] px-2 py-0.5 font-mono text-[11px] font-medium text-[var(--ochre)]">
                    {isUnguidedBrief(session.brief)
                      ? "Unguided Video"
                      : "Guided Video"}
                  </span>
                </div>
                <p className="text-sm leading-relaxed text-[var(--ink-soft)]">
                  {session.brief || "Score this silent video clip in Strudel."}
                </p>
              </div>

              <div className="flex flex-wrap items-center justify-between gap-2 border-t border-[var(--line)] pt-3 text-xs text-[var(--muted)]">
                <span className="truncate font-mono">
                  {session.fileName ?? "clip.mp4"} · {session.duration.toFixed(1)}s ·{" "}
                  {cuts.length} {cuts.length === 1 ? "cut" : "cuts"}
                </span>
                <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-[var(--line-strong)] bg-[var(--panel)] px-2.5 py-1 text-xs font-semibold text-[var(--ink-soft)] transition-colors hover:border-[var(--accent)] hover:text-[var(--accent)]">
                  <Upload className="h-3 w-3" />
                  <span>Replace</span>
                  <input
                    type="file"
                    accept="video/*"
                    className="hidden"
                    onChange={(e) => {
                      const f = e.target.files?.[0];
                      e.target.value = "";
                      if (f) onReplaceVideo(f);
                    }}
                  />
                </label>
              </div>
            </div>
          </div>

          {/* REAL 1 FPS Video Filmstrip + Integrated Collapsible Scene Cuts */}
          <div className="bg-[var(--panel-recessed)]/55 p-3">
            <div className="mb-1.5 flex flex-wrap items-center justify-between gap-2 px-0.5 text-xs text-[var(--muted)]">
              <span className="inline-flex items-center gap-1.5 font-mono text-[11px] uppercase tracking-wider">
                <Film className="h-3 w-3" />
                <span>Video Filmstrip &amp; Cut Rail</span>
              </span>

              <div className="flex items-center gap-2">
                <span className="hidden text-[11px] sm:inline">
                  Click rail to scrub
                </span>
                <button
                  type="button"
                  onClick={() => setCutsOpen((o) => !o)}
                  className={`inline-flex items-center gap-1 rounded-md border px-2 py-0.5 font-mono text-[11px] font-medium transition-colors ${
                    cutsOpen
                      ? "border-[var(--ochre)]/60 bg-[var(--ochre-soft)] text-[var(--ochre)]"
                      : "border-[var(--line)] bg-[var(--panel)] text-[var(--ink-soft)] hover:border-[var(--ochre)]/60 hover:text-[var(--ink)]"
                  }`}
                >
                  <Scissors className="h-3 w-3" />
                  <span>Cuts ({cuts.length})</span>
                  {cutsOpen ? (
                    <ChevronUp className="h-3 w-3" />
                  ) : (
                    <ChevronDown className="h-3 w-3" />
                  )}
                </button>
              </div>
            </div>

            {/* Real Video Frame Filmstrip Rail */}
            <div
              onClick={(e) => {
                const r = e.currentTarget.getBoundingClientRect();
                const pct = Math.max(
                  0,
                  Math.min(1, (e.clientX - r.left) / r.width),
                );
                onSeek(pct * session.duration);
              }}
              className="relative flex h-14 cursor-pointer overflow-hidden rounded-lg border border-[var(--line-strong)] bg-[#0b0b09] select-none"
            >
              {filmstripFrames.length > 0 ? (
                filmstripFrames.map((fr, idx) => (
                  <div
                    key={`${fr.t}-${idx}`}
                    className="relative h-full flex-1 overflow-hidden border-r border-black/40 last:border-r-0"
                  >
                    {/* eslint-disable-next-line @next/next/no-img-element */}
                    <img
                      src={fr.src}
                      alt=""
                      draggable={false}
                      className="h-full w-full object-cover"
                    />
                    <span className="pointer-events-none absolute bottom-0.5 left-1 rounded bg-black/65 px-1 font-mono text-[9px] text-white/85">
                      {Math.round(fr.t)}s
                    </span>
                  </div>
                ))
              ) : (
                <div className="flex h-full w-full items-center justify-center font-mono text-[11px] text-[var(--muted)]">
                  Extracting video frames…
                </div>
              )}

              {/* Amber Cut Markers (interactive hover tooltips) */}
              <div className="pointer-events-none absolute inset-0">
                {cuts.map((c, idx) => (
                  <div
                    key={`${c.t}-${idx}`}
                    title={`${c.label} · ${c.t.toFixed(1)}s`}
                    className="pointer-events-auto absolute top-0 bottom-0 w-1 -translate-x-1/2 cursor-pointer bg-[#e6a564]/90 transition-colors hover:bg-[#ffcf8b]"
                    style={{ left: `${(c.t / session.duration) * 100}%` }}
                    onClick={(e) => {
                      e.stopPropagation();
                      onSeek(c.t);
                    }}
                  >
                    <span className="pointer-events-none absolute top-0.5 left-1/2 -translate-x-1/2 rounded bg-[#e6a564] px-1 py-0.5 font-mono text-[9px] font-bold leading-none text-[#1e1a12]">
                      {c.t.toFixed(1)}s
                    </span>
                  </div>
                ))}
              </div>

              {/* Live Playhead */}
              <div
                className="pointer-events-none absolute top-0 bottom-0 w-0.5 bg-[var(--accent)] shadow-[0_0_6px_rgba(224,90,43,0.9)]"
                style={{
                  left: `${Math.min(100, (playTime / session.duration) * 100)}%`,
                }}
              />
            </div>

            {/* Integrated Collapsible Cuts Strip (Closed by default) */}
            {cutsOpen && (
              <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2 rounded-xl border border-[var(--line)] bg-[var(--paper)]/85 px-3 py-2">
                <div className="flex flex-wrap items-center gap-1.5">
                  {cuts.length === 0 ? (
                    <span className="text-xs text-[var(--muted)]">
                      No scene cuts marked yet.
                    </span>
                  ) : (
                    cuts.map((cut, idx) => (
                      <div
                        key={`${cut.t}-${idx}`}
                        onClick={() => onSeek(cut.t)}
                        title={cut.cue}
                        className="inline-flex cursor-pointer items-center gap-1 rounded-md border border-[var(--line)] bg-[var(--panel)] px-2 py-0.5 font-mono text-[11px] text-[var(--ink-soft)] transition-colors hover:border-[var(--ochre)] hover:text-[var(--ink)]"
                      >
                        <span className="font-semibold text-[var(--ochre)]">
                          {cut.t.toFixed(1)}s
                        </span>
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation();
                            onRemoveCut(idx);
                          }}
                          title="Remove cut"
                          className="ml-0.5 rounded p-0.5 text-[var(--muted)] hover:text-[var(--berry)]"
                        >
                          <X className="h-2.5 w-2.5" />
                        </button>
                      </div>
                    ))
                  )}
                </div>

                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    onClick={onAddCut}
                    className="inline-flex items-center gap-1 rounded-md border border-[var(--line)] bg-[var(--panel)] px-2 py-1 text-[11px] font-semibold text-[var(--ink-soft)] transition-colors hover:border-[var(--accent)] hover:text-[var(--accent)]"
                  >
                    <Plus className="h-3 w-3" />
                    <span>Mark cut</span>
                  </button>
                  <button
                    type="button"
                    onClick={onRescoreCuts}
                    className="inline-flex items-center gap-1 rounded-md border border-[var(--accent)]/40 bg-[var(--accent-soft)] px-2.5 py-1 text-[11px] font-semibold text-[var(--accent)] transition-colors hover:bg-[var(--accent)] hover:text-[var(--accent-ink)]"
                  >
                    <Sparkles className="h-3 w-3" />
                    <span>Re-score cuts</span>
                  </button>
                </div>
              </div>
            )}
          </div>
        </div>
      )}

      {/* 1B. IMAGE SOURCE VIEW (Matching 7/5 Side-by-Side Split, zero cropping) */}
      {session.id === "image" && (
        <div className="grid grid-cols-1 md:grid-cols-12">
          <div className="relative flex h-64 w-full items-center justify-center border-b border-[var(--line)] bg-[#090908] p-2.5 md:col-span-7 md:h-[300px] md:border-r md:border-b-0">
            {activeImageUrl ? (
              // eslint-disable-next-line @next/next/no-img-element
              <img
                src={activeImageUrl}
                alt={session.title}
                className="max-h-full max-w-full rounded-lg object-contain"
              />
            ) : (
              <div className="flex flex-col items-center gap-2 text-xs text-[var(--muted)]">
                <ImageIcon className="h-6 w-6 opacity-50" />
                <span>Attach an image to preview</span>
              </div>
            )}
          </div>
          <div className="flex flex-col justify-between gap-3 p-4 md:col-span-5">
            <div className="space-y-2.5">
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-bold uppercase tracking-wider text-[var(--muted)]">
                  Image Input &amp; Direction
                </span>
                <span className="rounded-md border border-[var(--line)] bg-[var(--clay-soft)] px-2 py-0.5 font-mono text-[11px] font-medium text-[var(--clay)]">
                  {isUnguidedBrief(session.brief)
                    ? "Unguided Image"
                    : "Guided Image"}
                </span>
              </div>
              <p className="text-sm leading-relaxed text-[var(--ink-soft)]">
                {session.brief}
              </p>
            </div>
            <div className="flex flex-wrap items-center justify-between gap-2 border-t border-[var(--line)] pt-3 text-xs text-[var(--muted)]">
              <span className="truncate font-mono">
                {session.fileName ?? "uploaded.jpg"}
              </span>
              <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-[var(--line-strong)] bg-[var(--panel)] px-2.5 py-1 text-xs font-semibold text-[var(--ink-soft)] transition-colors hover:border-[var(--accent)] hover:text-[var(--accent)]">
                <Upload className="h-3 w-3" />
                <span>Replace</span>
                <input
                  type="file"
                  accept="image/*"
                  className="hidden"
                  onChange={(e) => {
                    const f = e.target.files?.[0];
                    e.target.value = "";
                    if (f) onReplaceImage(f);
                  }}
                />
              </label>
            </div>
          </div>
        </div>
      )}

      {/* 1C. TEXT SOURCE VIEW */}
      {session.id === "text" && (
        <div className="space-y-3 p-4">
          <div className="flex items-center justify-between gap-2">
            <span className="text-xs font-bold uppercase tracking-wider text-[var(--muted)]">
              Prompt Brief
            </span>
          </div>
          <p className="font-display text-2xl leading-snug text-[var(--ink)]">
            “{session.brief}”
          </p>
          <div className="flex flex-wrap items-center gap-1.5">
            {(session.tags ?? []).map((tag) => (
              <span
                key={tag}
                className="rounded-lg border border-[var(--line)] bg-[var(--paper)] px-2.5 py-1 font-mono text-[11px] text-[var(--ink-soft)]"
              >
                {tag}
              </span>
            ))}
          </div>
        </div>
      )}
    </section>
  );
}
