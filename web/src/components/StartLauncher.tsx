"use client";

import { useCallback, useEffect, useState } from "react";
import {
  AlignLeft,
  ArrowRight,
  Film,
  Image as ImageIcon,
  Music,
  X,
} from "lucide-react";
import { withBasePath } from "@/lib/config";
import { HOMEPAGE_SHOWCASE } from "@/lib/mock-data";
import type { Modality, PendingAttachment } from "@/lib/types";
import { encodeImageFileBase64, prepareVideoClientSide } from "@/lib/media-prep";

const SAMPLE_PROMPTS: Array<{ label: string; prompt: string }> = [
  {
    label: "Lo-Fi Rhodes · 94 BPM",
    prompt:
      "Warm 94 BPM lo-fi jazz beat in F minor with dusty electric piano chords, deep finger bass, and brushed swing drums.",
  },
  {
    label: "French House · 124 BPM",
    prompt:
      "Upbeat 124 BPM French house groove in A minor with filtered disco strings, funky slap bass, and punchy 909 four-on-the-floor kicks.",
  },
  {
    label: "Rainy Chamber · 76 BPM",
    prompt:
      "Intimate 76 BPM neo-classical piece in D minor featuring solo acoustic piano arpeggios, sustained cello anchor, and delicate glockenspiel accents.",
  },
  {
    label: "Liquid DnB · 172 BPM",
    prompt:
      "Kinetic 172 BPM liquid drum & bass track in Eb minor with lush warm pads, Rhodes chords, rolling sub-bass, and crisp 909 breakbeats.",
  },
];

const SAMPLE_MEDIA: Array<{
  kind: "image" | "video";
  label: string;
  fileName: string;
  url: string;
  mime: string;
  prompt?: string;
}> = [
  {
    kind: "video",
    label: "Twilight Skyline Drone (18s · 2 cuts)",
    fileName: "js_vid_07_night_drone.mp4",
    url: withBasePath("/audit/videos/js_vid_07_night_drone.mp4"),
    mime: "video/mp4",
  },
  {
    kind: "video",
    label: "Sunset Dragon Reveal (18s · 6 cuts)",
    fileName: "js_vid_12_sunset_dragon.mp4",
    url: withBasePath("/audit/videos/js_vid_12_sunset_dragon.mp4"),
    mime: "video/mp4",
  },
  {
    kind: "image",
    label: "Hokusai · The Great Wave",
    fileName: "js_img_01_great_wave.jpg",
    url: withBasePath("/audit/images/js_img_01_great_wave.jpg"),
    mime: "image/jpeg",
  },
  {
    kind: "image",
    label: "Shinjuku Neon Night",
    fileName: "js_img_07_tokyo_neon.jpg",
    url: withBasePath("/audit/images/js_img_07_tokyo_neon.jpg"),
    mime: "image/jpeg",
  },
];

interface StartLauncherProps {
  onCompose: (opts: {
    modality: Modality;
    prompt: string;
    attachment?: PendingAttachment | null;
  }) => void;
  onOpenExample: (modality: Modality) => void;
}

export function StartLauncher({
  onCompose,
  onOpenExample,
}: StartLauncherProps) {
  const [prompt, setPrompt] = useState("");
  const [attachment, setAttachment] = useState<PendingAttachment | null>(null);
  const [preppingMedia, setPreppingMedia] = useState(false);
  const [dragging, setDragging] = useState(false);

  const handleFile = useCallback(async (file: File, kind: "image" | "video") => {
    const url = URL.createObjectURL(file);
    setPreppingMedia(true);
    try {
      if (kind === "image") {
        const imageBase64 = await encodeImageFileBase64(file);
        setAttachment({ type: "image", name: file.name, url, imageBase64 });
      } else {
        const prep = await prepareVideoClientSide(file);
        setAttachment({
          type: "video",
          name: file.name,
          url,
          framesBase64: prep.framesBase64,
          sceneCuts: prep.sceneCutsSec,
          durationSec: prep.durationSec,
        });
      }
    } catch {
      setAttachment({ type: kind, name: file.name, url });
    } finally {
      setPreppingMedia(false);
    }
  }, []);

  // Support Cmd+V / Ctrl+V image paste anywhere on the Composer screen (screenshots & copied images)
  useEffect(() => {
    const onPaste = (e: ClipboardEvent) => {
      const items = e.clipboardData?.items;
      let pastedImage: File | null = null;
      if (items) {
        for (const item of Array.from(items)) {
          if (item.type.startsWith("image/")) {
            pastedImage = item.getAsFile();
            if (pastedImage) break;
          }
        }
      }
      if (!pastedImage && e.clipboardData?.files?.length) {
        const candidate = Array.from(e.clipboardData.files).find((f) =>
          f.type.startsWith("image/"),
        );
        if (candidate) pastedImage = candidate;
      }
      if (!pastedImage) return;

      e.preventDefault();
      const ext = pastedImage.type.split("/")[1]?.replace("jpeg", "jpg") || "png";
      const fileName =
        pastedImage.name && pastedImage.name !== "image.png"
          ? pastedImage.name
          : `pasted-image.${ext}`;
      const namedFile = new File([pastedImage], fileName, {
        type: pastedImage.type || "image/png",
      });
      void handleFile(namedFile, "image");
    };

    window.addEventListener("paste", onPaste);
    return () => window.removeEventListener("paste", onPaste);
  }, [handleFile]);

  async function handleSampleMedia(sample: (typeof SAMPLE_MEDIA)[number]) {
    setPreppingMedia(true);
    try {
      const resp = await fetch(sample.url);
      if (!resp.ok) throw new Error("Failed to load sample asset");
      const blob = await resp.blob();
      const file = new File([blob], sample.fileName, { type: sample.mime });
      await handleFile(file, sample.kind);
      if (sample.prompt) setPrompt(sample.prompt);
    } catch {
      setPreppingMedia(false);
    }
  }

  function submitForm(e: React.FormEvent) {
    e.preventDefault();
    const clean = prompt.trim();
    if (!clean && !attachment) return;
    const modality: Modality = attachment?.type ?? "text";
    onCompose({ modality, prompt: clean, attachment });
  }

  return (
    <main className="relative z-10 mx-auto flex w-full max-w-6xl flex-1 flex-col justify-center gap-10 px-4 py-10 sm:px-8 sm:py-14">
      {/* Editorial Hero */}
      <div className="mx-auto max-w-3xl space-y-4 text-center">
        <div className="inline-flex items-center gap-2.5 rounded-full border border-[var(--line-strong)] bg-[var(--panel)] px-3.5 py-1.5 font-mono text-xs font-medium text-[var(--ink-soft)] backdrop-blur-md">
          <span className="loading-wave h-3.5 text-[var(--accent)]" aria-hidden="true">
            {[0, 1, 2, 3].map((b) => (
              <i key={b} style={{ ["--bar" as string]: b, height: "12px", width: "2px" }} />
            ))}
          </span>
          <span>Gemma 4 12B · Multimodal Strudel Studio</span>
        </div>

        <h1 className="font-display text-5xl leading-[0.95] tracking-[-0.028em] text-[var(--ink)] sm:text-7xl">
          Score any moment, in{" "}
          <em className="text-[var(--accent)]">live code.</em>
        </h1>

        <p className="mx-auto max-w-2xl text-sm leading-relaxed text-[var(--muted)] sm:text-base">
          Drop a silent video, an image, or a musical brief. TuneVLM composes
          multi-stem Strudel music and opens an interactive studio right in your
          browser.
        </p>
      </div>

      {/* Multimodal Composer Deck */}
      <form
        onSubmit={submitForm}
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          const f = e.dataTransfer?.files?.[0];
          if (!f) return;
          if (f.type.startsWith("video/")) void handleFile(f, "video");
          else if (f.type.startsWith("image/")) void handleFile(f, "image");
        }}
        className={`studio-card mx-auto w-full max-w-4xl overflow-hidden rounded-3xl transition-all ${
          dragging
            ? "border-[var(--accent)] ring-2 ring-[var(--accent)]/35"
            : "hover:border-[var(--line-strong)]"
        }`}
      >
        <div className="composer-glow-line h-[2px] w-full opacity-80" />

        {attachment && (
          <div className="flex items-center justify-between gap-3 px-5 pt-4 pb-1">
            <div className="flex min-w-0 items-center gap-3 rounded-xl border border-[var(--line-strong)] bg-[var(--panel-recessed)] p-2 pr-3">
              <div className="flex h-12 w-12 shrink-0 items-center justify-center overflow-hidden rounded-lg border border-[var(--line)] bg-[#0e0e0c]">
                {attachment.type === "image" ? (
                  // eslint-disable-next-line @next/next/no-img-element
                  <img
                    src={attachment.url}
                    alt=""
                    className="h-full w-full object-cover"
                  />
                ) : (
                  <Film className="h-5 w-5 text-[var(--slate)]" />
                )}
              </div>
              <div className="min-w-0">
                <div className="truncate text-xs font-semibold text-[var(--ink)]">
                  {attachment.name}
                </div>
                <div className="truncate font-mono text-[11px] text-[var(--muted)]">
                  {attachment.type === "video"
                    ? `${attachment.durationSec ?? 15}s · ${attachment.framesBase64?.length ?? 15} frames · ${attachment.sceneCuts?.length ?? 0} cuts detected`
                    : "1024px JPEG · Ready for Image Studio"}
                </div>
              </div>
              <button
                type="button"
                onClick={() => setAttachment(null)}
                aria-label="Remove attachment"
                className="ml-1 rounded-md p-1 text-[var(--muted)] hover:text-[var(--berry)]"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
            <span className="hidden text-xs text-[var(--muted)] sm:inline">
              Prompt optional for visual scoring
            </span>
          </div>
        )}

        <div className="p-5 pb-3 sm:p-6 sm:pb-3">
          <textarea
            rows={4}
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                submitForm(e);
              }
            }}
            placeholder="Describe the music you want to hear, or attach a silent video or image and leave this blank for automatic visual scoring..."
            className="w-full resize-none bg-transparent text-base leading-relaxed text-[var(--ink)] outline-none placeholder:text-[var(--muted)]/80"
          />
        </div>

        <div className="flex flex-wrap items-center justify-between gap-3 border-t border-[var(--line)] bg-[var(--panel-recessed)] px-4 py-3.5 sm:px-5">
          <div className="flex flex-wrap items-center gap-2">
            <label className="inline-flex cursor-pointer items-center gap-2 rounded-xl border border-[var(--line-strong)] bg-[var(--panel)] px-3.5 py-2 text-xs font-semibold text-[var(--ink-soft)] transition-all hover:border-[var(--slate)] hover:text-[var(--ink)]">
              <Film className="h-4 w-4 text-[var(--slate)]" />
              <span>{preppingMedia ? "Prepping..." : "Add Video"}</span>
              <input
                type="file"
                accept="video/*"
                className="hidden"
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  e.target.value = "";
                  if (f) void handleFile(f, "video");
                }}
              />
            </label>
            <label className="inline-flex cursor-pointer items-center gap-2 rounded-xl border border-[var(--line-strong)] bg-[var(--panel)] px-3.5 py-2 text-xs font-semibold text-[var(--ink-soft)] transition-all hover:border-[var(--clay)] hover:text-[var(--ink)]">
              <ImageIcon className="h-4 w-4 text-[var(--clay)]" />
              <span>Add Image</span>
              <input
                type="file"
                accept="image/*"
                className="hidden"
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  e.target.value = "";
                  if (f) void handleFile(f, "image");
                }}
              />
            </label>
            <span className="ml-1 hidden text-xs text-[var(--muted)] sm:inline">
              or drag, drop, or paste (⌘V) an image
            </span>
          </div>

          <div className="ml-auto flex items-center gap-2.5">
            <button
              type="submit"
              disabled={preppingMedia}
              className="studio-cta inline-flex items-center gap-2 rounded-xl px-5 py-2.5 text-xs font-semibold transition-all disabled:opacity-60 sm:text-sm"
            >
              <span>Compose</span>
              <ArrowRight className="h-4 w-4" />
            </button>
          </div>
        </div>
      </form>

      {/* Quick Try-It Prompts + Sample Images & Videos for Live Scoring */}
      <div className="mx-auto w-full max-w-4xl space-y-2.5">
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="mr-1 font-mono text-[10px] font-semibold uppercase tracking-wider text-[var(--muted)]">
            Try a prompt
          </span>
          {SAMPLE_PROMPTS.map((sp) => (
            <button
              key={sp.label}
              type="button"
              onClick={() => {
                setAttachment(null);
                setPrompt(sp.prompt);
              }}
              className="inline-flex items-center gap-1.5 rounded-full border border-[var(--line)] bg-[var(--panel)] px-3 py-1 text-xs font-medium text-[var(--ink-soft)] transition-colors hover:border-[var(--accent)] hover:text-[var(--ink)]"
            >
              <Music className="h-3 w-3 text-[var(--accent)]" />
              <span>{sp.label}</span>
            </button>
          ))}
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          <span className="mr-1 font-mono text-[10px] font-semibold uppercase tracking-wider text-[var(--muted)]">
            Or attach media
          </span>
          {SAMPLE_MEDIA.map((sm) => (
            <button
              key={sm.fileName}
              type="button"
              disabled={preppingMedia}
              onClick={() => void handleSampleMedia(sm)}
              className="inline-flex items-center gap-1.5 rounded-full border border-[var(--line)] bg-[var(--panel)] px-3 py-1 text-xs font-medium text-[var(--ink-soft)] transition-colors hover:border-[var(--line-strong)] hover:text-[var(--ink)] disabled:opacity-50"
            >
              {sm.kind === "video" ? (
                <Film className="h-3 w-3 text-[var(--ochre)]" />
              ) : (
                <ImageIcon className="h-3 w-3 text-[var(--clay)]" />
              )}
              <span>{sm.label}</span>
            </button>
          ))}
        </div>
      </div>

      {/* Real Code2Music-Omni Multimodal Samples */}
      <section className="space-y-4">
        <div className="flex items-center justify-between gap-2 px-1">
          <h2 className="text-xs font-bold uppercase tracking-wider text-[var(--muted)]">
            Or explore real Code2Music-Omni examples
          </h2>
        </div>

        <div className="grid grid-cols-1 gap-5 md:grid-cols-3">
          {/* Real Video Sample */}
          <button
            type="button"
            onClick={() => onOpenExample("video")}
            className="studio-card group flex flex-col overflow-hidden rounded-2xl text-left transition-all duration-300 hover:-translate-y-1 hover:border-[var(--ochre)]/70"
          >
            <div className="relative flex h-44 w-full items-center justify-center overflow-hidden border-b border-[var(--line)] bg-[#090908] sm:h-48">
              {HOMEPAGE_SHOWCASE.video.videoUrl && (
                <video
                  src={HOMEPAGE_SHOWCASE.video.videoUrl}
                  autoPlay
                  muted
                  loop
                  playsInline
                  preload="metadata"
                  className="h-full w-full object-contain transition-transform duration-500 group-hover:scale-[1.02]"
                />
              )}
              <div className="pointer-events-none absolute inset-0 bg-gradient-to-t from-black/65 via-transparent to-black/25" />
              <span className="absolute top-3 left-3 inline-flex items-center gap-1.5 rounded-lg border border-white/15 bg-[#121210]/85 px-2.5 py-1 text-xs font-semibold text-[var(--ink)] backdrop-blur-md">
                <Film className="h-3.5 w-3.5 text-[var(--ochre)]" />
                <span>Video Score</span>
              </span>
              <span className="absolute right-3 bottom-3 rounded-lg border border-white/12 bg-[#121210]/85 px-2.5 py-1 font-mono text-xs text-[var(--ochre)] backdrop-blur-md">
                {HOMEPAGE_SHOWCASE.video.badge}
              </span>
            </div>
            <div className="flex flex-1 flex-col justify-between space-y-3 p-5">
              <p className="line-clamp-3 text-xs leading-relaxed text-[var(--ink-soft)]">
                {HOMEPAGE_SHOWCASE.video.promptPreview}
              </p>
              <div className="flex items-center justify-between border-t border-[var(--line)] pt-3 text-xs">
                <span className="font-mono text-[11px] text-[var(--muted)]">
                  {HOMEPAGE_SHOWCASE.video.meta}
                </span>
                <span className="inline-flex items-center gap-1 font-semibold text-[var(--ochre)]">
                  Open
                  <ArrowRight className="h-3.5 w-3.5 transition-transform group-hover:translate-x-0.5" />
                </span>
              </div>
            </div>
          </button>

          {/* Real Image Sample */}
          <button
            type="button"
            onClick={() => onOpenExample("image")}
            className="studio-card group flex flex-col overflow-hidden rounded-2xl text-left transition-all duration-300 hover:-translate-y-1 hover:border-[var(--accent)]/70"
          >
            <div className="relative flex h-44 w-full items-center justify-center overflow-hidden border-b border-[var(--line)] bg-[#090908] sm:h-48">
              {HOMEPAGE_SHOWCASE.image.imageUrl && (
                // eslint-disable-next-line @next/next/no-img-element
                <img
                  src={HOMEPAGE_SHOWCASE.image.imageUrl}
                  alt={HOMEPAGE_SHOWCASE.image.title}
                  className="h-full w-full object-contain transition-transform duration-500 group-hover:scale-[1.02]"
                />
              )}
              <div className="pointer-events-none absolute inset-0 bg-gradient-to-t from-black/65 via-transparent to-black/25" />
              <span className="absolute top-3 left-3 inline-flex items-center gap-1.5 rounded-lg border border-white/15 bg-[#121210]/85 px-2.5 py-1 text-xs font-semibold text-[var(--ink)] backdrop-blur-md">
                <ImageIcon className="h-3.5 w-3.5 text-[var(--accent)]" />
                <span>Image Score</span>
              </span>
              <span className="absolute right-3 bottom-3 rounded-lg border border-white/12 bg-[#121210]/85 px-2.5 py-1 font-mono text-xs text-[var(--accent)] backdrop-blur-md">
                {HOMEPAGE_SHOWCASE.image.badge}
              </span>
            </div>
            <div className="flex flex-1 flex-col justify-between space-y-3 p-5">
              <p className="line-clamp-3 text-xs leading-relaxed text-[var(--ink-soft)]">
                {HOMEPAGE_SHOWCASE.image.promptPreview}
              </p>
              <div className="flex items-center justify-between border-t border-[var(--line)] pt-3 text-xs">
                <span className="font-mono text-[11px] text-[var(--muted)]">
                  {HOMEPAGE_SHOWCASE.image.meta}
                </span>
                <span className="inline-flex items-center gap-1 font-semibold text-[var(--accent)]">
                  Open
                  <ArrowRight className="h-3.5 w-3.5 transition-transform group-hover:translate-x-0.5" />
                </span>
              </div>
            </div>
          </button>

          {/* Real Text Sample */}
          <button
            type="button"
            onClick={() => onOpenExample("text")}
            className="studio-card group flex flex-col overflow-hidden rounded-2xl text-left transition-all duration-300 hover:-translate-y-1 hover:border-[var(--sage)]/70"
          >
            <div className="relative h-44 w-full overflow-hidden border-b border-[var(--line)] bg-[#0f100e] p-4 pt-12 sm:h-48">
              <pre className="overflow-hidden font-mono text-[11px] leading-relaxed text-[var(--ink-soft)]/85">
                {HOMEPAGE_SHOWCASE.text.codeSnippet}
              </pre>
              <div className="pointer-events-none absolute inset-x-0 bottom-0 h-14 bg-gradient-to-t from-[#0f100e] to-transparent" />
              <span className="absolute top-3 left-3 inline-flex items-center gap-1.5 rounded-lg border border-white/15 bg-[#121210]/85 px-2.5 py-1 text-xs font-semibold text-[var(--ink)] backdrop-blur-md">
                <AlignLeft className="h-3.5 w-3.5 text-[var(--sage)]" />
                <span>Text Studio</span>
              </span>
              <span className="absolute right-3 bottom-3 rounded-lg border border-white/12 bg-[#121210]/85 px-2.5 py-1 font-mono text-xs text-[var(--sage)] backdrop-blur-md">
                {HOMEPAGE_SHOWCASE.text.badge}
              </span>
            </div>
            <div className="flex flex-1 flex-col justify-between space-y-3 p-5">
              <p className="line-clamp-3 text-xs leading-relaxed text-[var(--ink-soft)]">
                {HOMEPAGE_SHOWCASE.text.promptPreview}
              </p>
              <div className="flex items-center justify-between border-t border-[var(--line)] pt-3 text-xs">
                <span className="font-mono text-[11px] text-[var(--muted)]">
                  {HOMEPAGE_SHOWCASE.text.meta}
                </span>
                <span className="inline-flex items-center gap-1 font-semibold text-[var(--sage)]">
                  Open
                  <ArrowRight className="h-3.5 w-3.5 transition-transform group-hover:translate-x-0.5" />
                </span>
              </div>
            </div>
          </button>
        </div>
      </section>
    </main>
  );
}
