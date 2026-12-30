"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Check,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  Code2,
  Copy,
  Download,
  FileCode2,
  Film,
  Image as ImageIcon,
  MessageSquareText,
  Music,
  Pause,
  Play,
  RotateCcw,
  Sparkles,
  User,
} from "lucide-react";
import auditData from "@/data/listening-audit.json";
import { withBasePath } from "@/lib/config";

export interface SceneCut {
  cut_sec?: number;
  time_sec?: number;
  strength?: number;
}

export interface EditDiffLine {
  kind: string;
  text: string;
}

export interface AuditSample {
  id: string;
  sampleId: string;
  title?: string;
  pack: "eval" | "dataset" | "judge-suite" | string;
  stageId: string;
  modality: "text" | "edit" | "image" | "video" | string;
  source: string;
  promptStyle: string;
  durationSec: number | null;
  prompt: unknown;
  imageUrl: string | null;
  videoUrl?: string | null;
  sceneCuts: SceneCut[];
  audioUrl: string | null;
  referenceAudioUrl: string | null;
  goldAudioUrl: string | null;
  thinking: string;
  strudelCode: string;
  goldCode: string | null;
  editDiff: EditDiffLine[];
  metrics: {
    clap?: number | null;
    visAud?: number | null;
    ce?: number | null;
    pq?: number | null;
    cutSyncMs?: number | null;
    bpm?: number | null;
    composite?: number | null;
  };
}

export type AuditVerdict = "accept" | "borderline" | "reject" | "";

export interface AuditRating {
  sampleId: string;
  pack: string;
  modality: string;
  musicality: number;
  alignment: number;
  idiomaticity: number;
  verdict: AuditVerdict;
  flags: string[];
  notes: string;
  updatedAt: string;
}

const STORAGE_KEY_RATINGS_PREFIX = "tunevlm.judge_suite.ratings.v1.";
const STORAGE_KEY_RATER = "tunevlm.audit.rater.v1";

function ratingsStorageKey(rater: string): string {
  return `${STORAGE_KEY_RATINGS_PREFIX}${rater.trim() || "rater-1"}`;
}

const ISSUE_FLAGS = [
  "Tempo Mismatch",
  "Visual Disconnect",
  "Cut Missed",
  "Repetitive / Loop",
  "Mix / Balance",
  "Edit Incomplete",
  "Audio Leak",
] as const;

const RUBRIC_AXES: Array<{
  key: "musicality" | "alignment" | "idiomaticity";
  title: string;
  hint: string;
}> = [
  {
    key: "musicality",
    title: "Musicality",
    hint: "Groove, harmony, arrangement & mix quality",
  },
  {
    key: "alignment",
    title: "Alignment",
    hint: "Match to text, edit, image mood, or video pacing",
  },
  {
    key: "idiomaticity",
    title: "Code Quality",
    hint: "Clean, readable, live-editable Strudel structure",
  },
];

const MODALITY_META: Record<
  string,
  { label: string; color: string; icon: typeof Music }
> = {
  text: { label: "Text", color: "var(--slate)", icon: MessageSquareText },
  edit: { label: "Edit", color: "var(--plum)", icon: FileCode2 },
  image: { label: "Image", color: "var(--ochre)", icon: ImageIcon },
  video: { label: "Video", color: "var(--sage)", icon: Film },
};

function safeText(val: unknown): string {
  if (typeof val === "string") {
    return val.replace(/^<(?:video|image)>\s*/i, "").trim();
  }
  if (val == null) return "";
  if (typeof val === "object") {
    const obj = val as Record<string, unknown>;
    for (const k of [
      "music_prompt",
      "raw_caption",
      "video_summary",
      "image_summary",
      "prompt",
    ]) {
      if (typeof obj[k] === "string" && obj[k]) {
        return (obj[k] as string).replace(/^<(?:video|image)>\s*/i, "").trim();
      }
    }
    return JSON.stringify(val);
  }
  return String(val);
}

function formatTime(sec: number): string {
  if (!Number.isFinite(sec) || sec < 0) return "0:00";
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${m}:${s.toString().padStart(2, "0")}`;
}

function emptyRating(sample: AuditSample): AuditRating {
  return {
    sampleId: sample.sampleId,
    pack: sample.pack,
    modality: sample.modality,
    musicality: 0,
    alignment: 0,
    idiomaticity: 0,
    verdict: "",
    flags: [],
    notes: "",
    updatedAt: "",
  };
}

function isComplete(r: AuditRating | undefined): boolean {
  return Boolean(
    r &&
      r.musicality > 0 &&
      r.alignment > 0 &&
      r.idiomaticity > 0 &&
      r.verdict !== "",
  );
}

export function HumanAuditStage() {
  const items = useMemo(() => (auditData.items ?? []) as AuditSample[], []);
  const datasetVersion = auditData.version ?? "v2.1";

  const [modalityFilter, setModalityFilter] = useState<
    "all" | "text" | "edit" | "image" | "video"
  >("all");
  const [raterId, setRaterId] = useState("rater-1");
  const [ratings, setRatings] = useState<Record<string, AuditRating>>({});
  const [selectedId, setSelectedId] = useState<string>(() => items[0]?.id ?? "");
  const [audioTrack, setAudioTrack] = useState<"primary" | "secondary">("primary");
  const [inspectorTab, setInspectorTab] = useState<"code" | "thinking" | "closed">("code");
  const [notesOpen, setNotesOpen] = useState(false);
  const [copiedCode, setCopiedCode] = useState(false);
  const [savedToast, setSavedToast] = useState(false);
  const [syncState, setSyncState] = useState<"idle" | "saving" | "synced" | "local">("idle");
  const syncTimersRef = useRef<Record<string, ReturnType<typeof setTimeout>>>({});

  // Synchronized audio + silent video playback
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const [isPlaying, setIsPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [audioDuration, setAudioDuration] = useState(0);

  const [raterHydrated, setRaterHydrated] = useState(false);

  // Restore last rater ID once on mount
  useEffect(() => {
    try {
      const savedRater = window.localStorage.getItem(STORAGE_KEY_RATER);
      if (savedRater && savedRater.trim()) {
        setRaterId(savedRater);
      }
    } catch {
      // Ignore storage errors
    } finally {
      setRaterHydrated(true);
    }
  }, []);

  const persistRatings = useCallback(
    (next: Record<string, AuditRating>, targetRater?: string) => {
      const rKey = ratingsStorageKey(targetRater ?? raterId);
      setRatings(next);
      try {
        window.localStorage.setItem(rKey, JSON.stringify(next));
      } catch {
        // Ignore quota errors
      }
    },
    [raterId],
  );

  // Load isolated per-rater local draft + Supabase rows whenever raterId changes
  useEffect(() => {
    if (!raterHydrated) return;
    const cleanRater = raterId.trim();
    if (!cleanRater) {
      setRatings({});
      return;
    }

    // Cancel any pending debounced writes from a previous rater
    for (const key of Object.keys(syncTimersRef.current)) {
      clearTimeout(syncTimersRef.current[key]);
      delete syncTimersRef.current[key];
    }

    // Load this rater's local cache immediately (never bleeding another rater's rows)
    let localForRater: Record<string, AuditRating> = {};
    try {
      const raw = window.localStorage.getItem(ratingsStorageKey(cleanRater));
      if (raw) {
        const parsed = JSON.parse(raw);
        if (parsed && typeof parsed === "object") {
          localForRater = parsed as Record<string, AuditRating>;
        }
      }
    } catch {
      // Ignore storage errors
    }
    setRatings(localForRater);

    let cancelled = false;
    const timer = setTimeout(async () => {
      try {
        const res = await fetch(
          withBasePath(`/api/judge/ratings?raterId=${encodeURIComponent(cleanRater)}`),
          { cache: "no-store" },
        );
        if (!res.ok || cancelled) return;
        const data = (await res.json()) as {
          configured?: boolean;
          ratings?: Record<string, AuditRating>;
        };
        if (cancelled) return;
        if (!data.configured) {
          setSyncState("local");
          return;
        }
        setSyncState("synced");
        const remote = (data.ratings ?? {}) as Record<string, AuditRating>;
        // Merge remote (authoritative) over this rater's local draft cleanly
        const merged: Record<string, AuditRating> = { ...localForRater, ...remote };
        setRatings(merged);
        try {
          window.localStorage.setItem(
            ratingsStorageKey(cleanRater),
            JSON.stringify(merged),
          );
        } catch {
          // Ignore
        }
      } catch {
        if (!cancelled) setSyncState("local");
      }
    }, 300);
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [raterId, raterHydrated]);

  const syncSingleToCloud = useCallback(
    (sampleKey: string, rating: AuditRating) => {
      const cleanRater = raterId.trim() || "rater-1";
      const existing = syncTimersRef.current[sampleKey];
      if (existing) clearTimeout(existing);
      setSyncState("saving");
      syncTimersRef.current[sampleKey] = setTimeout(async () => {
        try {
          const res = await fetch(withBasePath("/api/judge/ratings"), {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              raterId: cleanRater,
              sampleKey,
              rating,
            }),
          });
          if (!res.ok) {
            setSyncState("local");
            return;
          }
          const data = (await res.json()) as { configured?: boolean; saved?: boolean };
          setSyncState(data.configured && data.saved ? "synced" : "local");
        } catch {
          setSyncState("local");
        }
      }, 250);
    },
    [raterId],
  );

  const handleRaterChange = (val: string) => {
    setRaterId(val);
    try {
      window.localStorage.setItem(STORAGE_KEY_RATER, val);
    } catch {
      // Ignore
    }
  };

  const filteredItems = useMemo(() => {
    if (modalityFilter === "all") return items;
    return items.filter((item) => item.modality === modalityFilter);
  }, [items, modalityFilter]);

  const currentIndex = useMemo(() => {
    const idx = filteredItems.findIndex((i) => i.id === selectedId);
    return idx >= 0 ? idx : 0;
  }, [filteredItems, selectedId]);

  const currentItem = filteredItems[currentIndex] ?? null;

  useEffect(() => {
    if (
      filteredItems.length > 0 &&
      !filteredItems.some((i) => i.id === selectedId)
    ) {
      setSelectedId(filteredItems[0].id);
    }
  }, [filteredItems, selectedId]);

  useEffect(() => {
    setAudioTrack("primary");
    setIsPlaying(false);
    setCurrentTime(0);
    setAudioDuration(0);
    if (audioRef.current) {
      audioRef.current.pause();
      audioRef.current.currentTime = 0;
    }
    if (videoRef.current) {
      videoRef.current.pause();
      videoRef.current.currentTime = 0;
    }
  }, [currentItem?.id]);

  const secondaryRawUrl =
    currentItem?.goldAudioUrl || currentItem?.referenceAudioUrl || null;
  const activeRawUrl =
    audioTrack === "secondary" && secondaryRawUrl
      ? secondaryRawUrl
      : currentItem?.audioUrl ?? null;
  const activeAudioSrc = activeRawUrl ? withBasePath(activeRawUrl) : null;
  const activeVideoSrc = currentItem?.videoUrl
    ? withBasePath(currentItem.videoUrl)
    : null;

  useEffect(() => {
    setIsPlaying(false);
    setCurrentTime(0);
    if (audioRef.current) {
      audioRef.current.pause();
      audioRef.current.load();
    }
    if (videoRef.current) {
      videoRef.current.pause();
      videoRef.current.currentTime = 0;
    }
  }, [activeAudioSrc]);

  const seekBoth = useCallback((targetSec: number) => {
    const clamped = Math.max(0, targetSec);
    setCurrentTime(clamped);
    if (audioRef.current) {
      audioRef.current.currentTime = clamped;
    }
    if (videoRef.current) {
      const vDur = videoRef.current.duration;
      videoRef.current.currentTime =
        Number.isFinite(vDur) && vDur > 0
          ? Math.min(clamped, vDur - 0.05)
          : clamped;
    }
  }, []);

  const togglePlay = useCallback(() => {
    const el = audioRef.current;
    if (!el || !activeAudioSrc) return;
    if (el.paused) {
      if (videoRef.current) {
        videoRef.current.currentTime = el.currentTime;
        videoRef.current.play().catch(() => {});
      }
      el.play()
        .then(() => setIsPlaying(true))
        .catch(() => setIsPlaying(false));
    } else {
      el.pause();
      videoRef.current?.pause();
      setIsPlaying(false);
    }
  }, [activeAudioSrc]);

  const currentRating: AuditRating = useMemo(() => {
    if (!currentItem) {
      return {
        sampleId: "",
        pack: "",
        modality: "",
        musicality: 0,
        alignment: 0,
        idiomaticity: 0,
        verdict: "",
        flags: [],
        notes: "",
        updatedAt: "",
      };
    }
    return ratings[currentItem.id] ?? emptyRating(currentItem);
  }, [currentItem, ratings]);

  const updateCurrentRating = useCallback(
    (patch: Partial<AuditRating>) => {
      if (!currentItem) return;
      const prev = ratings[currentItem.id] ?? emptyRating(currentItem);
      const next: AuditRating = {
        ...prev,
        ...patch,
        updatedAt: new Date().toISOString(),
      };
      persistRatings({ ...ratings, [currentItem.id]: next });
      syncSingleToCloud(currentItem.id, next);
    },
    [currentItem, ratings, persistRatings, syncSingleToCloud],
  );

  const toggleFlag = (flag: string) => {
    const exists = currentRating.flags.includes(flag);
    updateCurrentRating({
      flags: exists
        ? currentRating.flags.filter((f) => f !== flag)
        : [...currentRating.flags, flag],
    });
  };

  const goNext = useCallback(() => {
    if (filteredItems.length === 0) return;
    setSelectedId(filteredItems[(currentIndex + 1) % filteredItems.length].id);
  }, [filteredItems, currentIndex]);

  const goPrev = useCallback(() => {
    if (filteredItems.length === 0) return;
    setSelectedId(
      filteredItems[
        (currentIndex - 1 + filteredItems.length) % filteredItems.length
      ].id,
    );
  }, [filteredItems, currentIndex]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (e.code === "Space") {
        e.preventDefault();
        togglePlay();
      } else if (e.key === "ArrowRight" || e.key === "j") {
        e.preventDefault();
        goNext();
      } else if (e.key === "ArrowLeft" || e.key === "k") {
        e.preventDefault();
        goPrev();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [togglePlay, goNext, goPrev]);

  const stats = useMemo(() => {
    const done = filteredItems.filter((it) => isComplete(ratings[it.id]));
    return {
      completedCount: done.length,
      totalCount: filteredItems.length,
    };
  }, [filteredItems, ratings]);

  const handleExportJson = () => {
    const payload = {
      schema: "code2music-omni-judge-v1",
      datasetVersion,
      raterId: raterId.trim() || "anonymous",
      exportedAt: new Date().toISOString(),
      summary: stats,
      ratings: Object.entries(ratings).map(([id, r]) => ({ id, ...r })),
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], {
      type: "application/json",
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `tunevlm_judge_${(raterId.trim() || "rater").replace(/\W+/g, "_")}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleCopyCode = async () => {
    if (!currentItem?.strudelCode) return;
    try {
      await navigator.clipboard.writeText(currentItem.strudelCode);
      setCopiedCode(true);
      setTimeout(() => setCopiedCode(false), 1400);
    } catch {
      // Ignore
    }
  };

  const handleResetCurrent = () => {
    if (!currentItem) return;
    const pending = syncTimersRef.current[currentItem.id];
    if (pending) {
      clearTimeout(pending);
      delete syncTimersRef.current[currentItem.id];
    }
    const next = { ...ratings };
    delete next[currentItem.id];
    persistRatings(next);
    const cleanRater = raterId.trim() || "rater-1";
    setSyncState("saving");
    fetch(
      withBasePath(
        `/api/judge/ratings?raterId=${encodeURIComponent(cleanRater)}&sampleKey=${encodeURIComponent(currentItem.id)}`,
      ),
      { method: "DELETE" },
    )
      .then((res) => setSyncState(res.ok ? "synced" : "local"))
      .catch(() => setSyncState("local"));
  };

  const cutsList = useMemo(() => {
    if (!Array.isArray(currentItem?.sceneCuts) || !currentItem.sceneCuts.length) {
      return [];
    }
    return currentItem.sceneCuts
      .map((c) => (typeof c === "number" ? c : c.cut_sec ?? c.time_sec))
      .filter((v): v is number => typeof v === "number" && Number.isFinite(v));
  }, [currentItem]);

  const modalityCounts = useMemo(() => {
    const counts = { text: 0, edit: 0, image: 0, video: 0 };
    for (const it of items) {
      if (it.modality in counts) {
        counts[it.modality as keyof typeof counts] += 1;
      }
    }
    return counts;
  }, [items]);

  const currentDone = isComplete(ratings[currentItem?.id ?? ""]);
  const modMeta =
    MODALITY_META[currentItem?.modality ?? "text"] ?? MODALITY_META.text;
  const ModIcon = modMeta.icon;
  const promptText = safeText(currentItem?.prompt);
  const thinkingText = safeText(currentItem?.thinking);
  const extraNotesCount =
    currentRating.flags.length + (currentRating.notes.trim() ? 1 : 0);

  return (
    <main className="relative z-10 mx-auto w-full max-w-7xl flex-1 space-y-4 px-4 pt-4 pb-14 sm:px-6">
      {/* Clean Minimal Top Toolbar (Judge Suite) */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--line)] pb-3.5">
        {/* Left: Suite Label + Compact Modality Filter Pills */}
        <div className="flex flex-wrap items-center gap-1">
          <span className="mr-1.5 rounded-md border border-[var(--line)] bg-[var(--panel-recessed)] px-2 py-1 font-mono text-[10px] font-semibold uppercase tracking-[0.07em] text-[var(--accent)]">
            Judge Suite
          </span>
          {(
            [
              ["all", `All (${items.length})`],
              ["video", `Video (${modalityCounts.video})`],
              ["image", `Image (${modalityCounts.image})`],
              ["edit", `Edit (${modalityCounts.edit})`],
              ["text", `Text (${modalityCounts.text})`],
            ] as const
          ).map(([mod, label]) => (
            <button
              key={mod}
              type="button"
              onClick={() => setModalityFilter(mod)}
              className={`rounded-lg px-2.5 py-1.5 text-xs font-medium transition-colors ${
                modalityFilter === mod
                  ? "bg-[var(--accent-soft)] text-[var(--accent)]"
                  : "text-[var(--muted)] hover:bg-[var(--panel-recessed)] hover:text-[var(--ink-soft)]"
              }`}
            >
              {label}
            </button>
          ))}
        </div>

        {/* Right: Progress + Rater + Export */}
        <div className="flex flex-wrap items-center gap-2.5">
          <div className="mono-nums flex items-center gap-2 text-xs text-[var(--muted)]">
            <span className="font-mono font-medium text-[var(--ink-soft)]">
              {stats.completedCount}/{stats.totalCount}
            </span>
            <div className="h-1.5 w-16 overflow-hidden rounded-full bg-[var(--line)]">
              <div
                className="h-full bg-[var(--sage)] transition-all"
                style={{
                  width: `${
                    stats.totalCount
                      ? (stats.completedCount / stats.totalCount) * 100
                      : 0
                  }%`,
                }}
              />
            </div>
          </div>

          <span className="h-4 w-px bg-[var(--line)]" />

          <label className="flex items-center gap-1.5 rounded-lg border border-[var(--line)] bg-[var(--panel-recessed)] px-2.5 py-1 text-xs text-[var(--muted)]">
            <User className="h-3.5 w-3.5" />
            <input
              type="text"
              value={raterId}
              onChange={(e) => handleRaterChange(e.target.value)}
              className="w-20 bg-transparent font-mono text-xs text-[var(--ink)] outline-none"
              placeholder="rater-1"
              aria-label="Rater ID"
            />
            {syncState !== "idle" && (
              <span
                title={
                  syncState === "synced"
                    ? "Synced to Supabase"
                    : syncState === "saving"
                      ? "Saving to Supabase..."
                      : "Saved locally"
                }
                className={`h-1.5 w-1.5 rounded-full ${
                  syncState === "synced"
                    ? "bg-[var(--sage)]"
                    : syncState === "saving"
                      ? "animate-pulse bg-[var(--ochre)]"
                      : "bg-[var(--muted)]"
                }`}
              />
            )}
          </label>

          <button
            type="button"
            onClick={handleExportJson}
            className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--line)] bg-[var(--panel-recessed)] px-2.5 py-1 text-xs font-medium text-[var(--ink-soft)] transition-colors hover:border-[var(--accent)] hover:text-[var(--accent)]"
          >
            <Download className="h-3.5 w-3.5" />
            <span>Export</span>
          </button>
        </div>
      </div>

      {/* Main Workspace: Slim Sample Rail + Listening Stage + Clean Scorecard */}
      {currentItem ? (
        <div className="flex flex-col gap-4 lg:flex-row lg:items-start">
          {/* Ultra-Slim Left Sample Strip (Horizontal on mobile, narrow 148px rail on desktop) */}
          <aside className="lg:w-[148px] lg:shrink-0">
            <div className="studio-card overflow-hidden rounded-2xl">
              <div className="flex items-center justify-between border-b border-[var(--line)] bg-[var(--panel-recessed)] px-3 py-2">
                <span className="font-mono text-[10px] font-semibold uppercase tracking-[0.07em] text-[var(--muted)]">
                  Samples
                </span>
                <span className="mono-nums font-mono text-[10px] text-[var(--muted)]">
                  {currentIndex + 1}/{filteredItems.length}
                </span>
              </div>
              <div className="no-scrollbar flex flex-row gap-1 overflow-x-auto p-1.5 lg:max-h-[640px] lg:flex-col lg:overflow-x-hidden lg:overflow-y-auto">
                {filteredItems.map((item, idx) => {
                  const done = isComplete(ratings[item.id]);
                  const active = item.id === currentItem.id;
                  const meta =
                    MODALITY_META[item.modality] ?? MODALITY_META.text;
                  const ItemIcon = meta.icon;
                  return (
                    <button
                      key={item.id}
                      type="button"
                      onClick={() => setSelectedId(item.id)}
                      className={`flex shrink-0 items-center justify-between gap-2 rounded-lg px-2.5 py-1.5 text-left transition-colors lg:w-full ${
                        active
                          ? "bg-[var(--accent-soft)] text-[var(--ink)]"
                          : "text-[var(--muted)] hover:bg-[var(--panel-recessed)] hover:text-[var(--ink-soft)]"
                      }`}
                    >
                      <span className="flex items-center gap-2">
                        <ItemIcon
                          className="h-3.5 w-3.5 shrink-0"
                          style={{ color: active ? "var(--accent)" : meta.color }}
                        />
                        <span className="mono-nums font-mono text-xs font-medium">
                          #{String(idx + 1).padStart(2, "0")}
                        </span>
                      </span>
                      {done ? (
                        <Check className="h-3.5 w-3.5 shrink-0 text-[var(--sage)]" />
                      ) : active ? (
                        <span className="h-1.5 w-1.5 shrink-0 rounded-full bg-[var(--accent)]" />
                      ) : (
                        <span className="h-1.5 w-1.5 shrink-0 rounded-full bg-[var(--line-strong)]" />
                      )}
                    </button>
                  );
                })}
              </div>
            </div>
          </aside>

          {/* Center Stage: Unified Media + Audio Player + Code Drawer */}
          <section className="min-w-0 flex-1 space-y-4">
            <div className="studio-card overflow-hidden rounded-2xl">
              {/* Clean Card Header */}
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--line)] bg-[var(--panel-recessed)] px-4 py-2.5">
                <div className="flex min-w-0 items-center gap-2">
                  <ModIcon
                    className="h-4 w-4 shrink-0"
                    style={{ color: modMeta.color }}
                  />
                  <span className="shrink-0 text-sm font-semibold text-[var(--ink)]">
                    #{String(currentIndex + 1).padStart(2, "0")}
                  </span>
                  {currentItem.title && (
                    <span className="truncate text-sm font-medium text-[var(--ink)]">
                      {currentItem.title}
                    </span>
                  )}
                  <span className="shrink-0 text-xs text-[var(--muted)]">
                    · {modMeta.label}
                    {currentItem.durationSec
                      ? ` · ${currentItem.durationSec.toFixed(0)}s`
                      : ""}
                  </span>
                </div>

                <div className="flex items-center gap-1.5">
                  {secondaryRawUrl && (
                    <div className="mr-1 inline-flex rounded-lg border border-[var(--line)] bg-[var(--paper)] p-0.5">
                      <button
                        type="button"
                        onClick={() => setAudioTrack("primary")}
                        className={`rounded-md px-2 py-0.5 font-mono text-[10px] font-semibold ${
                          audioTrack === "primary"
                            ? "bg-[var(--accent)] text-[var(--accent-ink)]"
                            : "text-[var(--muted)] hover:text-[var(--ink)]"
                        }`}
                      >
                        {currentItem.modality === "edit" ? "After (v2)" : "Track A"}
                      </button>
                      <button
                        type="button"
                        onClick={() => setAudioTrack("secondary")}
                        className={`rounded-md px-2 py-0.5 font-mono text-[10px] font-semibold ${
                          audioTrack === "secondary"
                            ? "bg-[var(--accent)] text-[var(--accent-ink)]"
                            : "text-[var(--muted)] hover:text-[var(--ink)]"
                        }`}
                      >
                        {currentItem.modality === "edit" ? "Before (v1)" : "Track B"}
                      </button>
                    </div>
                  )}
                  <button
                    type="button"
                    onClick={goPrev}
                    className="flex h-7 w-7 items-center justify-center rounded-lg border border-[var(--line)] bg-[var(--paper)] text-[var(--ink-soft)] hover:border-[var(--accent)] hover:text-[var(--accent)]"
                    aria-label="Previous sample"
                  >
                    <ChevronLeft className="h-4 w-4" />
                  </button>
                  <button
                    type="button"
                    onClick={goNext}
                    className="flex h-7 w-7 items-center justify-center rounded-lg border border-[var(--line)] bg-[var(--paper)] text-[var(--ink-soft)] hover:border-[var(--accent)] hover:text-[var(--accent)]"
                    aria-label="Next sample"
                  >
                    <ChevronRight className="h-4 w-4" />
                  </button>
                </div>
              </div>

              {/* Media & Prompt Body (Neutral Surface — Zero Left Color Accent) */}
              <div className="space-y-3.5 p-4">
                {activeVideoSrc && (
                  <div className="space-y-2">
                    <div className="relative overflow-hidden rounded-xl border border-[var(--line)] bg-black">
                      <video
                        ref={videoRef}
                        key={activeVideoSrc}
                        src={activeVideoSrc}
                        muted
                        playsInline
                        preload="metadata"
                        onClick={togglePlay}
                        className="aspect-video w-full cursor-pointer object-contain"
                      />
                    </div>
                    {cutsList.length > 0 && (
                      <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
                        <span className="text-[var(--muted)]">
                          Scene cuts:
                        </span>
                        {cutsList.map((sec, idx) => (
                          <button
                            key={idx}
                            type="button"
                            onClick={() => seekBoth(sec)}
                            className="mono-nums rounded-md border border-[var(--line)] bg-[var(--panel-recessed)] px-2 py-0.5 font-mono text-[10px] text-[var(--ink-soft)] transition-colors hover:border-[var(--accent)] hover:text-[var(--accent)]"
                          >
                            {sec.toFixed(1)}s
                          </button>
                        ))}
                      </div>
                    )}
                  </div>
                )}

                {currentItem.imageUrl && !activeVideoSrc && (
                  <div className="overflow-hidden rounded-xl border border-[var(--line)] bg-[var(--code-bg)]">
                    {/* eslint-disable-next-line @next/next/no-img-element */}
                    <img
                      src={withBasePath(currentItem.imageUrl)}
                      alt="Visual cue"
                      className="max-h-80 w-full object-contain"
                    />
                  </div>
                )}

                {promptText && (
                  <div className="rounded-xl border border-[var(--line)] bg-[var(--panel-recessed)] px-4 py-3 text-sm leading-relaxed text-[var(--ink)]">
                    {promptText}
                  </div>
                )}

                {Array.isArray(currentItem.editDiff) && currentItem.editDiff.length > 0 && (
                  <div className="space-y-1.5">
                    <span className="font-mono text-[10px] uppercase tracking-[0.06em] text-[var(--muted)]">
                      Edit Diff (v1 → v2)
                    </span>
                    <pre className="max-h-44 overflow-auto rounded-xl border border-[var(--code-border)] bg-[var(--code-bg)] p-3 font-mono text-[11px] leading-5">
                      {currentItem.editDiff.slice(0, 32).map((line, i) => (
                        <div
                          key={i}
                          style={{
                            color:
                              line.kind === "add"
                                ? "var(--sage)"
                                : line.kind === "del"
                                  ? "var(--berry)"
                                  : line.kind === "hunk"
                                    ? "var(--ochre)"
                                    : "var(--code-muted)",
                          }}
                        >
                          {safeText(line.text)}
                        </div>
                      ))}
                    </pre>
                  </div>
                )}
              </div>

              {/* Integrated Synchronized Audio Transport Bar */}
              <div className="border-t border-[var(--line)] bg-[var(--panel-recessed)] px-4 py-3">
                <audio
                  ref={audioRef}
                  key={activeAudioSrc ?? "none"}
                  src={activeAudioSrc ?? undefined}
                  onTimeUpdate={(e) => {
                    const t = e.currentTarget.currentTime;
                    setCurrentTime(t);
                    if (
                      videoRef.current &&
                      !videoRef.current.paused &&
                      Math.abs(videoRef.current.currentTime - t) > 0.25
                    ) {
                      const vDur = videoRef.current.duration;
                      if (Number.isFinite(vDur) && t < vDur) {
                        videoRef.current.currentTime = t;
                      }
                    }
                  }}
                  onLoadedMetadata={(e) =>
                    setAudioDuration(e.currentTarget.duration)
                  }
                  onEnded={() => {
                    setIsPlaying(false);
                    videoRef.current?.pause();
                  }}
                  className="hidden"
                />

                <div className="flex items-center gap-3">
                  <button
                    type="button"
                    onClick={togglePlay}
                    disabled={!activeAudioSrc}
                    className="studio-cta flex h-10 w-10 shrink-0 items-center justify-center rounded-xl transition-all disabled:opacity-40"
                    aria-label={isPlaying ? "Pause" : "Play"}
                  >
                    {isPlaying ? (
                      <Pause className="h-4 w-4" />
                    ) : (
                      <Play className="ml-0.5 h-4 w-4" />
                    )}
                  </button>

                  <div className="min-w-0 flex-1 space-y-1">
                    <div className="relative flex items-center">
                      <input
                        type="range"
                        min={0}
                        max={audioDuration || 1}
                        step={0.1}
                        value={currentTime}
                        onChange={(e) => seekBoth(Number(e.target.value))}
                        className="w-full cursor-pointer"
                      />
                    </div>
                    <div className="mono-nums flex items-center justify-between font-mono text-[10px] text-[var(--muted)]">
                      <span>{formatTime(currentTime)}</span>
                      <span>
                        {activeVideoSrc
                          ? "Video & audio synced · Space to play"
                          : "Space to play/pause"}
                      </span>
                      <span>{formatTime(audioDuration)}</span>
                    </div>
                  </div>
                </div>
              </div>
            </div>

            {/* Clean Collapsible Code / Reasoning Drawer */}
            <div className="studio-card overflow-hidden rounded-2xl">
              <div className="flex items-center justify-between border-b border-[var(--line)] bg-[var(--panel-recessed)] px-3.5 py-2">
                <div className="flex items-center gap-1">
                  <button
                    type="button"
                    onClick={() =>
                      setInspectorTab((t) => (t === "code" ? "closed" : "code"))
                    }
                    className={`inline-flex items-center gap-1.5 rounded-md px-2.5 py-1 text-xs font-medium transition-colors ${
                      inspectorTab === "code"
                        ? "bg-[var(--paper)] text-[var(--ink)]"
                        : "text-[var(--muted)] hover:text-[var(--ink-soft)]"
                    }`}
                  >
                    <Code2 className="h-3.5 w-3.5" />
                    <span>Strudel Code</span>
                  </button>
                  {thinkingText && (
                    <button
                      type="button"
                      onClick={() =>
                        setInspectorTab((t) =>
                          t === "thinking" ? "closed" : "thinking",
                        )
                      }
                      className={`inline-flex items-center gap-1.5 rounded-md px-2.5 py-1 text-xs font-medium transition-colors ${
                        inspectorTab === "thinking"
                          ? "bg-[var(--paper)] text-[var(--ink)]"
                          : "text-[var(--muted)] hover:text-[var(--ink-soft)]"
                      }`}
                    >
                      <Sparkles className="h-3.5 w-3.5" />
                      <span>Reasoning</span>
                    </button>
                  )}
                </div>

                {inspectorTab === "code" && (
                  <button
                    type="button"
                    onClick={handleCopyCode}
                    className="inline-flex items-center gap-1 rounded-md px-2 py-1 font-mono text-[10px] text-[var(--muted)] hover:text-[var(--ink)]"
                  >
                    {copiedCode ? (
                      <Check className="h-3 w-3 text-[var(--sage)]" />
                    ) : (
                      <Copy className="h-3 w-3" />
                    )}
                    <span>{copiedCode ? "Copied" : "Copy"}</span>
                  </button>
                )}
              </div>

              {inspectorTab === "thinking" && thinkingText && (
                <div className="bg-[var(--code-bg)] p-4 text-xs leading-relaxed text-[var(--ink-soft)]">
                  {thinkingText}
                </div>
              )}

              {inspectorTab === "code" && (
                <pre className="max-h-72 overflow-auto bg-[var(--code-bg)] p-4 font-mono text-[11px] leading-5 text-[var(--code-ink)]">
                  {safeText(currentItem.strudelCode) ||
                    "// No Strudel code attached"}
                </pre>
              )}
            </div>
          </section>

          {/* Right Rail: Streamlined Scorecard (Fixed 330px) */}
          <aside className="lg:w-[330px] lg:shrink-0">
            <div className="studio-card sticky top-20 space-y-4 rounded-2xl p-4">
              <div className="flex items-center justify-between border-b border-[var(--line)] pb-3">
                <h2 className="text-sm font-semibold text-[var(--ink)]">
                  Rate Sample #{String(currentIndex + 1).padStart(2, "0")}
                </h2>
                <button
                  type="button"
                  onClick={handleResetCurrent}
                  className="inline-flex items-center gap-1 rounded-md px-2 py-1 text-[11px] text-[var(--muted)] hover:bg-[var(--panel-recessed)] hover:text-[var(--ink)]"
                >
                  <RotateCcw className="h-3 w-3" /> Clear
                </button>
              </div>

              {/* Three 1–5 Likert Axes */}
              <div className="space-y-4">
                {RUBRIC_AXES.map((axis) => {
                  const val = currentRating[axis.key];
                  return (
                    <div key={axis.key} className="space-y-1.5">
                      <div className="flex items-baseline justify-between">
                        <span className="text-xs font-semibold text-[var(--ink)]">
                          {axis.title}
                        </span>
                        <span className="mono-nums font-mono text-[11px] text-[var(--muted)]">
                          {val > 0 ? `${val} / 5` : "—"}
                        </span>
                      </div>
                      <p className="text-[11px] text-[var(--muted)]">
                        {axis.hint}
                      </p>
                      <div className="grid grid-cols-5 gap-1.5 pt-0.5">
                        {[1, 2, 3, 4, 5].map((score) => (
                          <button
                            key={score}
                            type="button"
                            onClick={() =>
                              updateCurrentRating({ [axis.key]: score })
                            }
                            className={`mono-nums rounded-lg border py-2 font-mono text-sm font-semibold transition-all ${
                              val === score
                                ? "border-[var(--accent)] bg-[var(--accent)] text-[var(--accent-ink)]"
                                : "border-[var(--line)] bg-[var(--panel-recessed)] text-[var(--ink-soft)] hover:border-[var(--accent)] hover:text-[var(--ink)]"
                            }`}
                          >
                            {score}
                          </button>
                        ))}
                      </div>
                    </div>
                  );
                })}
              </div>

              {/* Verdict */}
              <div className="space-y-1.5 border-t border-[var(--line)] pt-3.5">
                <span className="text-xs font-semibold text-[var(--ink)]">
                  Verdict
                </span>
                <div className="grid grid-cols-3 gap-1.5">
                  {(
                    [
                      ["accept", "Accept", "var(--sage)", "var(--sage-soft)"],
                      [
                        "borderline",
                        "Borderline",
                        "var(--ochre)",
                        "var(--ochre-soft)",
                      ],
                      ["reject", "Reject", "var(--berry)", "var(--berry-soft)"],
                    ] as const
                  ).map(([vKey, vLabel, col, bg]) => {
                    const active = currentRating.verdict === vKey;
                    return (
                      <button
                        key={vKey}
                        type="button"
                        onClick={() => updateCurrentRating({ verdict: vKey })}
                        className="rounded-lg border py-2 text-xs font-semibold transition-all"
                        style={
                          active
                            ? { borderColor: col, background: bg, color: col }
                            : {
                                borderColor: "var(--line)",
                                background: "var(--panel-recessed)",
                                color: "var(--muted)",
                              }
                        }
                      >
                        {vLabel}
                      </button>
                    );
                  })}
                </div>
              </div>

              {/* Collapsible Optional Tags & Notes */}
              <div className="border-t border-[var(--line)] pt-3">
                <button
                  type="button"
                  onClick={() => setNotesOpen((o) => !o)}
                  className="flex w-full items-center justify-between text-xs font-medium text-[var(--muted)] hover:text-[var(--ink-soft)]"
                >
                  <span>
                    Flags &amp; Notes
                    {extraNotesCount > 0 ? ` (${extraNotesCount})` : ""}
                  </span>
                  <ChevronDown
                    className={`h-3.5 w-3.5 transition-transform ${
                      notesOpen ? "rotate-180" : ""
                    }`}
                  />
                </button>

                {notesOpen && (
                  <div className="mt-3 space-y-3">
                    <div className="flex flex-wrap gap-1.5">
                      {ISSUE_FLAGS.map((flag) => {
                        const active = currentRating.flags.includes(flag);
                        return (
                          <button
                            key={flag}
                            type="button"
                            onClick={() => toggleFlag(flag)}
                            className={`rounded-md border px-2 py-1 text-[11px] transition-colors ${
                              active
                                ? "border-[var(--accent)] bg-[var(--accent-soft)] font-medium text-[var(--accent)]"
                                : "border-[var(--line)] bg-[var(--panel-recessed)] text-[var(--muted)] hover:text-[var(--ink-soft)]"
                            }`}
                          >
                            {flag}
                          </button>
                        );
                      })}
                    </div>
                    <textarea
                      rows={2}
                      value={currentRating.notes}
                      onChange={(e) =>
                        updateCurrentRating({ notes: e.target.value })
                      }
                      placeholder="Optional notes on tempo, cuts, or mix..."
                      className="w-full rounded-xl border border-[var(--line)] bg-[var(--panel-recessed)] p-2.5 text-xs text-[var(--ink)] outline-none placeholder:text-[var(--muted)] focus:border-[var(--accent)]"
                    />
                  </div>
                )}
              </div>

              {/* Save & Advance */}
              <button
                type="button"
                onClick={() => {
                  setSavedToast(true);
                  setTimeout(() => setSavedToast(false), 900);
                  goNext();
                }}
                className="studio-cta w-full rounded-xl px-4 py-2.5 text-xs font-semibold transition-all"
              >
                {savedToast
                  ? "Saved · Next sample..."
                  : currentDone
                    ? "Save & Next →"
                    : "Next Sample →"}
              </button>
            </div>
          </aside>
        </div>
      ) : (
        <div className="studio-card rounded-2xl p-10 text-center text-sm text-[var(--muted)]">
          No samples match the selected filter.
        </div>
      )}
    </main>
  );
}
