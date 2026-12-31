"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { AlertCircle, ArrowRight, Sparkles, X } from "lucide-react";
import { StudioHeader } from "./StudioHeader";
import { InfoModal } from "./InfoModal";
import { StartLauncher } from "./StartLauncher";
import { WaitingStage } from "./WaitingStage";
import { ModalitySourceStage } from "./ModalitySourceStage";
import { EditorWorkbench } from "./EditorWorkbench";
import { ModalityInspector } from "./ModalityInspector";
import { ExportModal } from "./ExportModal";
import { HumanAuditStage } from "./HumanAuditStage";
import { MusicalAmbientBackdrop } from "./MusicalAmbientBackdrop";
import { withBasePath } from "@/lib/config";
import { createInitialSessions } from "@/lib/mock-data";
import { audioEngine } from "@/lib/audio-engine";
import { encodeImageFileBase64, prepareVideoClientSide } from "@/lib/media-prep";
import { parseStrudelCode } from "@/lib/strudel-parse";
import type {
  ComposeRequestPayload,
  ComposeStreamEvent,
  EditorView,
  Modality,
  PendingAttachment,
  StudioSession,
} from "@/lib/types";

const STEM_PALETTE: Array<{ color: string; tint: string }> = [
  { color: "#d49a3a", tint: "rgba(212, 154, 58, 0.08)" },
  { color: "#e05a2b", tint: "rgba(224, 90, 43, 0.08)" },
  { color: "#5fa876", tint: "rgba(95, 168, 118, 0.08)" },
  { color: "#6e9cb3", tint: "rgba(110, 156, 179, 0.08)" },
  { color: "#c7b99b", tint: "rgba(199, 185, 155, 0.08)" },
];

export function TuneVLMApp() {
  const [sessions, setSessions] = useState<Record<Modality, StudioSession>>(() =>
    createInitialSessions(),
  );
  const [screen, setScreen] = useState<"start" | "studio" | "judge">("start");
  const [mode, setMode] = useState<Modality>("video");
  const [takeIdx, setTakeIdx] = useState(0);
  const [candIdx, setCandIdx] = useState(0);
  const [editorView, setEditorView] = useState<EditorView>("split");
  const [diffMode, setDiffMode] = useState(false);
  const [notesOpen, setNotesOpen] = useState(false);
  const [historyOpen, setHistoryOpen] = useState(false);
  const [infoOpen, setInfoOpen] = useState(false);
  const [exportOpen, setExportOpen] = useState(false);
  const [backendMode, setBackendMode] = useState<"mock" | "live">("mock");
  const [localRenderEnabled, setLocalRenderEnabled] = useState(false);
  const [composeError, setComposeError] = useState<string | null>(null);
  const [renderState, setRenderState] = useState<"idle" | "rendering" | "ready" | "error">("idle");
  const [renderError, setRenderError] = useState<string | null>(null);
  const renderedAudioRef = useRef<HTMLAudioElement | null>(null);
  const stemsAbortRef = useRef<AbortController | null>(null);

  // Media preview URLs for local uploads
  const [uploadedImageUrl, setUploadedImageUrl] = useState<string | null>(null);
  const [uploadedVideoUrl, setUploadedVideoUrl] = useState<string | null>(null);
  const activeAttachmentRef = useRef<PendingAttachment | null>(null);

  // Playback state
  const [playing, setPlaying] = useState(false);
  const [activeTrackId, setActiveTrackId] = useState<"mix" | string>("mix");
  const [loop, setLoop] = useState(true);
  const [abSilent, setAbSilent] = useState(false);
  const [playTime, setPlayTime] = useState(0);
  const playTimeRef = useRef(0);
  const stepIdxRef = useRef(-1);

  // Waiting / SSE inference state
  const [waiting, setWaiting] = useState(false);
  const [waitStep, setWaitStep] = useState(0);
  const [waitElapsed, setWaitElapsed] = useState(0);
  const [waitTokPerSec, setWaitTokPerSec] = useState<number | null>(null);
  const [waitThought, setWaitThought] = useState("");
  const [waitCodeStream, setWaitCodeStream] = useState("");
  const [waitTitle, setWaitTitle] = useState("Composing your Strudel score...");
  const [waitPrompt, setWaitPrompt] = useState("");
  const [waitIsEdit, setWaitIsEdit] = useState(false);
  const abortRef = useRef<AbortController | null>(null);

  // Follow-up refine input
  const [refineText, setRefineText] = useState("");

  const current = sessions[mode];
  const take = current.takes[Math.min(takeIdx, current.takes.length - 1)];
  const session = {
    ...current,
    bpm: take.bpm ?? current.bpm,
    duration: take.durationSec ?? current.duration,
  };

  // Check backend health (/tunevlm/api/health) and optional ?tab=judge deep link
  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    const tab = params.get("tab");
    if (tab === "judge" || tab === "audit") {
      setScreen("judge");
    }
    fetch(withBasePath("/api/health"))
      .then((r) => r.json())
      .then((data) => {
        if (data?.mode === "live-modal") setBackendMode("live");
        if (data?.localRender) setLocalRenderEnabled(true);
      })
      .catch(() => {});
  }, []);

  // Sync renderState cleanly whenever the active take changes
  useEffect(() => {
    if (take.mixPeaks) {
      setRenderState("ready");
      setRenderError(null);
    } else if (!waiting) {
      setRenderState("idle");
      setRenderError(null);
    }
  }, [mode, take.id, take.mixPeaks, waiting]);

  const activeStem =
    activeTrackId === "mix"
      ? null
      : take.stems.find((s) => s.id === activeTrackId) ?? null;
  const activeAudioUrl =
    activeTrackId === "mix" ? take.audioUrl : activeStem?.audioUrl;
  const useRenderedAudio = Boolean(activeAudioUrl);

  // Sync real Superdough rendered <audio> element (Full Mix OR isolated real stem WAV!)
  useEffect(() => {
    const el = renderedAudioRef.current;
    if (!el) return;
    if (!activeAudioUrl) {
      el.pause();
      return;
    }
    el.muted = mode === "video" && abSilent;
    el.loop = loop;
    if (playing && screen === "studio" && !waiting) {
      let cancelled = false;
      const tryPlay = () => {
        if (playTimeRef.current >= session.duration - 0.001) playTimeRef.current = 0;
        if (Math.abs(el.currentTime - playTimeRef.current) > 0.025 && Number.isFinite(el.duration)) {
          el.currentTime = Math.min(playTimeRef.current, Math.max(0, el.duration - 0.05));
        }
        void el.play().catch((error) => {
          if (cancelled || error.name === "AbortError") return;
          setPlaying(false);
          setRenderState("error");
          setRenderError("Cannot play this track. Retry the render.");
        });
      };
      if (el.readyState >= 1) {
        tryPlay();
      } else {
        el.addEventListener("loadedmetadata", tryPlay, { once: true });
      }
      return () => {
        cancelled = true;
        el.removeEventListener("loadedmetadata", tryPlay);
        el.pause();
      };
    } else {
      el.pause();
    }
  }, [playing, screen, waiting, activeAudioUrl, mode, abSilent, loop, session.duration]);

  // Playback animation frame loop
  useEffect(() => {
    if (!playing || screen !== "studio" || waiting) return;
    if (!useRenderedAudio && localRenderEnabled) return;
    let rafId = 0;
    let last = performance.now();
    stepIdxRef.current = -1;

    const tick = (now: number) => {
      const dt = (now - last) / 1000;
      last = now;
      const el = renderedAudioRef.current;
      let next: number;
      if (useRenderedAudio && el) {
        next = el.readyState >= 1 ? el.currentTime : playTimeRef.current;
        if (!loop && el.ended) {
          playTimeRef.current = session.duration;
          setPlayTime(session.duration);
          setPlaying(false);
          return;
        }
      } else {
        next = playTimeRef.current + dt;
        if (next >= session.duration) {
          if (loop) {
            next = 0;
          } else {
            playTimeRef.current = session.duration;
            setPlayTime(session.duration);
            setPlaying(false);
            return;
          }
        }
      }
      playTimeRef.current = next;
      setPlayTime(next);

      // Fallback WebAudio synth only while real Superdough stem WAV is not yet loaded
      if (!useRenderedAudio) {
        const stepsPerSec = (session.bpm / 60) * 2;
        const curStep = Math.floor(next * stepsPerSec);
        if (curStep !== stepIdxRef.current) {
          stepIdxRef.current = curStep;
          const synthStems = activeStem
            ? take.stems.map((st) => ({
                ...st,
                muted: false,
                solo: st.id === activeStem.id,
              }))
            : take.stems;
          audioEngine.triggerStep(synthStems, curStep, {
            bpm: session.bpm,
            lpf: session.lpf,
            room: session.room,
            transpose: candIdx === 1 ? 2 : 0,
            muted: mode === "video" && abSilent,
          });
        }
      }
      rafId = requestAnimationFrame(tick);
    };

    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [
    playing,
    screen,
    waiting,
    session.duration,
    session.bpm,
    session.lpf,
    session.room,
    loop,
    take.stems,
    activeStem,
    useRenderedAudio,
    localRenderEnabled,
    candIdx,
    mode,
    abSilent,
  ]);

  // Keyboard shortcuts: Space for Play/Pause, Escape for Modals
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setInfoOpen(false);
        setExportOpen(false);
        return;
      }
      if (screen !== "studio" || waiting) return;
      const tag = (e.target as HTMLElement)?.tagName;
      if (e.code === "Space" && tag !== "INPUT" && tag !== "TEXTAREA") {
        e.preventDefault();
        setPlaying((p) => !p);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [screen, waiting]);

  const stopWaiting = useCallback(() => {
    abortRef.current?.abort();
    abortRef.current = null;
    stemsAbortRef.current?.abort();
    stemsAbortRef.current = null;
    setWaiting(false);
  }, []);

  const handleGoHome = useCallback(() => {
    stopWaiting();
    setPlaying(false);
    setScreen("start");
  }, [stopWaiting]);

  const handleOpenJudge = useCallback(() => {
    stopWaiting();
    setPlaying(false);
    setScreen("judge");
  }, [stopWaiting]);

  const updateCurrentSession = useCallback(
    (updater: (prev: StudioSession) => StudioSession) => {
      setSessions((all) => ({ ...all, [mode]: updater(all[mode]) }));
    },
    [mode],
  );

  const renderTakeAudio = useCallback(
    async (
      targetMode: Modality,
      targetTakeId: string,
      code: string,
      seconds: number,
      refresh = false,
    ) => {
      if (!code.trim()) return;
      stemsAbortRef.current?.abort();
      const stemsController = new AbortController();
      stemsAbortRef.current = stemsController;

      setRenderState("rendering");
      setRenderError(null);
      try {
        const resp = await fetch(withBasePath("/api/stems"), {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ code, seconds, refresh }),
          signal: stemsController.signal,
        });
        if (stemsController.signal.aborted) return;
        if (!resp.ok) {
          const errJson = (await resp.json().catch(() => null)) as {
            available?: boolean;
            error?: string;
          } | null;
          throw new Error(
            errJson?.error || `Audio stem render failed (HTTP ${resp.status})`,
          );
        }
        const manifest = (await resp.json()) as {
          bpm?: number;
          cycles?: number;
          durationSec?: number;
          mix?: { audioUrl?: string; peaks?: number[] };
          stems?: Array<{
            id: string;
            name: string;
            sound: string;
            isDrum?: boolean;
            audioUrl?: string;
            peaks?: number[];
          }>;
        };

        if (!manifest.mix?.audioUrl || !manifest.mix.peaks?.length ||
            !manifest.stems?.length || manifest.stems.some(st => !st.audioUrl || !st.peaks?.length)) {
          throw new Error("Incomplete stem render. Please retry.");
        }
        const realStems = manifest.stems.map((st, idx) => {
          const pal = STEM_PALETTE[idx % STEM_PALETTE.length];
          return {
            id: st.id,
            name: st.name,
            sound: st.sound,
            color: pal.color,
            tint: pal.tint,
            gain: 0.8,
            muted: false,
            solo: false,
            notes: [60, 0, 64, 0, 67, 0, 64, 0, 60, 0, 64, 0, 67, 0, 72, 0],
            waveType: "triangle" as OscillatorType,
            density: 0.7,
            isDrum: st.isDrum,
            audioUrl: st.audioUrl,
            peaks: st.peaks,
          };
        });

        if (stemsController.signal.aborted) return;

        if (refresh) renderedAudioRef.current?.load();
        setActiveTrackId("mix");
        setSessions((all) => {
          const prev = all[targetMode];
          const matchesTake = prev.takes.some(
            (t) => t.id === targetTakeId && t.code === code,
          );
          if (!matchesTake) return all;
          return {
            ...all,
            [targetMode]: {
              ...prev,
              bpm: manifest.bpm ?? prev.bpm,
              duration:
                manifest.durationSec && manifest.durationSec > 4
                  ? manifest.durationSec
                  : prev.duration,
              takes: prev.takes.map((t) =>
                t.id === targetTakeId && t.code === code
                  ? {
                      ...t,
                      audioUrl: manifest.mix?.audioUrl ?? t.audioUrl,
                      mixPeaks: manifest.mix?.peaks ?? t.mixPeaks,
                      cycles: manifest.cycles ?? t.cycles,
                      bpm: manifest.bpm,
                      durationSec: manifest.durationSec,
                      stems: realStems,
                    }
                  : t,
              ),
            },
          };
        });
        setRenderState("ready");
        setRenderError(null);
      } catch (err) {
        if (stemsController.signal.aborted) return;
        if ((err as Error)?.name === "AbortError") return;
        setPlaying(false);
        setRenderState("error");
        setRenderError(
          err instanceof Error
            ? err.message
            : "Could not render Strudel audio stems.",
        );
      }
    },
    [],
  );

  // Automatically render real Superdough per-stem WAVs & waveforms whenever Studio opens a take
  useEffect(() => {
    if (screen !== "studio" || waiting || !localRenderEnabled) return;
    if (take.code.trim() && !take.mixPeaks) {
      void renderTakeAudio(mode, take.id, take.code, session.duration);
    }
    return () => stemsAbortRef.current?.abort();
  }, [
    screen,
    waiting,
    localRenderEnabled,
    mode,
    take.id,
    take.code,
    take.mixPeaks,
    session.duration,
    renderTakeAudio,
  ]);

  // Core SSE Compose / Refine Runner (calls Next.js /api/compose -> Mock or Live Modal vLLM!)
  const runComposeRequest = useCallback(
    async ({
      targetMode,
      instruction,
      isInitial,
      attachment,
    }: {
      targetMode: Modality;
      instruction: string;
      isInitial: boolean;
      attachment?: PendingAttachment | null;
    }) => {
      stopWaiting();
      setPlaying(false);
      setComposeError(null);
      setRenderError(null);
      setRenderState("idle");
      setScreen("studio");
      setMode(targetMode);
      setWaiting(true);
      setWaitStep(0);
      setWaitElapsed(0);
      setWaitTokPerSec(null);
      setWaitThought("");
      setWaitCodeStream("");

      const currentSess = sessions[targetMode];
      const baseTakeIdx = Math.min(takeIdx, currentSess.takes.length - 1);
      const baseTake = currentSess.takes[baseTakeIdx];

      const resolvedPrompt =
        instruction.trim() ||
        (targetMode === "video"
          ? "Score this silent video clip in Strudel."
          : "Create a Strudel soundtrack for this image.");

      setWaitPrompt(resolvedPrompt);
      setWaitIsEdit(!isInitial);
      setWaitTitle(
        isInitial
          ? "Composing your Strudel score..."
          : `Refining ${baseTake.label}…`,
      );

      // Immediately update the visible source stage with the user's actual prompt/media
      // so stale starter sample prompts/tags/media are never shown while waiting!
      if (isInitial) {
        setActiveTrackId("mix");
        setTakeIdx(0);
        setDiffMode(false);
        playTimeRef.current = 0;
        setPlayTime(0);
        setSessions((all) => {
          const prev = all[targetMode];
          return {
            ...all,
            [targetMode]: {
              ...prev,
              brief: resolvedPrompt,
              tags: [],
              sections: [],
              fileName: attachment?.name,
              videoUrl: attachment?.type === "video" ? attachment.url : undefined,
              imageUrl: attachment?.type === "image" ? attachment.url : undefined,
              duration: attachment?.durationSec ?? 24,
              cuts:
                attachment?.sceneCuts && attachment.sceneCuts.length > 0
                  ? attachment.sceneCuts.map((t, i) => ({
                      t,
                      label: `Cut ${i + 1}`,
                      cue: `Detected cut at ${t.toFixed(1)}s`,
                    }))
                  : [],
            },
          };
        });
      }

      // Build multi-turn history for refinements
      const history = isInitial
        ? []
        : currentSess.takes.slice(0, baseTakeIdx + 1).map((t) => ({
            prompt: t.request,
            code: t.code,
          }));

      const payload: ComposeRequestPayload = {
        modality: targetMode,
        prompt: resolvedPrompt,
        thinkingMode: "deep",
        imageBase64: attachment?.imageBase64,
        videoFramesBase64: attachment?.framesBase64,
        videoDurationSec:
          attachment?.durationSec ?? (isInitial ? undefined : currentSess.duration),
        sceneCutsSec:
          attachment?.sceneCuts ?? (isInitial ? [] : (currentSess.cuts ?? []).map((c) => c.t)),
        history,
      };

      const startMs = performance.now();
      const clockId = setInterval(() => {
        setWaitElapsed((performance.now() - startMs) / 1000);
      }, 100);

      const controller = new AbortController();
      abortRef.current = controller;

      const applyFinalResult = (
        finalThinking: string,
        finalCode: string,
        meta?: {
          finishReason?: string;
          ttftMs?: number;
          totalMs?: number;
          decodeTokPerSec?: number;
          outputTokens?: number;
          isLive?: boolean;
        },
      ) => {
        const parsed = finalCode ? parseStrudelCode(finalCode) : null;
        const nextTakeIdx = isInitial ? 0 : currentSess.takes.length;
        const nextTakeId = isInitial ? "v1" : `v${currentSess.takes.length + 1}`;

        setSessions((all) => {
          const prev = all[targetMode];
          if (isInitial) {
            const firstTake = {
              ...prev.takes[0],
              id: "v1",
              label: "v1",
              request: payload.prompt,
              thought: finalThinking || prev.takes[0].thought,
              code: finalCode || prev.takes[0].code,
              stems:
                parsed && parsed.stems.length > 0
                  ? parsed.stems
                  : [],
              finishReason: meta?.finishReason,
              audioUrl: undefined,
              mixPeaks: undefined,
              cycles: undefined,
              bpm: parsed?.bpm,
              durationSec: undefined,
              ttftMs: meta?.ttftMs,
              totalMs: meta?.totalMs,
              decodeTokPerSec: meta?.decodeTokPerSec,
              outputTokens: meta?.outputTokens,
              live: meta?.isLive,
            };
            return {
              ...all,
              [targetMode]: {
                ...prev,
                bpm: parsed?.bpm ?? prev.bpm,
                lpf: parsed?.lpf ?? prev.lpf,
                room: parsed?.room ?? prev.room,
                sections:
                  parsed && parsed.sections.length > 0
                    ? parsed.sections
                    : prev.sections,
                title:
                  attachment?.name?.replace(/\.[^.]+$/, "") ||
                  (targetMode === "text" && instruction
                    ? instruction.length > 34
                      ? `${instruction.slice(0, 34)}...`
                      : instruction
                    : prev.title),
                fileName: attachment?.name ?? prev.fileName,
                brief: resolvedPrompt,
                duration: attachment?.durationSec ?? prev.duration,
                cuts:
                  attachment?.sceneCuts && attachment.sceneCuts.length > 0
                    ? attachment.sceneCuts.map((t, i) => ({
                        t,
                        label: `Cut ${i + 1}`,
                        cue: `Detected cut at ${t.toFixed(1)}s`,
                      }))
                    : prev.cuts,
                takes: [firstTake],
              },
            };
          }

          const newTake = {
            id: nextTakeId,
            label: nextTakeId,
            request: resolvedPrompt,
            thought: finalThinking || baseTake.thought,
            stems:
              parsed && parsed.stems.length > 0
                ? parsed.stems
                : baseTake.stems.map((st) => ({
                    ...st,
                    audioUrl: undefined,
                    peaks: undefined,
                  })),
            code: finalCode || baseTake.code,
            finishReason: meta?.finishReason,
            audioUrl: undefined,
            mixPeaks: undefined,
            cycles: undefined,
            ttftMs: meta?.ttftMs,
            totalMs: meta?.totalMs,
            decodeTokPerSec: meta?.decodeTokPerSec,
            outputTokens: meta?.outputTokens,
            live: meta?.isLive,
          };

          return {
            ...all,
            [targetMode]: {
              ...prev,
              bpm: parsed?.bpm ?? prev.bpm,
              lpf: parsed?.lpf ?? prev.lpf,
              room: parsed?.room ?? prev.room,
              sections:
                parsed && parsed.sections.length > 0
                  ? parsed.sections
                  : prev.sections,
              takes: [...prev.takes, newTake],
            },
          };
        });

        // Reset playback track cleanly to Full Mix on the newly committed take;
        // the auto-render useEffect will immediately render its stems & waveforms!
        setActiveTrackId("mix");
        setTakeIdx(nextTakeIdx);
        if (!isInitial) {
          setDiffMode(true);
          setEditorView((v) => (v === "mixer" ? "split" : v));
        } else {
          setDiffMode(false);
        }
        setCandIdx(0);
        playTimeRef.current = 0;
        setPlayTime(0);
      };

      try {
        const res = await fetch(withBasePath("/api/compose"), {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
          signal: controller.signal,
        });

        if (!res.ok || !res.body) {
          const errBody = (await res.json().catch(() => null)) as {
            error?: string;
          } | null;
          throw new Error(
            errBody?.error || `Compose API returned HTTP ${res.status}`,
          );
        }

        const reader = res.body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";
        let streamedThought = "";
        let streamedCode = "";
        let finalCode = "";
        let firstTokenMs: number | null = null;
        let doneMeta: {
          finishReason?: string;
          ttftMs?: number;
          totalMs?: number;
          decodeTokPerSec?: number;
          outputTokens?: number;
          isLive?: boolean;
        } = {};

        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });
          const frames = buffer.split("\n\n");
          buffer = frames.pop() ?? "";

          for (const frame of frames) {
            const dataLine = frame
              .split("\n")
              .find((l) => l.startsWith("data:"));
            if (!dataLine) continue;
            const evt = JSON.parse(
              dataLine.slice(5).trim(),
            ) as ComposeStreamEvent;

            if (evt.type === "stage" && typeof evt.step === "number") {
              setWaitStep(evt.step);
            } else if (evt.type === "thought" && evt.delta) {
              if (firstTokenMs === null) firstTokenMs = performance.now();
              streamedThought += evt.delta;
              setWaitThought(streamedThought);
              const decodeSec = (performance.now() - firstTokenMs) / 1000;
              if (decodeSec > 0.25) {
                const estTokens = (streamedThought.length + streamedCode.length) / 3.4;
                setWaitTokPerSec(Math.round(estTokens / decodeSec));
              }
            } else if (evt.type === "code" && evt.delta) {
              if (firstTokenMs === null) firstTokenMs = performance.now();
              streamedCode += evt.delta;
              setWaitCodeStream(streamedCode);
              const decodeSec = (performance.now() - firstTokenMs) / 1000;
              if (decodeSec > 0.25) {
                const estTokens = (streamedThought.length + streamedCode.length) / 3.4;
                setWaitTokPerSec(Math.round(estTokens / decodeSec));
              }
            } else if (evt.type === "done") {
              if (evt.thinking) streamedThought = evt.thinking;
              if (evt.code) finalCode = evt.code;
              if (evt.decodeTokPerSec) setWaitTokPerSec(evt.decodeTokPerSec);
              doneMeta = {
                finishReason: evt.finishReason,
                ttftMs: evt.ttftMs,
                totalMs: evt.totalMs,
                decodeTokPerSec: evt.decodeTokPerSec,
                outputTokens: evt.outputTokens,
                isLive: evt.mock === false,
              };
              setWaitStep(3);
            } else if (evt.type === "error") {
              throw new Error(evt.error || "Modal inference failed.");
            }
          }
        }

        const resolvedCode = finalCode || streamedCode;
        clearInterval(clockId);
        if (!controller.signal.aborted) {
          applyFinalResult(streamedThought, resolvedCode, doneMeta);
          setWaiting(false);
        }
      } catch (err) {
        clearInterval(clockId);
        if ((err as Error)?.name !== "AbortError") {
          setComposeError(
            err instanceof Error
              ? err.message
              : "Failed to compose with Modal backend.",
          );
          setWaiting(false);
        }
      }
    },
    [sessions, takeIdx, stopWaiting],
  );

  function openDemoExample(modality: Modality) {
    stopWaiting();
    setPlaying(false);
    setActiveTrackId("mix");
    setUploadedImageUrl(null);
    setUploadedVideoUrl(null);
    activeAttachmentRef.current = null;
    const freshDemo = createInitialSessions()[modality];
    setSessions((all) => ({ ...all, [modality]: freshDemo }));
    setMode(modality);
    setTakeIdx(0);
    setCandIdx(0);
    setDiffMode(false);
    setHistoryOpen(false);
    setNotesOpen(false);
    playTimeRef.current = 0;
    setPlayTime(0);
    setScreen("studio");
  }

  function handleStartCompose({
    modality,
    prompt,
    attachment,
  }: {
    modality: Modality;
    prompt: string;
    attachment?: PendingAttachment | null;
  }) {
    activeAttachmentRef.current = attachment ?? null;
    if (attachment?.type === "image") {
      setUploadedImageUrl(attachment.url);
      setUploadedVideoUrl(null);
    } else if (attachment?.type === "video") {
      setUploadedVideoUrl(attachment.url);
      setUploadedImageUrl(null);
    } else {
      setUploadedImageUrl(null);
      setUploadedVideoUrl(null);
    }
    void runComposeRequest({
      targetMode: modality,
      instruction: prompt,
      isInitial: true,
      attachment,
    });
  }

  async function handleReplaceStudioImage(file: File) {
    const url = URL.createObjectURL(file);
    setUploadedImageUrl(url);
    const imageBase64 = await encodeImageFileBase64(file).catch(() => undefined);
    const att: PendingAttachment = {
      type: "image",
      name: file.name,
      url,
      imageBase64,
    };
    activeAttachmentRef.current = att;
    void runComposeRequest({
      targetMode: "image",
      instruction: "Create a Strudel soundtrack for this image.",
      isInitial: true,
      attachment: att,
    });
  }

  async function handleReplaceStudioVideo(file: File) {
    const url = URL.createObjectURL(file);
    setUploadedVideoUrl(url);
    const prep = await prepareVideoClientSide(file).catch(() => undefined);
    const att: PendingAttachment = {
      type: "video",
      name: file.name,
      url,
      framesBase64: prep?.framesBase64,
      sceneCuts: prep?.sceneCutsSec,
      durationSec: prep?.durationSec,
    };
    activeAttachmentRef.current = att;
    void runComposeRequest({
      targetMode: "video",
      instruction: "Score this silent video clip in Strudel.",
      isInitial: true,
      attachment: att,
    });
  }

  function handleSeek(timeSec: number) {
    const clamped = Math.max(0, Math.min(session.duration, timeSec));
    playTimeRef.current = clamped;
    setPlayTime(clamped);
    if (renderedAudioRef.current && activeAudioUrl) {
      renderedAudioRef.current.currentTime = clamped;
    }
  }

  function handleTogglePlayMix() {
    if (playing && activeTrackId === "mix") {
      setPlaying(false);
      return;
    }
    setActiveTrackId("mix");
    setPlaying(true);
  }

  function handleTogglePlayStem(stemId: string) {
    if (playing && activeTrackId === stemId) {
      setPlaying(false);
      return;
    }
    setActiveTrackId(stemId);
    setPlaying(true);
  }

  function handleRefineSubmit(e: React.FormEvent) {
    e.preventDefault();
    const clean = refineText.trim();
    if (!clean) return;
    setRefineText("");
    void runComposeRequest({
      targetMode: mode,
      instruction: clean,
      isInitial: false,
      attachment: activeAttachmentRef.current,
    });
  }

  const handleAddCut = () =>
    updateCurrentSession((s) => {
      const t = Number(
        Math.max(0.8, Math.min(s.duration - 0.8, playTime || 5.5)).toFixed(1),
      );
      const cuts = s.cuts ?? [];
      if (cuts.some((c) => Math.abs(c.t - t) < 0.4)) return s;
      return {
        ...s,
        cuts: [
          ...cuts,
          { t, label: "Custom Cut", cue: `Marked at ${t.toFixed(1)}s` },
        ].sort((a, b) => a.t - b.t),
      };
    });

  const handleRemoveCut = (index: number) =>
    updateCurrentSession((s) => ({
      ...s,
      cuts: (s.cuts ?? []).filter((_, i) => i !== index),
    }));

  const handleRescoreCuts = () => {
    const cutsStr = (session.cuts ?? []).map((c) => `${c.t.toFixed(1)}s`).join(", ");
    void runComposeRequest({
      targetMode: "video",
      instruction: `Re-align dramatic hits to cuts [${cutsStr}]`,
      isInitial: false,
      attachment: activeAttachmentRef.current,
    });
  };

  return (
    <div className="relative flex min-h-screen flex-col">
      <MusicalAmbientBackdrop active={playing || waiting} />

      <StudioHeader
        activeTab={screen === "judge" ? "judge" : "compose"}
        inEditor={screen === "studio"}
        onGoHome={handleGoHome}
        onOpenJudge={handleOpenJudge}
        onOpenInfo={() => setInfoOpen(true)}
      />

      {screen === "judge" ? (
        <HumanAuditStage />
      ) : screen === "start" ? (
        <StartLauncher
          onCompose={handleStartCompose}
          onOpenExample={openDemoExample}
        />
      ) : (
        <main className="relative z-10 mx-auto w-full max-w-7xl flex-1 space-y-4 px-4 pt-4 pb-24 sm:px-6">
          {/* ZONE 1: MODALITY SOURCE & PREVIEW STAGE */}
          <ModalitySourceStage
            session={session}
            playTime={playTime}
            playing={playing}
            abSilent={abSilent}
            uploadedImageUrl={uploadedImageUrl}
            uploadedVideoUrl={uploadedVideoUrl}
            onToggleSilent={setAbSilent}
            onSeek={handleSeek}
            onReplaceImage={(file) => void handleReplaceStudioImage(file)}
            onReplaceVideo={(file) => void handleReplaceStudioVideo(file)}
            onAddCut={handleAddCut}
            onRemoveCut={handleRemoveCut}
            onRescoreCuts={handleRescoreCuts}
          />

          {/* LIVE MODAL / AUDIO RENDER ERROR BANNER (with 1-click Auto-Fix for Strudel errors) */}
          {(composeError || (renderState === "error" && renderError)) && (
            <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-red-500/35 bg-red-500/10 px-4 py-2.5 text-xs text-red-200">
              <div className="flex min-w-0 items-center gap-2">
                <AlertCircle className="h-4 w-4 shrink-0 text-red-400" />
                <span className="truncate">
                  {composeError ||
                    (take.finishReason === "length"
                      ? `Generation hit the token limit before finishing (${renderError}) — click Auto-Fix to complete it.`
                      : `Strudel render error: ${renderError}`)}
                </span>
              </div>
              <div className="flex shrink-0 items-center gap-2">
                {!composeError && renderError && (
                  <>
                    <button
                      type="button"
                      onClick={() => {
                        setRenderError(null);
                        void renderTakeAudio(mode, take.id, take.code, session.duration, true);
                      }}
                      className="rounded-lg border border-red-400/40 bg-red-500/15 px-2.5 py-1 font-semibold text-red-100 hover:bg-red-500/30"
                    >
                      Retry Render
                    </button>
                    <button
                      type="button"
                      onClick={() =>
                        void runComposeRequest({
                          targetMode: mode,
                          instruction: `Fix this Strudel runtime error so it renders cleanly: ${renderError}`,
                          isInitial: false,
                          attachment: activeAttachmentRef.current,
                        })
                      }
                      className="rounded-lg border border-red-400/50 bg-red-500/20 px-2.5 py-1 font-semibold text-red-100 hover:bg-red-500/35"
                    >
                      Auto-Fix with Gemma 4
                    </button>
                  </>
                )}
                <button
                  type="button"
                  onClick={() => {
                    setComposeError(null);
                    setRenderError(null);
                  }}
                  className="rounded-md p-1 text-red-300 hover:bg-red-500/20"
                  aria-label="Dismiss error"
                >
                  <X className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>
          )}

          {/* HIDDEN REAL SUPERDOUGH AUDIO ELEMENT (keyed so track/edit switches always load cleanly) */}
          <audio
            key={activeAudioUrl ?? "none"}
            ref={renderedAudioRef}
            src={activeAudioUrl}
            preload="auto"
            onError={() => {
              if (!activeAudioUrl) return;
              setPlaying(false);
              setRenderState("error");
              setRenderError("This audio file could not be loaded. Retry the render.");
            }}
            className="hidden"
          />

          {/* WAITING EXPERIENCE OR ACTIVE EDITOR WORKBENCH + INSPECTOR */}
          {waiting ? (
            <WaitingStage
              modality={mode}
              backendMode={backendMode}
              activeStep={waitStep}
              elapsedSec={waitElapsed}
              liveTokPerSec={waitTokPerSec}
              thoughtStream={waitThought}
              codeStream={waitCodeStream}
              statusTitle={waitTitle}
              activePrompt={waitPrompt}
              isEdit={waitIsEdit}
            />
          ) : (
            <>
              {/* ZONE 2: UNIFIED EDITOR & TUNELM WAVEFORM WORKBENCH */}
              <EditorWorkbench
                session={session}
                takeIdx={takeIdx}
                candIdx={candIdx}
                editorView={editorView}
                renderState={renderState}
                activeTrackId={activeTrackId}
                diffMode={diffMode}
                notesOpen={notesOpen}
                historyOpen={historyOpen}
                playing={playing}
                loop={loop}
                playTime={playTime}
                onSelectTake={(idx, openDiff) => {
                  setTakeIdx(idx);
                  setActiveTrackId("mix");
                  setPlaying(false);
                  if (openDiff) {
                    setDiffMode(true);
                    setEditorView((v) => (v === "mixer" ? "split" : v));
                  }
                }}
                onSelectCand={setCandIdx}
                onSelectView={(v) => {
                  setEditorView(v);
                  if (v === "mixer") setDiffMode(false);
                }}
                onToggleDiff={() => {
                  if (session.takes.length < 2) return;
                  setDiffMode((d) => {
                    const next = !d;
                    if (next && editorView === "mixer") setEditorView("split");
                    return next;
                  });
                }}
                onToggleNotes={() => setNotesOpen((o) => !o)}
                onToggleHistory={() => setHistoryOpen((o) => !o)}
                onTogglePlayMix={handleTogglePlayMix}
                onTogglePlayStem={handleTogglePlayStem}
                onToggleLoop={() => setLoop((l) => !l)}
                onSeek={handleSeek}
                onOpenExport={() => setExportOpen(true)}
              />

              {/* ZONE 3: COMMON ARRANGEMENT STRUCTURE ACROSS ALL MODALITIES */}
              <ModalityInspector
                session={session}
                playTime={playTime}
                onSeek={handleSeek}
              />
            </>
          )}
        </main>
      )}

      {/* FLOATING FOLLOW-UP REFINE DOCK (Only in Active Studio when not waiting) */}
      {screen === "studio" && !waiting && (
        <div className="pointer-events-none fixed inset-x-0 bottom-0 z-30 bg-gradient-to-t from-[var(--paper)] via-[var(--paper)]/92 to-transparent px-4 pt-5 pb-3.5">
          <div className="pointer-events-auto mx-auto max-w-4xl">
            {/* Refine Form */}
            <form
              onSubmit={handleRefineSubmit}
              className="studio-card flex flex-wrap items-center gap-2 rounded-2xl p-2 sm:flex-nowrap"
            >
              <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-xl border border-[var(--line)] bg-[var(--accent-soft)] text-[var(--accent)]">
                <Sparkles className="h-4 w-4" />
              </span>
              <input
                type="text"
                value={refineText}
                onChange={(e) => setRefineText(e.target.value)}
                placeholder={`Ask Gemma 4 to refine ${take.label} (e.g. "add warm strings on the second cut")...`}
                className="min-w-[180px] flex-1 bg-transparent px-1.5 py-1.5 text-xs text-[var(--ink)] outline-none placeholder:text-[var(--muted)] sm:text-sm"
              />
              <div className="ml-auto flex shrink-0 items-center gap-1.5">
                <button
                  type="submit"
                  className="studio-cta inline-flex items-center gap-1.5 rounded-xl px-4 py-2 text-xs font-semibold transition-all"
                >
                  <span>Refine</span>
                  <ArrowRight className="h-3.5 w-3.5" />
                </button>
              </div>
            </form>
          </div>
        </div>
      )}

      <InfoModal open={infoOpen} onClose={() => setInfoOpen(false)} />

      <ExportModal
        open={exportOpen}
        title={session.title}
        durationSec={session.duration}
        stems={take.stems}
        strudelCode={take.code}
        audioUrl={take.audioUrl}
        onClose={() => setExportOpen(false)}
      />
    </div>
  );
}
