import { NextRequest } from "next/server";
import { createInitialSessions } from "@/lib/mock-data";
import type { ComposeRequestPayload, ComposeStreamEvent } from "@/lib/types";

export const runtime = "nodejs";
export const maxDuration = 300;

const encoder = new TextEncoder();

function formatSse(event: ComposeStreamEvent): Uint8Array {
  return encoder.encode(`data: ${JSON.stringify(event)}\n\n`);
}

function validatePayload(body: unknown): ComposeRequestPayload | string {
  if (!body || typeof body !== "object") {
    return "Request body must be a JSON object.";
  }
  const b = body as Record<string, unknown>;
  const modality = b.modality;
  if (modality !== "text" && modality !== "image" && modality !== "video") {
    return "Invalid modality. Expected text, image, or video.";
  }
  const prompt = typeof b.prompt === "string" ? b.prompt.trim() : "";
  if (prompt.length > 2000) {
    return "Prompt must be 2,000 characters or fewer.";
  }
  if (modality === "text" && !prompt) {
    return "Enter a musical prompt.";
  }

  const thinkingMode = b.thinkingMode === "fast" ? "fast" : "deep";
  const numCandidates =
    typeof b.numCandidates === "number"
      ? Math.max(1, Math.min(2, Math.round(b.numCandidates)))
      : 1;

  const historyRaw = Array.isArray(b.history) ? b.history : [];
  const history = historyRaw
    .slice(-6)
    .filter(
      (turn): turn is { prompt: string; code: string } =>
        Boolean(turn) &&
        typeof (turn as Record<string, unknown>).prompt === "string" &&
        typeof (turn as Record<string, unknown>).code === "string",
    )
    .map((t) => ({
      prompt: t.prompt.slice(0, 1200),
      code: t.code.slice(0, 24000),
    }));

  const imageBase64 =
    typeof b.imageBase64 === "string" && b.imageBase64.length <= 2_500_000
      ? b.imageBase64
      : undefined;

  const videoFramesBase64 = Array.isArray(b.videoFramesBase64)
    ? b.videoFramesBase64
        .filter((f): f is string => typeof f === "string" && f.length <= 450_000)
        .slice(0, 24)
    : undefined;

  const videoDurationSec =
    typeof b.videoDurationSec === "number" && Number.isFinite(b.videoDurationSec)
      ? Math.max(1, Math.min(60, b.videoDurationSec))
      : undefined;

  const sceneCutsSec = Array.isArray(b.sceneCutsSec)
    ? b.sceneCutsSec
        .filter((t): t is number => typeof t === "number" && Number.isFinite(t))
        .slice(0, 12)
    : undefined;

  return {
    modality,
    prompt:
      prompt ||
      (modality === "video"
        ? "Score this video in Strudel."
        : "Write a Strudel composition that matches this image."),
    thinkingMode,
    numCandidates,
    imageBase64,
    videoFramesBase64,
    videoDurationSec,
    sceneCutsSec,
    history,
  };
}

function createMockSseStream(
  payload: ComposeRequestPayload,
  signal: AbortSignal,
): ReadableStream<Uint8Array> {
  const sessions = createInitialSessions();
  const baseSession = sessions[payload.modality];
  const isEdit = (payload.history?.length ?? 0) > 0;
  const lastTurn = payload.history?.[payload.history.length - 1];

  const thoughtText = isEdit
    ? `Revising previous arrangement for "${payload.prompt}". Preserving ${baseSession.bpm} BPM in ${baseSession.key} while introducing an expressive celesta counter-line and opening stereo room depth.`
    : `Analyzing ${payload.modality} input (${payload.thinkingMode} thinking). Setting tempo to ${baseSession.bpm} BPM in ${baseSession.key}, balancing ${baseSession.takes[0].stems.length} verified Strudel voices, and aligning transitions cleanly.`;

  const codeText = isEdit && lastTurn
    ? `${lastTurn.code}\n\n// Revision: ${payload.prompt}\n$: note("a4 ~ c5 d5 ~ e5 d5 ~ c5 ~ a4 c5 d5 f5 e5 d5")\n  .s("gm_celesta").lpf(3200).room(0.52).gain(0.48)`
    : baseSession.takes[0].code;

  const sleep = (ms: number) =>
    new Promise<void>((resolve) => {
      const id = setTimeout(resolve, ms);
      signal.addEventListener(
        "abort",
        () => {
          clearTimeout(id);
          resolve();
        },
        { once: true },
      );
    });

  return new ReadableStream<Uint8Array>({
    async start(controller) {
      const send = (evt: ComposeStreamEvent) => {
        if (!signal.aborted) controller.enqueue(formatSse(evt));
      };

      try {
        // Step 0: Media / Prompt prep
        send({ type: "stage", step: 0, label: "Preparing multimodal input" });
        await sleep(950);
        if (signal.aborted) return;

        // Step 1: Gemma 4 streaming <thought>
        send({ type: "stage", step: 1, label: "Gemma 4 planning arrangement" });
        const words = thoughtText.split(" ");
        for (let i = 0; i < words.length; i += 2) {
          if (signal.aborted) return;
          const chunk =
            (i === 0 ? "" : " ") + words.slice(i, i + 2).join(" ");
          send({ type: "thought", delta: chunk });
          await sleep(165);
        }

        // Step 2: Writing Strudel JS
        send({ type: "stage", step: 2, label: "Generating Strudel voices" });
        await sleep(1600);
        if (signal.aborted) return;

        // Step 3: Local Audio synthesis ready
        send({ type: "stage", step: 3, label: "Verifying AST & preparing stems" });
        await sleep(750);
        if (signal.aborted) return;

        send({
          type: "done",
          thinking: thoughtText,
          code: codeText,
          ttftMs: 380,
          totalMs: 6200,
          mock: true,
        });
      } finally {
        try {
          controller.close();
        } catch {
          // already closed
        }
      }
    },
  });
}

export async function POST(req: NextRequest) {
  let rawBody: unknown;
  try {
    rawBody = await req.json();
  } catch {
    return Response.json(
      { error: "Request body must contain valid JSON." },
      { status: 400 },
    );
  }

  const validated = validatePayload(rawBody);
  if (typeof validated === "string") {
    return Response.json({ error: validated }, { status: 400 });
  }

  const sseHeaders = {
    "Content-Type": "text/event-stream; charset=utf-8",
    "Cache-Control": "no-cache, no-store, must-revalidate",
    Connection: "keep-alive",
    "X-Accel-Buffering": "no",
  };

  const mockForced = process.env.TUNEVLM_MOCK_MODE === "true";
  const modalUrl = process.env.TUNEVLM_MODAL_URL?.replace(/\/$/, "");
  const modalKey = process.env.TUNEVLM_MODAL_KEY;
  const modalSecret = process.env.TUNEVLM_MODAL_SECRET;

  // Use mock SSE stream while UI dummy mode is active or Modal credentials aren't configured
  if (mockForced || !modalUrl || !modalKey || !modalSecret) {
    const stream = createMockSseStream(validated, req.signal);
    return new Response(stream, { headers: sseHeaders });
  }

  // Live Modal vLLM FP8 Gemma 4 SSE proxy
  try {
    const upstream = await fetch(`${modalUrl}/v1/compose/stream`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Accept: "text/event-stream",
        "Modal-Key": modalKey,
        "Modal-Secret": modalSecret,
      },
      body: JSON.stringify({
        modality: validated.modality,
        prompt: validated.prompt,
        enable_thinking: validated.thinkingMode === "deep",
        num_candidates: validated.numCandidates ?? 1,
        image_jpeg_b64: validated.imageBase64 ?? null,
        frames_jpeg_b64: validated.videoFramesBase64 ?? null,
        video_duration_sec: validated.videoDurationSec ?? null,
        scene_cuts_sec: validated.sceneCutsSec ?? [],
        history: validated.history ?? [],
      }),
      signal: req.signal,
      redirect: "error",
    });

    if (!upstream.ok || !upstream.body) {
      const errText = await upstream.text().catch(() => "");
      return Response.json(
        { error: `Modal inference failed (HTTP ${upstream.status}): ${errText.slice(0, 200)}` },
        { status: upstream.status >= 500 ? 502 : upstream.status },
      );
    }

    return new Response(upstream.body, { headers: sseHeaders });
  } catch (err) {
    return Response.json(
      {
        error:
          err instanceof Error
            ? err.message
            : "Could not reach Modal inference backend.",
      },
      { status: 502 },
    );
  }
}
