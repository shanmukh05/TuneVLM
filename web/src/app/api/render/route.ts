import { execFile } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync } from "node:fs";
import { mkdir, readFile, stat } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { NextRequest } from "next/server";

export const runtime = "nodejs";
export const maxDuration = 60;

const REPO_ROOT = path.resolve(process.cwd(), "..");
const RUNTIME_SCRIPT = path.join(REPO_ROOT, "verifier", "runtime.mjs");
const RENDER_SCRIPT = path.join(REPO_ROOT, "verifier", "render.mjs");
const RENDER_CACHE_DIR = path.join(os.tmpdir(), "tunevlm-web-renders");
const ASSET_CACHE_DIR = path.join(os.tmpdir(), "tunevlm-strudel-assets");

function runNodeScript(
  scriptPath: string,
  args: string[],
  stdinPayload: string,
  timeoutMs: number,
): Promise<{ stdout: string; stderr: string }> {
  return new Promise((resolve, reject) => {
    const child = execFile(
      process.execPath,
      [scriptPath, ...args],
      {
        cwd: REPO_ROOT,
        timeout: timeoutMs,
        maxBuffer: 32 * 1024 * 1024,
      },
      (err, stdout, stderr) => {
        if (err) {
          reject(
            new Error(
              (stderr || stdout || err.message || "Node verifier failed")
                .trim()
                .slice(0, 400),
            ),
          );
          return;
        }
        resolve({ stdout, stderr });
      },
    );
    child.stdin?.write(stdinPayload);
    child.stdin?.end();
  });
}

function parseLastJsonLine<T>(stdout: string): T {
  const lines = stdout
    .split("\n")
    .map((l) => l.trim())
    .filter(Boolean);
  for (let i = lines.length - 1; i >= 0; i--) {
    if (lines[i].startsWith("{")) {
      return JSON.parse(lines[i]) as T;
    }
  }
  throw new Error(`No JSON payload found in verifier output: ${stdout.slice(-200)}`);
}

export async function POST(req: NextRequest) {
  if (!existsSync(RUNTIME_SCRIPT) || !existsSync(RENDER_SCRIPT)) {
    return Response.json(
      {
        available: false,
        error: "Local Node Superdough verifier is unavailable in this environment.",
      },
      { status: 501 },
    );
  }

  let body: Record<string, unknown>;
  try {
    body = (await req.json()) as Record<string, unknown>;
  } catch {
    return Response.json({ error: "Invalid JSON body." }, { status: 400 });
  }

  const code = typeof body.code === "string" ? body.code.trim() : "";
  if (!code || code.length > 64_000) {
    return Response.json(
      { error: "Provide valid Strudel code (1–64,000 chars)." },
      { status: 400 },
    );
  }

  const requestedSec =
    typeof body.seconds === "number" && Number.isFinite(body.seconds)
      ? Math.max(8, Math.min(35, body.seconds))
      : 24;

  const cacheKey = createHash("sha256")
    .update(`${requestedSec.toFixed(1)}::${code}`)
    .digest("hex")
    .slice(0, 24);
  const wavPath = path.join(RENDER_CACHE_DIR, `${cacheKey}.wav`);

  try {
    await mkdir(RENDER_CACHE_DIR, { recursive: true });
    await mkdir(ASSET_CACHE_DIR, { recursive: true });

    // Serve cached WAV if already rendered
    if (existsSync(wavPath)) {
      const info = await stat(wavPath);
      if (info.size > 44) {
        const wav = await readFile(wavPath);
        return new Response(wav, {
          status: 200,
          headers: {
            "Content-Type": "audio/wav",
            "Cache-Control": "private, max-age=300",
            "X-Strudel-Cache": "hit",
          },
        });
      }
    }

    // 1. Evaluate & query events in pure-Node Strudel runtime
    const verifyReq = JSON.stringify({
      schema_version: 2,
      operation: "verify",
      request_id: cacheKey,
      code,
      cycles: 24,
      max_events: 24000,
    });
    const verifyOut = await runNodeScript(RUNTIME_SCRIPT, [], verifyReq, 20_000);
    const verified = parseLastJsonLine<{
      valid: boolean;
      error?: string;
      stage?: string;
      cpm?: number;
      events?: unknown[];
      sounds?: string[];
      cycles?: number;
    }>(verifyOut.stdout);

    if (!verified.valid || !verified.events?.length || !verified.cpm) {
      return Response.json(
        {
          available: true,
          valid: false,
          stage: verified.stage ?? "evaluate",
          error: verified.error || "Strudel verification produced no audible events.",
        },
        { status: 422 },
      );
    }

    const totalSongSec = verified.cycles
      ? Math.min(35, Math.max(8, (verified.cycles * 60) / verified.cpm))
      : requestedSec;
    const renderSec = Math.min(requestedSec, Math.max(10, totalSongSec));

    // 2. Render 48 kHz stereo WAV via Superdough + node-web-audio-api
    const renderReq = JSON.stringify({
      cpm: verified.cpm,
      seconds: Number(renderSec.toFixed(2)),
      events: verified.events,
    });
    const renderOut = await runNodeScript(
      RENDER_SCRIPT,
      [wavPath, ASSET_CACHE_DIR],
      renderReq,
      45_000,
    );
    const stats = parseLastJsonLine<{
      duration_sec?: number;
      rms_dbfs?: number;
    }>(renderOut.stdout);

    const wav = await readFile(wavPath);
    return new Response(wav, {
      status: 200,
      headers: {
        "Content-Type": "audio/wav",
        "Cache-Control": "private, max-age=300",
        "X-Strudel-Cache": "miss",
        "X-Strudel-Cpm": String(verified.cpm),
        "X-Strudel-Duration": String(stats.duration_sec ?? renderSec),
        "X-Strudel-Sounds": (verified.sounds ?? []).slice(0, 12).join(","),
      },
    });
  } catch (err) {
    return Response.json(
      {
        available: true,
        valid: false,
        error:
          err instanceof Error ? err.message : "Failed to render Strudel audio.",
      },
      { status: 422 },
    );
  }
}
