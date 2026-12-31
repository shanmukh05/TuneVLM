import { execFile } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync } from "node:fs";
import { mkdir, readFile, stat } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { NextRequest } from "next/server";
import { withBasePath } from "@/lib/config";

export const runtime = "nodejs";
export const maxDuration = 180;

const REPO_ROOT = path.resolve(process.cwd(), "..");
const RENDER_STEMS_SCRIPT = path.join(REPO_ROOT, "verifier", "render-stems.mjs");
const STEMS_CACHE_ROOT = path.join(os.tmpdir(), "tunevlm-web-stems");
const ASSET_CACHE_DIR = path.join(os.tmpdir(), "tunevlm-strudel-assets");

interface RawManifest {
  ok: boolean;
  cpm: number;
  bpm: number;
  cycles: number;
  durationSec: number;
  buckets: number;
  mix: { file: string; peaks: number[] };
  stems: Array<{
    id: string;
    name: string;
    sound: string;
    isDrum: boolean;
    file: string | null;
    peaks: number[];
  }>;
}

function attachUrls(hash: string, m: RawManifest) {
  return {
    ...m,
    hash,
    mix: {
      audioUrl: withBasePath(`/api/stems/${hash}/${m.mix.file}`),
      peaks: m.mix.peaks,
    },
    stems: m.stems.map((s) => ({
      ...s,
      audioUrl: s.file ? withBasePath(`/api/stems/${hash}/${s.file}`) : undefined,
    })),
  };
}

function runRenderStems(
  outDir: string,
  payload: string,
): Promise<RawManifest> {
  return new Promise((resolve, reject) => {
    const child = execFile(
      process.execPath,
      [RENDER_STEMS_SCRIPT, outDir, ASSET_CACHE_DIR],
      {
        cwd: REPO_ROOT,
        timeout: 160_000,
        maxBuffer: 32 * 1024 * 1024,
      },
      (err, stdout, stderr) => {
        if (err) {
          if (err.killed || err.signal === "SIGTERM") {
            reject(
              new Error(
                "Audio stem rendering timed out while loading soundfonts — retry to finish from cache.",
              ),
            );
            return;
          }
          const noise = [
            /cannot use window: not in browser\?/i,
            /@strudel\/core was loaded more than once/i,
            /multiple versions of strudel installed/i,
            /npm ls @strudel\/core/i,
          ];
          const cleanLines = (stderr || "")
            .split("\n")
            .map((l) => l.trim())
            .filter((l) => l && !noise.some((re) => re.test(l)));
          const msg =
            cleanLines.slice(-2).join(" — ") ||
            (stdout || "").trim().slice(-240) ||
            err.message ||
            "Stem rendering failed";
          reject(new Error(msg.slice(0, 320)));
          return;
        }
        const lines = stdout
          .split("\n")
          .map((l) => l.trim())
          .filter(Boolean);
        for (let i = lines.length - 1; i >= 0; i--) {
          if (lines[i].startsWith("{")) {
            try {
              resolve(JSON.parse(lines[i]) as RawManifest);
            } catch {
              reject(new Error("Invalid stem manifest JSON."));
            }
            return;
          }
        }
        reject(new Error("Missing stem manifest JSON from renderer."));
      },
    );
    child.stdin?.on("error", () => {}); // execFile reports early exit
    child.stdin?.end(payload);
  });
}

// Coalesce concurrent requests for the exact same Strudel script
const inflight = new Map<string, Promise<RawManifest>>();

function getModalConfig() {
  const url = process.env.TUNEVLM_MODAL_URL?.replace(/\/$/, "");
  const key = process.env.TUNEVLM_MODAL_KEY;
  const secret = process.env.TUNEVLM_MODAL_SECRET;
  return url && key && secret ? { url, key, secret } : null;
}

export async function POST(req: NextRequest) {
  let body: Record<string, unknown>;
  try {
    body = (await req.json()) as Record<string, unknown>;
  } catch {
    return Response.json({ error: "Invalid JSON body." }, { status: 400 });
  }

  const code = typeof body.code === "string" ? body.code.trim() : "";
  if (!code || code.length > 64_000) {
    return Response.json({ error: "Invalid Strudel code." }, { status: 400 });
  }

  const seconds =
    typeof body.seconds === "number" && Number.isFinite(body.seconds)
      ? Math.max(8, Math.min(35, body.seconds))
      : 28;

  // On Vercel (where ../verifier/render-stems.mjs is not present), delegate to Modal CPU stem renderer
  if (!existsSync(RENDER_STEMS_SCRIPT)) {
    const modalCfg = getModalConfig();
    if (!modalCfg) {
      return Response.json(
        { available: false, error: "Stem renderer is unavailable." },
        { status: 501 },
      );
    }
    try {
      const upstream = await fetch(`${modalCfg.url}/v1/stems`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "Modal-Key": modalCfg.key,
          "Modal-Secret": modalCfg.secret,
        },
        body: JSON.stringify({ code, seconds, refresh: body.refresh === true }),
        signal: req.signal,
        redirect: "error",
      });
      if (!upstream.ok) {
        const errJson = (await upstream.json().catch(() => null)) as {
          error?: string;
        } | null;
        return Response.json(
          {
            available: true,
            error:
              errJson?.error ||
              `Remote stem renderer returned HTTP ${upstream.status}.`,
          },
          { status: upstream.status >= 500 ? 502 : upstream.status },
        );
      }
      const remote = (await upstream.json()) as RawManifest & { hash: string };
      return Response.json(attachUrls(remote.hash, remote), {
        headers: {
          "X-Strudel-Cache": upstream.headers.get("x-strudel-cache") || "remote",
        },
      });
    } catch (err) {
      return Response.json(
        {
          available: true,
          error:
            err instanceof Error
              ? err.message
              : "Failed to reach remote stem renderer.",
        },
        { status: 502 },
      );
    }
  }

  const hash = createHash("sha256")
    .update(`v3::${seconds.toFixed(3)}::${code}`)
    .digest("hex")
    .slice(0, 24);
  const outDir = path.join(STEMS_CACHE_ROOT, hash);
  const manifestPath = path.join(outDir, "manifest.json");

  try {
    await mkdir(STEMS_CACHE_ROOT, { recursive: true });
    if (body.refresh !== true && existsSync(manifestPath)) {
      try {
        const cached = JSON.parse(await readFile(manifestPath, "utf8")) as RawManifest;
        const tracks = [cached.mix, ...cached.stems];
        const sizes = await Promise.all(tracks.map(async ({ file }) =>
          file ? (await stat(path.join(outDir, file))).size : 0,
        ));
        if (cached.ok && cached.stems.length && sizes.every(n => n > 44 && n === sizes[0])) {
          return Response.json(attachUrls(hash, cached), {
            headers: { "X-Strudel-Cache": "hit" },
          });
        }
      } catch {
        // Missing audio or interrupted cache writes are repaired by rendering below.
      }
    }

    let job = inflight.get(hash);
    if (!job) {
      job = runRenderStems(outDir, JSON.stringify({ code, seconds })).finally(
        () => inflight.delete(hash),
      );
      inflight.set(hash, job);
    }
    const manifest = await job;
    return Response.json(attachUrls(hash, manifest), {
      headers: { "X-Strudel-Cache": "miss" },
    });
  } catch (err) {
    return Response.json(
      {
        available: true,
        error:
          err instanceof Error ? err.message : "Failed to render audio stems.",
      },
      { status: 422 },
    );
  }
}
