import { existsSync } from "node:fs";
import { readFile, stat } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { NextRequest } from "next/server";

export const runtime = "nodejs";

const STEMS_CACHE_ROOT = path.join(os.tmpdir(), "tunevlm-web-stems");
const VALID_HASH = /^[a-f0-9]{16,32}$/;
const VALID_FILE = /^(?:mix|stem_\d{1,2})\.(?:wav|mp3)$/;

function getModalConfig() {
  const url = process.env.TUNEVLM_MODAL_URL?.replace(/\/$/, "");
  const key = process.env.TUNEVLM_MODAL_KEY;
  const secret = process.env.TUNEVLM_MODAL_SECRET;
  return url && key && secret ? { url, key, secret } : null;
}

export async function GET(
  req: NextRequest,
  context: { params: Promise<{ hash: string; file: string }> },
) {
  const { hash, file } = await context.params;
  if (!VALID_HASH.test(hash) || !VALID_FILE.test(file)) {
    return Response.json({ error: "Invalid stem asset path." }, { status: 400 });
  }

  const contentType = file.endsWith(".mp3") ? "audio/mpeg" : "audio/wav";
  const filePath = path.join(STEMS_CACHE_ROOT, hash, file);

  if (!existsSync(filePath)) {
    // Proxy from Modal CPU stem store in production (Vercel)
    const modalCfg = getModalConfig();
    if (!modalCfg) {
      return Response.json({ error: "Stem audio not found." }, { status: 404 });
    }
    const headers: Record<string, string> = {
      "Modal-Key": modalCfg.key,
      "Modal-Secret": modalCfg.secret,
    };
    const range = req.headers.get("range");
    if (range) headers.Range = range;

    const upstream = await fetch(`${modalCfg.url}/v1/stems/${hash}/${file}`, {
      method: "GET",
      headers,
      redirect: "error",
    });
    if (!upstream.ok && upstream.status !== 206) {
      return Response.json(
        { error: "Stem audio not found." },
        { status: upstream.status === 404 ? 404 : 502 },
      );
    }

    const outHeaders = new Headers({
      "Content-Type": upstream.headers.get("content-type") || contentType,
      "Accept-Ranges": "bytes",
      "Cache-Control": "private, max-age=3600",
    });
    const contentLength = upstream.headers.get("content-length");
    if (contentLength) outHeaders.set("Content-Length", contentLength);
    const contentRange = upstream.headers.get("content-range");
    if (contentRange) outHeaders.set("Content-Range", contentRange);

    return new Response(upstream.body, {
      status: upstream.status,
      headers: outHeaders,
    });
  }

  const info = await stat(filePath);
  const total = info.size;
  const buf = await readFile(filePath);
  const range = req.headers.get("range");

  if (range) {
    const match = range.match(/bytes=(\d*)-(\d*)/);
    if (match) {
      const start = match[1] ? parseInt(match[1], 10) : 0;
      const end = match[2] ? Math.min(total - 1, parseInt(match[2], 10)) : total - 1;
      if (start >= 0 && start <= end && end < total) {
        const chunk = buf.subarray(start, end + 1);
        return new Response(chunk, {
          status: 206,
          headers: {
            "Content-Type": contentType,
            "Content-Range": `bytes ${start}-${end}/${total}`,
            "Accept-Ranges": "bytes",
            "Content-Length": String(chunk.length),
            "Cache-Control": "private, max-age=3600",
          },
        });
      }
    }
  }

  return new Response(buf, {
    status: 200,
    headers: {
      "Content-Type": contentType,
      "Accept-Ranges": "bytes",
      "Content-Length": String(total),
      "Cache-Control": "private, max-age=3600",
    },
  });
}
