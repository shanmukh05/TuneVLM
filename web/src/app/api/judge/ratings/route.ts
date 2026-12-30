import { NextRequest } from "next/server";

export const runtime = "nodejs";

const VALID_MODALITIES = new Set(["text", "edit", "image", "video"]);
const VALID_VERDICTS = new Set(["", "accept", "borderline", "reject"]);

function getSupabaseConfig() {
  const url = process.env.SUPABASE_URL?.replace(/\/$/, "");
  // Prefer server-side service role key if configured; otherwise use publishable key with RLS x-rater-id header
  const apiKey =
    process.env.SUPABASE_SERVICE_ROLE_KEY ||
    process.env.SUPABASE_PUBLISHABLE_KEY ||
    process.env.NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY ||
    process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY;
  return url && apiKey ? { url, apiKey, isServiceRole: Boolean(process.env.SUPABASE_SERVICE_ROLE_KEY) } : null;
}

function normalizeRaterId(raw: unknown): string | null {
  if (typeof raw !== "string") return null;
  const cleaned = raw.trim();
  if (!cleaned || cleaned.length > 64) return null;
  return cleaned;
}

function supabaseHeaders(cfg: { apiKey: string; isServiceRole: boolean }, raterId: string, extra?: Record<string, string>) {
  const headers: Record<string, string> = {
    apikey: cfg.apiKey,
    "Content-Type": "application/json",
    "x-rater-id": raterId,
    ...extra,
  };
  // Legacy JWT keys use Authorization Bearer; sb_publishable_/sb_secret_ keys work with apikey header
  if (cfg.apiKey.startsWith("eyJ")) {
    headers.Authorization = `Bearer ${cfg.apiKey}`;
  }
  return headers;
}

/**
 * GET /api/judge/ratings?raterId=rater-1
 * Fetches all persisted ratings for a rater from Supabase.
 */
export async function GET(req: NextRequest) {
  const cfg = getSupabaseConfig();
  if (!cfg) {
    return Response.json({ configured: false, ratings: {} });
  }

  const raterId = normalizeRaterId(req.nextUrl.searchParams.get("raterId"));
  if (!raterId) {
    return Response.json({ error: "Missing or invalid raterId." }, { status: 400 });
  }

  try {
    const query = new URLSearchParams({
      select: "sample_key,sample_id,pack,modality,musicality,alignment,idiomaticity,verdict,flags,notes,updated_at",
      rater_id: `eq.${raterId}`,
      order: "updated_at.desc",
    });
    const resp = await fetch(`${cfg.url}/rest/v1/judge_ratings?${query.toString()}`, {
      method: "GET",
      headers: supabaseHeaders(cfg, raterId),
      cache: "no-store",
    });

    if (!resp.ok) {
      const text = await resp.text().catch(() => "");
      return Response.json(
        { error: `Supabase read failed (${resp.status}): ${text.slice(0, 200)}` },
        { status: 502 },
      );
    }

    const rows = (await resp.json()) as Array<{
      sample_key: string;
      sample_id: string;
      pack: string;
      modality: string;
      musicality: number;
      alignment: number;
      idiomaticity: number;
      verdict: string;
      flags: string[];
      notes: string;
      updated_at: string;
    }>;

    const ratings: Record<string, unknown> = {};
    for (const row of rows) {
      ratings[row.sample_key] = {
        sampleId: row.sample_id,
        pack: row.pack,
        modality: row.modality,
        musicality: row.musicality,
        alignment: row.alignment,
        idiomaticity: row.idiomaticity,
        verdict: row.verdict,
        flags: Array.isArray(row.flags) ? row.flags : [],
        notes: row.notes ?? "",
        updatedAt: row.updated_at,
      };
    }

    return Response.json({ configured: true, raterId, count: rows.length, ratings });
  } catch (err) {
    return Response.json(
      { error: err instanceof Error ? err.message : "Failed to reach Supabase." },
      { status: 502 },
    );
  }
}

/**
 * POST /api/judge/ratings
 * Upserts a single rating row for (rater_id, sample_key).
 */
export async function POST(req: NextRequest) {
  const cfg = getSupabaseConfig();
  if (!cfg) {
    return Response.json({ configured: false, saved: false });
  }

  let body: Record<string, unknown>;
  try {
    body = (await req.json()) as Record<string, unknown>;
  } catch {
    return Response.json({ error: "Invalid JSON body." }, { status: 400 });
  }

  const raterId = normalizeRaterId(body.raterId);
  const sampleKey = typeof body.sampleKey === "string" ? body.sampleKey.trim() : "";
  const rating = (body.rating && typeof body.rating === "object"
    ? body.rating
    : null) as Record<string, unknown> | null;

  if (!raterId || !sampleKey || sampleKey.length > 128 || !rating) {
    return Response.json({ error: "Missing raterId, sampleKey, or rating." }, { status: 400 });
  }

  const modality = typeof rating.modality === "string" ? rating.modality : "text";
  const verdict = typeof rating.verdict === "string" ? rating.verdict : "";
  if (!VALID_MODALITIES.has(modality) || !VALID_VERDICTS.has(verdict)) {
    return Response.json({ error: "Invalid modality or verdict." }, { status: 400 });
  }

  const clampScore = (v: unknown) => {
    const n = typeof v === "number" ? Math.round(v) : 0;
    return Math.max(0, Math.min(5, n));
  };

  const flags = Array.isArray(rating.flags)
    ? rating.flags.filter((f): f is string => typeof f === "string" && f.length <= 64).slice(0, 12)
    : [];

  const row = {
    rater_id: raterId,
    sample_key: sampleKey,
    sample_id: String(rating.sampleId ?? sampleKey).slice(0, 128),
    pack: String(rating.pack ?? "eval").slice(0, 32),
    modality,
    musicality: clampScore(rating.musicality),
    alignment: clampScore(rating.alignment),
    idiomaticity: clampScore(rating.idiomaticity),
    verdict,
    flags,
    notes: typeof rating.notes === "string" ? rating.notes.slice(0, 2000) : "",
    updated_at: new Date().toISOString(),
  };

  try {
    const resp = await fetch(
      `${cfg.url}/rest/v1/judge_ratings?on_conflict=rater_id,sample_key`,
      {
        method: "POST",
        headers: supabaseHeaders(cfg, raterId, {
          Prefer: "resolution=merge-duplicates,return=minimal",
        }),
        body: JSON.stringify([row]),
      },
    );

    if (!resp.ok) {
      const text = await resp.text().catch(() => "");
      return Response.json(
        { error: `Supabase upsert failed (${resp.status}): ${text.slice(0, 200)}` },
        { status: 502 },
      );
    }

    return Response.json({ configured: true, saved: true, updatedAt: row.updated_at });
  } catch (err) {
    return Response.json(
      { error: err instanceof Error ? err.message : "Failed to save to Supabase." },
      { status: 502 },
    );
  }
}

/**
 * DELETE /api/judge/ratings?raterId=rater-1&sampleKey=...
 * Deletes a single cleared rating for (rater_id, sample_key).
 */
export async function DELETE(req: NextRequest) {
  const cfg = getSupabaseConfig();
  if (!cfg) {
    return Response.json({ configured: false, deleted: false });
  }

  const raterId = normalizeRaterId(req.nextUrl.searchParams.get("raterId"));
  const sampleKey = req.nextUrl.searchParams.get("sampleKey")?.trim() ?? "";
  if (!raterId || !sampleKey) {
    return Response.json({ error: "Missing raterId or sampleKey." }, { status: 400 });
  }

  try {
    const query = new URLSearchParams({
      rater_id: `eq.${raterId}`,
      sample_key: `eq.${sampleKey}`,
    });
    const resp = await fetch(`${cfg.url}/rest/v1/judge_ratings?${query.toString()}`, {
      method: "DELETE",
      headers: supabaseHeaders(cfg, raterId),
    });
    if (!resp.ok) {
      const text = await resp.text().catch(() => "");
      return Response.json(
        { error: `Supabase delete failed (${resp.status}): ${text.slice(0, 200)}` },
        { status: 502 },
      );
    }
    return Response.json({ configured: true, deleted: true });
  } catch (err) {
    return Response.json(
      { error: err instanceof Error ? err.message : "Failed to delete from Supabase." },
      { status: 502 },
    );
  }
}
