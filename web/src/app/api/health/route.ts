import { existsSync } from "node:fs";
import path from "node:path";
import { NextResponse } from "next/server";

export const runtime = "nodejs";

export async function GET() {
  const mockForced = process.env.TUNEVLM_MOCK_MODE === "true";
  const hasModal = Boolean(
    process.env.TUNEVLM_MODAL_URL &&
      process.env.TUNEVLM_MODAL_KEY &&
      process.env.TUNEVLM_MODAL_SECRET,
  );
  const live = !mockForced && hasModal;
  const repoRoot = path.resolve(process.cwd(), "..");
  const hasLocalVerifier =
    existsSync(path.join(repoRoot, "verifier", "runtime.mjs")) &&
    existsSync(path.join(repoRoot, "verifier", "render.mjs"));
  const localRender = hasLocalVerifier || live;

  return NextResponse.json(
    {
      status: "ok",
      mode: live ? "live-modal" : "mock-studio",
      localRender,
      engine: "vllm-w4a16-gptq-suffix-gemma4-12b",
      model: "tensorfiend/tunevlm-gemma4-12b",
    },
    { headers: { "Cache-Control": "no-store" } },
  );
}
