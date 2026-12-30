/**
 * Client-side media preparation for Gemma 4 12B multimodal inference.
 * Keeps payloads small (<500 KB) and eliminates server-side FFmpeg overhead.
 */

export async function encodeImageFileBase64(
  file: File,
  maxSidePx = 1024,
  quality = 0.86,
): Promise<string> {
  const url = URL.createObjectURL(file);
  try {
    const img = await new Promise<HTMLImageElement>((resolve, reject) => {
      const el = new Image();
      el.onload = () => resolve(el);
      el.onerror = () => reject(new Error("Could not decode image file."));
      el.src = url;
    });
    const scale = Math.min(1, maxSidePx / Math.max(img.width, img.height));
    const w = Math.max(1, Math.round(img.width * scale));
    const h = Math.max(1, Math.round(img.height * scale));
    const canvas = document.createElement("canvas");
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d");
    if (!ctx) throw new Error("Canvas unavailable.");
    ctx.drawImage(img, 0, 0, w, h);
    const dataUrl = canvas.toDataURL("image/jpeg", quality);
    return dataUrl.split(",")[1] ?? "";
  } finally {
    URL.revokeObjectURL(url);
  }
}

export interface PreparedVideo {
  durationSec: number;
  framesBase64: string[];
  sceneCutsSec: number[];
}

export async function prepareVideoClientSide(
  file: File,
  maxFrames = 24,
  maxSidePx = 512,
): Promise<PreparedVideo> {
  const url = URL.createObjectURL(file);
  const video = document.createElement("video");
  video.muted = true;
  video.playsInline = true;
  video.preload = "auto";
  video.src = url;

  try {
    await new Promise<void>((resolve, reject) => {
      video.onloadedmetadata = () => resolve();
      video.onerror = () => reject(new Error("Could not read video metadata."));
    });

    const durationSec = Math.max(1, Math.min(40, video.duration || 15));
    const frameCount = Math.min(maxFrames, Math.max(4, Math.round(durationSec)));
    const scale = Math.min(
      1,
      maxSidePx / Math.max(video.videoWidth || 640, video.videoHeight || 360),
    );
    const w = Math.max(1, Math.round((video.videoWidth || 640) * scale));
    const h = Math.max(1, Math.round((video.videoHeight || 360) * scale));

    const canvas = document.createElement("canvas");
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) throw new Error("Canvas unavailable.");

    const framesBase64: string[] = [];
    const sceneCutsSec: number[] = [];
    let prevLuma: Uint8ClampedArray | null = null;

    for (let i = 0; i < frameCount; i++) {
      const t = (i / frameCount) * durationSec;
      await new Promise<void>((resolve) => {
        const onSeek = () => {
          video.removeEventListener("seeked", onSeek);
          resolve();
        };
        video.addEventListener("seeked", onSeek);
        video.currentTime = Math.min(durationSec - 0.05, t);
      });
      ctx.drawImage(video, 0, 0, w, h);
      const dataUrl = canvas.toDataURL("image/jpeg", 0.8);
      framesBase64.push(dataUrl.split(",")[1] ?? "");

      // Lightweight client-side shot-change detector (mean absolute luma diff)
      const imgData = ctx.getImageData(0, 0, w, h).data;
      const sampleLen = Math.floor(imgData.length / 16);
      const luma = new Uint8ClampedArray(sampleLen);
      for (let p = 0; p < sampleLen; p++) {
        const o = p * 16;
        luma[p] = (imgData[o] * 3 + imgData[o + 1] * 6 + imgData[o + 2]) / 10;
      }
      if (prevLuma && t > 0.6 && t < durationSec - 0.6) {
        let diff = 0;
        for (let p = 0; p < sampleLen; p++) diff += Math.abs(luma[p] - prevLuma[p]);
        const meanDiff = diff / Math.max(1, sampleLen);
        const lastCut = sceneCutsSec[sceneCutsSec.length - 1] ?? -10;
        if (meanDiff > 28 && t - lastCut >= 1.2 && sceneCutsSec.length < 8) {
          sceneCutsSec.push(Number(t.toFixed(1)));
        }
      }
      prevLuma = luma;
    }

    return {
      durationSec: Number(durationSec.toFixed(1)),
      framesBase64,
      sceneCutsSec,
    };
  } finally {
    URL.revokeObjectURL(url);
  }
}
