"use client";

import { useEffect, useRef } from "react";

interface MusicalAmbientBackdropProps {
  active?: boolean;
}

interface FloatingGlyph {
  x: number;
  y: number;
  vy: number;
  vx: number;
  size: number;
  alpha: number;
  phase: number;
  kind: "beam" | "eighth" | "ring" | "pulse";
  color: string;
}

/**
 * Low-opacity analog-hardware musical backdrop:
 * - Subtle warm musical staff curves
 * - Breathing harmonic tape waves in warm bone, brass, vermilion & VU green
 * - Soft bottom horizon VU-meter ghost bars
 * - Slowly drifting minimalist note glyphs & acoustic ripples
 */
export function MusicalAmbientBackdrop({
  active = false,
}: MusicalAmbientBackdropProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const activeRef = useRef(active);

  useEffect(() => {
    activeRef.current = active;
  }, [active]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    let width = window.innerWidth;
    let height = window.innerHeight;
    let dpr = Math.min(window.devicePixelRatio || 1, 2);

    const resize = () => {
      width = window.innerWidth;
      height = window.innerHeight;
      dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(height * dpr);
      canvas.style.width = `${width}px`;
      canvas.style.height = `${height}px`;
    };
    resize();
    window.addEventListener("resize", resize);

    // Warm tactile hardware colors (bone, brass, vermilion, VU green, brushed steel)
    const palette = [
      "212, 154, 58",  // analog brass
      "240, 237, 230", // warm bone
      "224, 90, 43",   // signal vermilion
      "95, 168, 118",  // VU green
      "110, 156, 179", // steel blue
    ];

    const glyphs: FloatingGlyph[] = Array.from({ length: 20 }, (_, i) => ({
      x: ((i * 193) % 1000) / 1000,
      y: ((i * 317) % 1000) / 1000,
      vy: 0.0075 + (i % 5) * 0.0028,
      vx: ((i % 3) - 1) * 0.0035,
      size: 11 + (i % 4) * 3.5,
      alpha: 0.075 + (i % 4) * 0.025,
      phase: i * 0.9,
      kind: (["beam", "eighth", "ring", "pulse"] as const)[i % 4],
      color: palette[i % palette.length],
    }));

    const drawNote = (
      x: number,
      y: number,
      size: number,
      kind: FloatingGlyph["kind"],
      rgb: string,
      alpha: number,
      t: number,
      phase: number,
    ) => {
      ctx.save();
      ctx.translate(x, y);
      ctx.strokeStyle = `rgba(${rgb}, ${alpha})`;
      ctx.fillStyle = `rgba(${rgb}, ${alpha * 0.85})`;
      ctx.lineWidth = 1.25;
      ctx.lineCap = "round";

      if (kind === "eighth") {
        ctx.beginPath();
        ctx.ellipse(0, 0, size * 0.34, size * 0.24, -0.35, 0, Math.PI * 2);
        ctx.fill();
        ctx.beginPath();
        ctx.moveTo(size * 0.28, -size * 0.06);
        ctx.lineTo(size * 0.28, -size * 1.25);
        ctx.quadraticCurveTo(size * 0.85, -size * 1.0, size * 0.72, -size * 0.55);
        ctx.stroke();
      } else if (kind === "beam") {
        ctx.beginPath();
        ctx.ellipse(-size * 0.38, 0, size * 0.28, size * 0.2, -0.35, 0, Math.PI * 2);
        ctx.ellipse(size * 0.42, -size * 0.16, size * 0.28, size * 0.2, -0.35, 0, Math.PI * 2);
        ctx.fill();
        ctx.beginPath();
        ctx.moveTo(-size * 0.14, -size * 0.05);
        ctx.lineTo(-size * 0.14, -size * 1.1);
        ctx.lineTo(size * 0.66, -size * 1.26);
        ctx.lineTo(size * 0.66, -size * 0.2);
        ctx.stroke();
      } else if (kind === "ring") {
        const r = size * (0.9 + ((t * 0.32 + phase) % 1.4));
        const fade = Math.max(0, 1 - ((t * 0.32 + phase) % 1.4) / 1.4);
        ctx.strokeStyle = `rgba(${rgb}, ${alpha * fade * 1.3})`;
        ctx.beginPath();
        ctx.arc(0, 0, r, 0, Math.PI * 2);
        ctx.stroke();
      } else {
        for (let b = -1; b <= 1; b++) {
          const bh = size * (0.35 + 0.55 * Math.abs(Math.sin(t * 2.1 + phase + b)));
          ctx.fillRect(b * 4.5 - 1.2, -bh / 2, 2.4, bh);
        }
      }
      ctx.restore();
    };

    let rafId = 0;
    let t = 0;
    let last = performance.now();

    const frame = (now: number) => {
      const dt = Math.min(0.05, (now - last) / 1000);
      last = now;
      const boost = activeRef.current ? 1.8 : 1.0;
      t += dt * boost;

      ctx.save();
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, width, height);

      // 1. Subtle curved 5-line musical staff ribbons
      const staffBaseY = height * 0.44;
      ctx.lineWidth = 1;
      for (let line = 0; line < 5; line++) {
        ctx.beginPath();
        ctx.strokeStyle = `rgba(240, 237, 230, ${0.036 + (line === 2 ? 0.012 : 0)})`;
        const yOff = staffBaseY + (line - 2) * 14;
        for (let x = 0; x <= width; x += 36) {
          const y =
            yOff +
            Math.sin(x * 0.0028 + t * 0.36 + line * 0.16) * 18 +
            Math.cos(x * 0.0014 - t * 0.2) * 9;
          if (x === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.stroke();
      }

      // 2. Three layered warm analog tape soundwaves
      const waves = [
        { y: height * 0.28, amp: 22, freq: 0.004, speed: 0.52, rgb: "212, 154, 58", alpha: 0.11 },
        { y: height * 0.57, amp: 28, freq: 0.0032, speed: -0.4, rgb: "240, 237, 230", alpha: 0.075 },
        { y: height * 0.74, amp: 19, freq: 0.005, speed: 0.62, rgb: "224, 90, 43", alpha: 0.095 },
      ];

      for (const wv of waves) {
        ctx.beginPath();
        ctx.strokeStyle = `rgba(${wv.rgb}, ${activeRef.current ? wv.alpha * 1.45 : wv.alpha})`;
        ctx.lineWidth = 1.4;
        const amp = wv.amp * (activeRef.current ? 1.35 : 1);
        for (let x = 0; x <= width; x += 18) {
          const env = Math.sin((x / width) * Math.PI);
          const y =
            wv.y +
            Math.sin(x * wv.freq + t * wv.speed) * amp * env +
            Math.sin(x * wv.freq * 2.1 - t * wv.speed * 1.3) * (amp * 0.35) * env;
          if (x === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.stroke();
      }

      // 3. Soft horizon VU-meter ghost bars
      const barCount = Math.min(64, Math.max(28, Math.floor(width / 26)));
      const gap = width / barCount;
      for (let i = 0; i < barCount; i++) {
        const norm = Math.sin((i / barCount) * Math.PI);
        const hVal =
          (0.2 +
            0.8 *
              Math.abs(
                Math.sin(t * 1.1 + i * 0.34) * Math.cos(t * 0.62 - i * 0.19),
              )) *
          (activeRef.current ? 68 : 42) *
          (0.35 + 0.65 * norm);
        const rgb = i % 5 === 0 ? "224, 90, 43" : i % 2 === 0 ? "212, 154, 58" : "240, 237, 230";
        ctx.fillStyle = `rgba(${rgb}, ${activeRef.current ? 0.095 : 0.055})`;
        ctx.fillRect(i * gap + gap * 0.3, height - hVal, Math.max(2, gap * 0.32), hVal);
      }

      // 4. Drifting musical glyphs & acoustic rings
      for (const g of glyphs) {
        g.y -= g.vy * dt * boost;
        g.x += g.vx * dt;
        if (g.y < -0.06) {
          g.y = 1.06;
          g.x = (g.x + 0.37) % 1;
        }
        if (g.x < -0.04) g.x = 1.04;
        if (g.x > 1.04) g.x = -0.04;

        const px = g.x * width + Math.sin(t * 0.7 + g.phase) * 14;
        const py = g.y * height;
        drawNote(px, py, g.size, g.kind, g.color, g.alpha * (activeRef.current ? 1.35 : 1), t, g.phase);
      }

      ctx.restore();
      rafId = requestAnimationFrame(frame);
    };

    rafId = requestAnimationFrame(frame);
    return () => {
      cancelAnimationFrame(rafId);
      window.removeEventListener("resize", resize);
    };
  }, []);

  return (
    <canvas
      ref={canvasRef}
      aria-hidden="true"
      className="pointer-events-none fixed inset-0 z-0 opacity-95"
    />
  );
}
