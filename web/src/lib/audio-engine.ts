import type { StemTrack } from "./types";

class StudioAudioEngine {
  private ctx: AudioContext | null = null;
  private filter: BiquadFilterNode | null = null;

  private ensure(lpfHz = 2000) {
    if (typeof window === "undefined") return null;
    if (!this.ctx) {
      const AC =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext: typeof AudioContext })
          .webkitAudioContext;
      this.ctx = new AC();
      this.filter = this.ctx.createBiquadFilter();
      this.filter.type = "lowpass";
      this.filter.frequency.value = lpfHz;
      this.filter.connect(this.ctx.destination);
    }
    if (this.ctx.state === "suspended") {
      void this.ctx.resume();
    }
    if (this.filter) {
      this.filter.frequency.setTargetAtTime(lpfHz, this.ctx.currentTime, 0.04);
    }
    return this.ctx;
  }

  public setFilter(lpfHz: number) {
    if (this.ctx && this.filter) {
      this.filter.frequency.setTargetAtTime(lpfHz, this.ctx.currentTime, 0.04);
    }
  }

  private midiToFreq(m: number) {
    return 440 * Math.pow(2, (m - 69) / 12);
  }

  public triggerStep(
    stems: StemTrack[],
    step: number,
    opts: { bpm: number; lpf: number; room: number; transpose?: number; muted?: boolean },
  ) {
    if (opts.muted) return;
    const ctx = this.ensure(opts.lpf);
    if (!ctx || !this.filter) return;

    const anySolo = stems.some((s) => s.solo);
    const now = ctx.currentTime;
    const stepDur = (60 / opts.bpm) * 0.5;
    const transpose = opts.transpose ?? 0;

    for (const stem of stems) {
      const active = anySolo ? stem.solo : !stem.muted;
      if (!active) continue;
      const note = stem.notes[step % stem.notes.length];
      if (!note) continue;

      const gain = ctx.createGain();
      const vol = Math.max(0.001, stem.gain * (stem.isDrum ? 0.2 : 0.13));
      gain.gain.setValueAtTime(0.001, now);

      const osc = ctx.createOscillator();
      if (stem.isDrum) {
        osc.type = note > 40 ? "triangle" : "sine";
        osc.frequency.setValueAtTime(note > 40 ? 240 : 122, now);
        osc.frequency.exponentialRampToValueAtTime(note > 40 ? 74 : 38, now + 0.09);
        gain.gain.linearRampToValueAtTime(vol, now + 0.005);
        gain.gain.exponentialRampToValueAtTime(0.0008, now + 0.14);
        osc.connect(gain);
        gain.connect(this.filter);
        osc.start(now);
        osc.stop(now + 0.15);
      } else {
        osc.type = stem.waveType;
        osc.frequency.setValueAtTime(this.midiToFreq(note + transpose), now);
        const atk = stem.waveType === "sawtooth" ? 0.08 : 0.014;
        const rel = stepDur * (1.2 + opts.room);
        gain.gain.linearRampToValueAtTime(vol, now + atk);
        gain.gain.exponentialRampToValueAtTime(0.0008, now + rel);
        osc.connect(gain);
        gain.connect(this.filter);
        osc.start(now);
        osc.stop(now + rel + 0.02);
      }
    }
  }

  public playPadNote(midi: number) {
    const ctx = this.ensure(3400);
    if (!ctx || !this.filter) return;
    const now = ctx.currentTime;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = "triangle";
    osc.frequency.setValueAtTime(this.midiToFreq(midi), now);
    gain.gain.setValueAtTime(0.001, now);
    gain.gain.linearRampToValueAtTime(0.15, now + 0.012);
    gain.gain.exponentialRampToValueAtTime(0.0008, now + 0.78);
    osc.connect(gain);
    gain.connect(this.filter);
    osc.start(now);
    osc.stop(now + 0.8);
  }
}

export const audioEngine = new StudioAudioEngine();
