export type Modality = "video" | "image" | "text";

export type EditorView = "mixer" | "split" | "code";

export type ThinkingMode = "deep" | "fast";

export interface StemTrack {
  id: string;
  name: string;
  sound: string;
  color: string;
  tint: string;
  gain: number;
  muted: boolean;
  solo: boolean;
  notes: number[];
  waveType: OscillatorType;
  density: number;
  isDrum?: boolean;
  audioUrl?: string;
  peaks?: number[];
}

export interface TakeVersion {
  id: string;
  label: string;
  request: string;
  thought: string;
  stems: StemTrack[];
  code: string;
  finishReason?: string;
  audioUrl?: string;
  mixPeaks?: number[];
  cycles?: number;
  bpm?: number;
  durationSec?: number;
  ttftMs?: number;
  totalMs?: number;
  decodeTokPerSec?: number;
  outputTokens?: number;
  live?: boolean;
}

export interface SceneCut {
  t: number;
  label: string;
  cue: string;
}

export interface VideoShot {
  start: number;
  end: number;
  name: string;
  palette: [string, string, string];
}

export interface PaletteAnchor {
  swatch: string;
  visual: string;
  voice: string;
  stemId: string;
}

export interface ArrangementSection {
  name: string;
  bars: string;
  startPct: number;
  endPct: number;
  desc: string;
}

export interface StudioSession {
  id: Modality;
  title: string;
  fileName?: string;
  videoUrl?: string;
  imageUrl?: string;
  brief: string;
  tags?: string[];
  duration: number;
  bpm: number;
  key: string;
  lpf: number;
  room: number;
  cuts?: SceneCut[];
  shots?: VideoShot[];
  palette?: PaletteAnchor[];
  sections?: ArrangementSection[];
  remixChips: string[];
  takes: TakeVersion[];
}

export interface MusicFact {
  category: string;
  copy: string;
  source: string;
  paper: string;
  mark: string;
  image: string;
}

export interface PendingAttachment {
  type: "image" | "video";
  name: string;
  url: string;
  imageBase64?: string;
  framesBase64?: string[];
  sceneCuts?: number[];
  durationSec?: number;
}

export interface ComposeRequestPayload {
  modality: Modality;
  prompt: string;
  thinkingMode: ThinkingMode;
  imageBase64?: string;
  videoFramesBase64?: string[];
  videoDurationSec?: number;
  sceneCutsSec?: number[];
  history?: Array<{ prompt: string; code: string }>;
}

export interface ComposeStreamEvent {
  type: "stage" | "thought" | "code" | "done" | "error";
  step?: number;
  label?: string;
  delta?: string;
  thinking?: string;
  code?: string;
  finishReason?: string;
  ttftMs?: number;
  totalMs?: number;
  decodeTokPerSec?: number;
  outputTokens?: number;
  speculative?: string;
  mock?: boolean;
  error?: string;
}
