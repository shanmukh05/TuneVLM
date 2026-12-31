import starterDemos from "@/data/starter-demos.json";
import demoStemsData from "@/data/demo-stems.json";
import { withBasePath } from "./config";
import { parseStrudelCode } from "./strudel-parse";
import type { Modality, MusicFact, SceneCut, StemTrack, StudioSession } from "./types";

const DEMO_STEM_PALETTE: Array<{ color: string; tint: string }> = [
  { color: "#d49a3a", tint: "rgba(212, 154, 58, 0.08)" },
  { color: "#e05a2b", tint: "rgba(224, 90, 43, 0.08)" },
  { color: "#5fa876", tint: "rgba(95, 168, 118, 0.08)" },
  { color: "#6e9cb3", tint: "rgba(110, 156, 179, 0.08)" },
  { color: "#c7b99b", tint: "rgba(199, 185, 155, 0.08)" },
];

interface PreRenderedDemoStems {
  bpm: number;
  cycles: number;
  durationSec: number;
  mix: { audioUrl: string; peaks: number[] };
  stems: Array<{
    id: string;
    name: string;
    sound: string;
    isDrum: boolean;
    audioUrl: string | null;
    peaks: number[];
  }>;
}

const DEMO_STEMS = demoStemsData as Record<Modality, PreRenderedDemoStems>;

function buildPreRenderedStems(mode: Modality, fallback: StemTrack[]): {
  stems: StemTrack[];
  audioUrl?: string;
  mixPeaks?: number[];
  cycles?: number;
  durationSec?: number;
  bpm?: number;
} {
  const pre = DEMO_STEMS[mode];
  if (!pre) return { stems: fallback };
  return {
    bpm: pre.bpm,
    cycles: pre.cycles,
    durationSec: pre.durationSec,
    audioUrl: withBasePath(pre.mix.audioUrl),
    mixPeaks: pre.mix.peaks,
    stems: pre.stems.map((st, idx) => {
      const pal = DEMO_STEM_PALETTE[idx % DEMO_STEM_PALETTE.length];
      return {
        id: st.id,
        name: st.name,
        sound: st.sound,
        color: pal.color,
        tint: pal.tint,
        gain: 0.8,
        muted: false,
        solo: false,
        notes: [60, 0, 64, 0, 67, 0, 64, 0, 60, 0, 64, 0, 67, 0, 72, 0],
        waveType: "triangle" as OscillatorType,
        density: 0.7,
        isDrum: st.isDrum,
        audioUrl: st.audioUrl ? withBasePath(st.audioUrl) : undefined,
        peaks: st.peaks,
      };
    }),
  };
}

export const MUSIC_FACTS: MusicFact[] = [
  {
    category: "Jazz & Piano",
    copy: "Nina Simone began singing in an Atlantic City bar to pay for classical piano lessons.",
    source: "https://nmaahc.si.edu/nina-simone",
    paper: "rgba(224, 90, 43, 0.11)",
    mark: "#e87e58",
    image: withBasePath("/facts/nina-simone.jpg"),
  },
  {
    category: "Space & Recordings",
    copy: "Chuck Berry’s “Johnny B. Goode” is the only rock ’n’ roll song on the golden records aboard both Voyager spacecraft.",
    source: "https://science.nasa.gov/resource/chuck-berry-and-carl-sagan/",
    paper: "rgba(212, 154, 58, 0.11)",
    mark: "#e0ad52",
    image: withBasePath("/facts/voyager-record.jpg"),
  },
  {
    category: "Acoustic Invention",
    copy: "In Trinidad and Tobago, musicians turned discarded oil drums into steelpans that could play melodies.",
    source: "https://www.nalis.gov.tt/resources/tt-content-guide/steelband/",
    paper: "rgba(95, 168, 118, 0.11)",
    mark: "#7bc292",
    image: withBasePath("/facts/steelpan.jpg"),
  },
  {
    category: "Electronic Instruments",
    copy: "You play a theremin without touching it. One hand controls pitch, and the other controls volume.",
    source:
      "https://api.moogmusic.com/sites/default/files/2018-09/Etherwave_Plus_Manual_Full.pdf",
    paper: "rgba(110, 156, 179, 0.11)",
    mark: "#88b5cc",
    image: withBasePath("/facts/theremin.jpg"),
  },
  {
    category: "Live Performance",
    copy: "At Woodstock in 1969, Ravi Shankar played sitar in the rain during a set that lasted more than 40 minutes.",
    source: "https://www.woodstock.com/lineup/ravi-shankar/",
    paper: "rgba(199, 185, 155, 0.10)",
    mark: "#d6c8aa",
    image: withBasePath("/facts/ravi-shankar.jpg"),
  },
  {
    category: "Global Fusion",
    copy: "Shakti’s This Moment, a fusion album with Zakir Hussain on tabla, won Best Global Music Album at the 2024 Grammys.",
    source: "https://www.grammy.com/artists/zakir-hussain/3379/",
    paper: "rgba(212, 154, 58, 0.12)",
    mark: "#e0ad52",
    image: withBasePath("/facts/zakir-tabla.jpg"),
  },
  {
    category: "Soul & Recording",
    copy: "Aretha Franklin and her sisters added the “sock it to me” refrain to her 1967 recording of Otis Redding’s “Respect.”",
    source: "https://blogs.loc.gov/loc/2018/08/aretha-franklin-and-respect/",
    paper: "rgba(224, 90, 43, 0.11)",
    mark: "#e87e58",
    image: withBasePath("/facts/aretha-franklin.jpg"),
  },
  {
    category: "Audio History",
    copy: "Thomas Edison tested his 1877 tinfoil phonograph by recording himself reciting “Mary Had a Little Lamb.”",
    source: "https://www.nps.gov/edis/learn/photosmultimedia/eng-extra-2.htm",
    paper: "rgba(199, 185, 155, 0.11)",
    mark: "#d6c8aa",
    image: withBasePath("/facts/tinfoil-phonograph.jpg"),
  },
  {
    category: "Pop History",
    copy: "ABBA won Eurovision for Sweden in 1974 with “Waterloo,” just three years after groups were first allowed to compete.",
    source: "https://www.eurovision.com/eurovision-song-contest/brighton-1974/",
    paper: "rgba(184, 121, 168, 0.12)",
    mark: "#d195c3",
    image: withBasePath("/facts/abba-waterloo.jpg"),
  },
  {
    category: "Songwriting",
    copy: "Dolly Parton wrote “I Will Always Love You” to say goodbye to Porter Wagoner when she left his show.",
    source: "https://www.dollyparton.com/news/dolly-leaves-porter-wagoner-show",
    paper: "rgba(224, 90, 43, 0.11)",
    mark: "#e87e58",
    image: withBasePath("/facts/dolly-parton.jpg"),
  },
  {
    category: "Cultural Heritage",
    copy: "Reggae grew out of Kingston’s ska and rocksteady scenes. UNESCO added Jamaica’s reggae tradition to its cultural heritage list in 2018.",
    source: "https://ich.unesco.org/en/decisions/13.COM/10.B.18",
    paper: "rgba(95, 168, 118, 0.11)",
    mark: "#7bc292",
    image: withBasePath("/facts/jamaica-reggae.jpg"),
  },
  {
    category: "Live Performance",
    copy: "The Beatles played their final live performance on the roof of their London headquarters in January 1969.",
    source: "https://www.thebeatles.com/celebrating-beatles-rooftop-performance",
    paper: "rgba(212, 154, 58, 0.11)",
    mark: "#e0ad52",
    image: withBasePath("/facts/beatles-rooftop.jpg"),
  },
  {
    category: "Global Charts",
    copy: "Kyu Sakamoto’s Japanese-language song “Sukiyaki” reached No. 1 on the Billboard Hot 100 in 1963.",
    source:
      "https://www.worldradiohistory.com/Archive-All-Music/Billboard/60s/1963/Billboard%201963-06-22.pdf",
    paper: "rgba(110, 156, 179, 0.11)",
    mark: "#88b5cc",
    image: withBasePath("/facts/kyu-sakamoto.jpg"),
  },
  {
    category: "Bossa Nova",
    copy: "João Gilberto’s guitar on the 1958 recording of “Chega de Saudade” helped introduce the sound of bossa nova.",
    source:
      "https://exposicoesvirtuais.an.gov.br/index.php/galerias/10-exposicoes/98-capitais-da-bossa-nova.html",
    paper: "rgba(95, 168, 118, 0.11)",
    mark: "#7bc292",
    image: withBasePath("/facts/joao-gilberto.jpg"),
  },
  {
    category: "Classical Prodigy",
    copy: "Clara Schumann was still a teenager when she wrote her Piano Concerto in A minor.",
    source:
      "https://www.loc.gov/static/programs/national-recording-preservation-board/documents/SchumannPianoTrios.pdf",
    paper: "rgba(199, 185, 155, 0.11)",
    mark: "#d6c8aa",
    image: withBasePath("/facts/clara-schumann.jpg"),
  },
  {
    category: "Music Theory",
    copy: "The Nāṭyaśāstra, an early Indian treatise on performance, groups instruments into strings, winds, drums and solid percussion such as cymbals.",
    source: "https://ebooks.inflibnet.ac.in/engp11/chapter/natya-sastra/",
    paper: "rgba(212, 154, 58, 0.11)",
    mark: "#e0ad52",
    image: withBasePath("/facts/natyasastra.jpg"),
  },
  {
    category: "Gramophone Era",
    copy: "Gauhar Jaan made some of India’s earliest commercial gramophone recordings in 1902, signing off with “My name is Gauhar Jaan!”",
    source:
      "https://artsandculture.google.com/story/pioneering-musicians-women-superstars-of-the-early-gramophone-era-archive-of-indian-music/bQUhgLc4Ow4A8A",
    paper: "rgba(224, 90, 43, 0.11)",
    mark: "#e87e58",
    image: withBasePath("/facts/gauhar-jaan.jpg"),
  },
  {
    category: "Carnatic Music",
    copy: "In 1966, Carnatic singer M. S. Subbulakshmi gave a recital in the United Nations General Assembly Hall in New York.",
    source: "https://digitallibrary.in.one.un.org/TempPdfFiles/2518_1.pdf",
    paper: "rgba(110, 156, 179, 0.11)",
    mark: "#88b5cc",
    image: withBasePath("/facts/ms-subbulakshmi.jpg"),
  },
  {
    category: "Film Music",
    copy: "“Naatu Naatu,” the Telugu dance number from RRR, won the 2023 Oscar for Best Original Song.",
    source: "https://www.oscars.org/oscars/ceremonies/2023",
    paper: "rgba(212, 154, 58, 0.12)",
    mark: "#e0ad52",
    image: withBasePath("/facts/naatu-naatu.jpg"),
  },
  {
    category: "Music Treatise",
    copy: "In the 13th century, Śārṅgadeva’s Saṅgītaratnākara brought earlier music theory and regional traditions together at the Yādava court of Devagiri.",
    source:
      "https://pustakalaya-org.github.io/vol09_sangita_natya/chapter02_natyashastra.html#29-commentators-and-later-reception",
    paper: "rgba(95, 168, 118, 0.11)",
    mark: "#7bc292",
    image: withBasePath("/facts/sangitaratnakara.jpg"),
  },
  {
    category: "Festival History",
    copy: "In 2023, Diljit Dosanjh brought Punjabi music to Coachella with a set that included “G.O.A.T.”",
    source: "https://www.youtube.com/watch?v=o0QGw1LZpxM",
    paper: "rgba(224, 90, 43, 0.11)",
    mark: "#e87e58",
    image: withBasePath("/facts/diljit-coachella.jpg"),
  },
  {
    category: "World Fusion",
    copy: "Chandrika Tandon, Wouter Kellerman and Eru Matsumoto won a 2025 Grammy for Triveni, an album that pairs Vedic chants with flute and cello.",
    source: "https://chandrikatandon.com/triveni/",
    paper: "rgba(184, 121, 168, 0.11)",
    mark: "#d195c3",
    image: withBasePath("/facts/triveni-grammy.jpg"),
  },
  {
    category: "Modal Jazz",
    copy: "Miles Davis handed his band brief modal sketches only hours before recording Kind of Blue in 1959, capturing most tracks on the very first complete take.",
    source: "https://www.loc.gov/programs/national-recording-preservation-board/recording-registry/complete-national-recording-registry-listing/",
    paper: "rgba(110, 156, 179, 0.12)",
    mark: "#88b5cc",
    image: withBasePath("/facts/kind-of-blue.jpg"),
  },
  {
    category: "Synthesizer History",
    copy: "Wendy Carlos’s 1968 album Switched-On Bach was recorded note by note on a monophonic Moog modular synthesizer, winning three Grammys.",
    source: "https://www.loc.gov/programs/national-recording-preservation-board/recording-registry/complete-national-recording-registry-listing/",
    paper: "rgba(212, 154, 58, 0.12)",
    mark: "#e0ad52",
    image: withBasePath("/facts/moog-synth.jpg"),
  },
];

interface RawAuditItem {
  id: string;
  sampleId: string;
  modality: string;
  durationSec: number | null;
  prompt: string;
  imageUrl?: string | null;
  videoUrl?: string | null;
  audioUrl?: string | null;
  sceneCuts?: Array<number | { cut_sec?: number; cut_type?: string }>;
  thinking?: string;
  strudelCode?: string;
}

const STARTER_DEMOS = starterDemos as Record<Modality, RawAuditItem>;

function cleanPrompt(raw: string): string {
  return raw.replace(/^<(?:video|image)>\s*/i, "").trim();
}

function parseCuts(rawCuts?: RawAuditItem["sceneCuts"]): SceneCut[] {
  if (!Array.isArray(rawCuts)) return [];
  return rawCuts
    .map((c, idx) => {
      const t = typeof c === "number" ? c : Number(c?.cut_sec);
      if (!Number.isFinite(t)) return null;
      return {
        t: Number(t.toFixed(1)),
        label: `Cut ${idx + 1}`,
        cue: `Hard cut at ${t.toFixed(1)}s`,
      };
    })
    .filter((x): x is SceneCut => x !== null);
}

const VIDEO_SAMPLE = STARTER_DEMOS.video;
const IMAGE_SAMPLE = STARTER_DEMOS.image;
const TEXT_SAMPLE = STARTER_DEMOS.text;

export const HOMEPAGE_SHOWCASE = {
  video: {
    title: "Night City Drive",
    badge: `${(VIDEO_SAMPLE?.durationSec ?? 21.1).toFixed(1)}s · ${parseCuts(VIDEO_SAMPLE?.sceneCuts).length} cuts`,
    promptPreview:
      "Nighttime POV drive down an illuminated city avenue — scored as a kinetic 170 BPM liquid drum & bass track synced to 4 hard cuts.",
    meta: "170 BPM · Warm Pad · Rhodes · 909 Break",
    videoUrl: VIDEO_SAMPLE?.videoUrl ? withBasePath(VIDEO_SAMPLE.videoUrl) : undefined,
  },
  image: {
    title: "Baggage Claim Candid",
    badge: "117 BPM · Unguided",
    promptPreview:
      "Create a Strudel soundtrack for this image. Grounded from scene mood into an upbeat indie-rock groove with electric bass & guitar.",
    meta: "117 BPM · Bass · Guitar · Drums",
    imageUrl: IMAGE_SAMPLE?.imageUrl ? withBasePath(IMAGE_SAMPLE.imageUrl) : undefined,
  },
  text: {
    title: "E-Lydian Orchestral Cue",
    badge: "114 BPM · 12 bars",
    promptPreview:
      cleanPrompt(TEXT_SAMPLE?.prompt || "").slice(0, 148) + "…",
    meta: "114 BPM · Spiccato · Violin · Timpani",
    codeSnippet: (TEXT_SAMPLE?.strudelCode || "")
      .split("\n")
      .slice(0, 7)
      .join("\n"),
  },
};

export function createInitialSessions(): Record<Modality, StudioSession> {
  const vidCode = VIDEO_SAMPLE?.strudelCode ?? `setcpm(66 / 4)\n$: note("c3 g3 c4 e4").s("gm_piano").gain(0.8)`;
  const vidParsed = parseStrudelCode(vidCode);
  const vidCuts = parseCuts(VIDEO_SAMPLE?.sceneCuts);
  const vidPre = buildPreRenderedStems("video", vidParsed.stems);

  const imgCode = IMAGE_SAMPLE?.strudelCode ?? `setcpm(117 / 4)\n$: note("c2 c2 g2 a2").s("gm_electric_bass_finger").gain(0.8)`;
  const imgParsed = parseStrudelCode(imgCode);
  const imgPre = buildPreRenderedStems("image", imgParsed.stems);

  const txtCode = TEXT_SAMPLE?.strudelCode ?? `setcpm(114 / 4)\n$: note("e4 fs4 gs4 b4").s("gm_string_ensemble_1").gain(0.75)`;
  const txtParsed = parseStrudelCode(txtCode);
  const txtPre = buildPreRenderedStems("text", txtParsed.stems);

  return {
    video: {
      id: "video",
      title: "Night City Drive",
      fileName: "2b_px_2108628.mp4",
      videoUrl: VIDEO_SAMPLE?.videoUrl ? withBasePath(VIDEO_SAMPLE.videoUrl) : undefined,
      brief: cleanPrompt(
        VIDEO_SAMPLE?.prompt ||
          "21.1s nighttime city drive clip with 4 hard cuts. Score this silent video clip in Strudel.",
      ),
      duration: vidPre.durationSec ?? VIDEO_SAMPLE?.durationSec ?? 21.1,
      bpm: vidPre.bpm ?? vidParsed.bpm ?? 170,
      key: "Eb minor",
      lpf: vidParsed.lpf ?? 2200,
      room: vidParsed.room ?? 0.4,
      cuts: vidCuts,
      sections: [
        { name: "Pickup & Roll", bars: "Pickup + Bar 1", startPct: 0, endPct: 12, desc: "Pad shimmer & 909 snare roll into first cut" },
        { name: "Liquid DnB Drop", bars: "Bars 2–9", startPct: 12, endPct: 65, desc: "Crash impact · Full 909 break, bassline & Rhodes" },
        { name: "Highway Surge", bars: "Bars 10–13", startPct: 65, endPct: 92, desc: "Second crash lift · Tighter hats & syncopated chords" },
        { name: "Outro Release", bars: "Bars 14–15", startPct: 92, endPct: 100, desc: "Open-hat release & bass tail fade" },
      ],
      remixChips: [
        "Swap electric piano for glassy atmospheric pads",
        "Add a deeper Reese sub-bass on the 6.9s cut",
        "Make the 909 hi-hats busier with 16th ghost hits",
        "Drop drums briefly before the 7.8s cut for tension",
      ],
      takes: [
        {
          id: "v1",
          label: "v1",
          request: cleanPrompt(VIDEO_SAMPLE?.prompt || "Score this silent video in Strudel."),
          thought: VIDEO_SAMPLE?.thinking || "",
          stems: vidPre.stems,
          code: vidCode,
          audioUrl: vidPre.audioUrl ?? (VIDEO_SAMPLE?.audioUrl ? withBasePath(VIDEO_SAMPLE.audioUrl) : undefined),
          mixPeaks: vidPre.mixPeaks,
          cycles: vidPre.cycles,
          bpm: vidPre.bpm,
          durationSec: vidPre.durationSec,
        },
      ],
    },

    image: {
      id: "image",
      title: "Baggage Claim Candid",
      fileName: "2a_coco_candid_5689_i0.jpg",
      imageUrl: IMAGE_SAMPLE?.imageUrl ? withBasePath(IMAGE_SAMPLE.imageUrl) : undefined,
      brief: cleanPrompt(
        IMAGE_SAMPLE?.prompt || "Create a Strudel soundtrack for this image.",
      ),
      duration: imgPre.durationSec ?? IMAGE_SAMPLE?.durationSec ?? 25.6,
      bpm: imgPre.bpm ?? imgParsed.bpm ?? 117,
      key: "C major",
      lpf: imgParsed.lpf ?? 2400,
      room: imgParsed.room ?? 0.35,
      sections: [
        { name: "C Major Groove", bars: "Pickup + Bars 1–3", startPct: 0, endPct: 22.4, desc: "Upbeat acoustic strum, finger bass & LinnDrum pocket" },
        { name: "F Major Lift", bars: "Bars 4–7", startPct: 22.4, endPct: 46.3, desc: "Harmonic shift to IV with clean guitar fills" },
        { name: "G Major Drive", bars: "Bars 8–11", startPct: 46.3, endPct: 70.1, desc: "Dominant push with warm string pad swell" },
        { name: "Resolution", bars: "Bars 12–16", startPct: 70.1, endPct: 100, desc: "Return to tonic C major & crisp cadence" },
      ],
      remixChips: [
        "Add a shimmering glockenspiel melody on top",
        "Make the drums tighter with crisp hi-hat offbeats",
        "Shift to a warmer lo-fi electric piano mix",
        "Drop out the percussion for a 4-bar breakdown",
      ],
      takes: [
        {
          id: "v1",
          label: "v1",
          request: cleanPrompt(IMAGE_SAMPLE?.prompt || "Create a Strudel soundtrack for this image."),
          thought: IMAGE_SAMPLE?.thinking || "",
          stems: imgPre.stems,
          code: imgCode,
          audioUrl: imgPre.audioUrl ?? (IMAGE_SAMPLE?.audioUrl ? withBasePath(IMAGE_SAMPLE.audioUrl) : undefined),
          mixPeaks: imgPre.mixPeaks,
          cycles: imgPre.cycles,
          bpm: imgPre.bpm,
          durationSec: imgPre.durationSec,
        },
      ],
    },

    text: {
      id: "text",
      title: "E-Lydian Orchestral Cue",
      brief: cleanPrompt(
        TEXT_SAMPLE?.prompt ||
          "Write a dramatic 12-bar orchestral cue at 114 BPM in E major/Lydian.",
      ),
      tags: ["114 BPM", "E Major / Lydian", "Spiccato Strings", "Timpani Impact"],
      duration: txtPre.durationSec ?? TEXT_SAMPLE?.durationSec ?? 23.6,
      bpm: txtPre.bpm ?? txtParsed.bpm ?? 114,
      key: "E Lydian",
      lpf: txtParsed.lpf ?? 2800,
      room: txtParsed.room ?? 0.45,
      sections: [
        { name: "Ostinato Intro", bars: "Bars 1–4", startPct: 0, endPct: 33, desc: "16th-note spiccato strings + cello pulse" },
        { name: "Violin Theme", bars: "Bars 5–8", startPct: 33, endPct: 66, desc: "Soaring violin line with Bb modal tension" },
        { name: "Timpani Build", bars: "Bar 9", startPct: 66, endPct: 78, desc: "8-stroke crescendo roll + reverse cymbal" },
        { name: "Downbeat Impact", bars: "Bars 10–12", startPct: 78, endPct: 100, desc: "Orchestra hit + crash decay to silence" },
      ],
      remixChips: [
        "Add French horn swells underneath the violin melody",
        "Double the spiccato string urgency in bars 5–8",
        "Make the bar 10 impact heavier with low brass",
        "Slow tempo to 96 BPM for darker cinematic tension",
      ],
      takes: [
        {
          id: "v1",
          label: "v1",
          request: cleanPrompt(TEXT_SAMPLE?.prompt || ""),
          thought: TEXT_SAMPLE?.thinking || "",
          stems: txtPre.stems,
          code: txtCode,
          audioUrl: txtPre.audioUrl ?? (TEXT_SAMPLE?.audioUrl ? withBasePath(TEXT_SAMPLE.audioUrl) : undefined),
          mixPeaks: txtPre.mixPeaks,
          cycles: txtPre.cycles,
          bpm: txtPre.bpm,
          durationSec: txtPre.durationSec,
        },
      ],
    },
  };
}
