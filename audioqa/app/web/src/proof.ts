import type { Segment, TimedWord } from "./api";

export interface Said {
  kind: "said";
  text: string;
  clip: number;
  line: number;
  keys: string[];
  start: number;
  end: number;
}

export type Part = Said | { kind: "own"; text: string } | { kind: "plain"; text: string };

interface Spot {
  clip: number;
  line: number;
  position: number;
  key: string;
  start: number;
  end: number;
}

const COMMON = new Set(
  (
    "a an and are as at be been but by did do does for from had has have he her his how i if in into is it its just like not of on or " +
    "our she so than that the their them then there they this to too up us was we were what when where which who why will with would " +
    "yes you your um uh oh okay yeah mm well very all any can could really even though got get back because"
  ).split(" "),
);
const LINES_PER_CLIP = 100_000;
const LONGEST_GAP = 2;
const SHORTEST_STEM = 3;
const BEFORE_S = 0.15;
const AFTER_S = 0.2;

export function plainWord(text: string): string {
  return text
    .toLowerCase()
    .replace(/[^\p{L}\p{N}€']/gu, "")
    .replace(/^'+|'+$/g, "")
    .replace(/'s$/, "");
}

export function stem(text: string): string {
  const word = plainWord(text);
  const short = word.replace(/(ing|ed|es|s|e)$/, "");
  return short.length >= SHORTEST_STEM ? short : word;
}

export function isContent(text: string): boolean {
  const word = plainWord(text);
  return word.length > 2 && !COMMON.has(word);
}

export function wordsOf(segment: Segment): TimedWord[] {
  const timed = segment.words?.filter(([text]) => text.trim());
  if (timed?.length) return timed;
  const words = segment.text.split(/\s+/).filter(Boolean);
  const step = (segment.end - segment.start) / Math.max(1, words.length);
  return words.map((text, i) => [text, segment.start + i * step, segment.start + (i + 1) * step]);
}

function findSpots(clips: Segment[][]): Map<string, Spot[]> {
  const spots = new Map<string, Spot[]>();
  clips.forEach((segments, clip) =>
    segments.forEach((segment, line) => {
      for (const [text, start, end] of wordsOf(segment)) {
        if (!isContent(text)) continue;
        const key = stem(text);
        const spot = { clip, line, position: clip * LINES_PER_CLIP + line, key, start, end };
        const known = spots.get(key);
        if (known) known.push(spot);
        else spots.set(key, [spot]);
      }
    }),
  );
  return spots;
}

const distinct = (spots: Spot[], field: "key" | "position") => new Set(spots.map((s) => s[field])).size;

function bestSource(spots: Spot[], positions: Set<number>): Spot[] {
  const byClip = new Map<number, Spot[]>();
  for (const spot of spots) byClip.set(spot.clip, [...(byClip.get(spot.clip) ?? []), spot]);
  const [best = []] = [...byClip.values()].sort((a, b) => distinct(b, "key") - distinct(a, "key") || b.length - a.length);
  const near = best.filter((s) => positions.has(s.position));
  return near.length ? near : best;
}

export function explain(question: string, answer: string, clips: Segment[][]): Part[] {
  const spots = findSpots(clips);
  const asked = new Set(question.split(/\s+/).filter(isContent).map(stem));
  const parts: Part[] = [];
  let run = "";
  let gap = "";
  let gapWords = 0;
  let keys = new Set<string>();
  let positions: Set<number> | null = null;

  const plain = (text: string) => {
    if (!text) return;
    const last = parts.at(-1);
    if (last?.kind === "plain") last.text += text;
    else parts.push({ kind: "plain", text });
  };
  const flush = () => {
    const text = run.trimEnd();
    if (text) {
      const used = bestSource(
        [...keys].flatMap((k) => spots.get(k) ?? []),
        positions ?? new Set(),
      );
      const [first] = used;
      if (first)
        parts.push({
          kind: "said",
          text,
          clip: first.clip,
          line: first.line,
          keys: [...keys],
          start: Math.max(0, Math.min(...used.map((s) => s.start)) - BEFORE_S),
          end: Math.max(...used.map((s) => s.end)) + AFTER_S,
        });
      plain(run.slice(text.length));
    }
    plain(gap);
    run = gap = "";
    gapWords = 0;
    keys = new Set();
    positions = null;
  };

  for (const token of answer.match(/\S+\s*/g) ?? []) {
    const key = stem(token);
    const found = isContent(token) ? spots.get(key) : undefined;
    if (found) {
      const here = new Set(found.map((s) => s.position));
      const shared: Set<number> = new Set([...(positions ?? [])].filter((p) => here.has(p) || here.has(p + 1)));
      if (positions && shared.size === 0) flush();
      positions = shared.size > 0 ? shared : here;
      run += gap + token;
      gap = "";
      gapWords = 0;
      keys.add(key);
      if (/[.,;]\s*$/.test(token)) flush();
    } else if (!isContent(token) && run && gapWords < LONGEST_GAP) {
      gap += token;
      gapWords += 1;
    } else {
      flush();
      const text = token.trimEnd();
      if (isContent(token) && !asked.has(key)) {
        parts.push({ kind: "own", text });
        plain(token.slice(text.length));
      } else plain(token);
    }
  }
  flush();
  return parts;
}
