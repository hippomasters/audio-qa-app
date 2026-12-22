import type { Segment, Speaker } from "./api";

export function clock(seconds: number): string {
  const s = Math.max(0, Math.floor(seconds));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const two = (n: number) => String(n).padStart(2, "0");
  return h > 0 ? `${h}:${two(m)}:${two(s % 60)}` : `${m}:${two(s % 60)}`;
}

export function timeLeft(seconds: number): string {
  if (seconds < 1) return "almost done";
  if (seconds < 60) return `${Math.ceil(seconds)} s left`;
  return `${Math.ceil(seconds / 60)} min left`;
}

export function bytes(n: number): string {
  return n >= 1e9 ? `${(n / 1e9).toFixed(1)} GB` : `${Math.round(n / 1e6)} MB`;
}

export function speakerName(speakers: Speaker[], id: string): string {
  const index = speakers.findIndex((s) => s.id === id);
  return speakers[index]?.name ?? `Speaker ${index < 0 ? "?" : index + 1}`;
}

/** Colour number of a speaker: 0 to 3, then again from the start. */
export function speakerColor(speakers: Speaker[], id: string): number {
  return (
    Math.max(
      0,
      speakers.findIndex((s) => s.id === id),
    ) % 4
  );
}

export interface Turn {
  speaker: string;
  start: number;
  segments: Segment[];
}

const LONG_TURN_S = 45;

/** Join lines of one speaker into paragraphs. A long monologue gets a new paragraph about every 45 s. */
export function turns(segments: Segment[]): Turn[] {
  const out: Turn[] = [];
  for (const segment of segments) {
    const last = out.at(-1);
    if (last?.speaker === segment.speaker && segment.start - last.start < LONG_TURN_S) last.segments.push(segment);
    else out.push({ speaker: segment.speaker, start: segment.start, segments: [segment] });
  }
  return out;
}

/** Index of the last item that starts at or before `time`, or 0. */
export function indexAt(items: { start: number }[], time: number): number {
  let low = 0;
  let high = items.length - 1;
  while (low < high) {
    const middle = Math.ceil((low + high) / 2);
    if ((items[middle]?.start ?? Infinity) <= time) low = middle;
    else high = middle - 1;
  }
  return low;
}

/** Reduce the loudness values to `count` bars; each bar shows the loudest value of its part. */
export function bars(peaks: number[], count: number): number[] {
  if (peaks.length <= count) return peaks;
  return Array.from({ length: count }, (_, i) => {
    const from = Math.floor((i * peaks.length) / count);
    const to = Math.max(from + 1, Math.floor(((i + 1) * peaks.length) / count));
    return Math.max(...peaks.slice(from, to));
  });
}

export function scopeLabel(scope: string[], names: Map<string, string>): string {
  const [only] = scope;
  if (scope.length === 1 && only !== undefined) return names.get(only) ?? "1 recording";
  return scope.length === names.size ? "All recordings" : `${scope.length} recordings`;
}
