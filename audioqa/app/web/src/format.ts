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

const COLORS = 8;

export function speakerColor(speakers: Speaker[], id: string): number {
  return (
    Math.max(
      0,
      speakers.findIndex((s) => s.id === id),
    ) % COLORS
  );
}

export interface Turn {
  speaker: string;
  start: number;
  first: number;
  segments: Segment[];
}

const LONG_TURN_S = 45;

export function turns(segments: Segment[]): Turn[] {
  const out: Turn[] = [];
  for (const [first, segment] of segments.entries()) {
    const last = out.at(-1);
    if (last?.speaker === segment.speaker && segment.start - last.start < LONG_TURN_S) last.segments.push(segment);
    else out.push({ speaker: segment.speaker, start: segment.start, first, segments: [segment] });
  }
  return out;
}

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

export function initials(name: string): string {
  return name
    .split(/\s+/)
    .map((word) => word[0] ?? "")
    .join("")
    .slice(0, 2)
    .toUpperCase();
}
