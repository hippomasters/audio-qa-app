import type { Citation, RecordingDetail, Segment, Speaker } from "./api";
import { indexAt } from "./format";
import type { Piece } from "./player";
import { stem, wordsOf } from "./proof";

const BEFORE_S = 0.1;
const AFTER_S = 0.15;
const LOOK_BACK = 6;
const SAMPLE_S = 8;
const JOIN_GAP_S = 1.2;
const SHORT_S = 1;

export interface Clip {
  recordingId: string;
  first: number;
  last: number;
}

export function lineAt(segments: Segment[], time: number): number {
  const from = indexAt(segments, time + 0.02);
  for (let i = from; i >= Math.max(0, from - LOOK_BACK); i--) {
    const s = segments[i];
    if (s && time >= s.start - 0.02 && time <= s.end + AFTER_S) return i;
  }
  return -1;
}

export function wordAt(segment: Segment, time: number): number {
  return Math.max(
    0,
    wordsOf(segment).findLastIndex(([, start]) => start <= time),
  );
}

export function pieceOf(recordingId: string, segments: Segment[], first: number, last = first): Piece {
  const start = segments[first]?.start ?? 0;
  const end = Math.max(...segments.slice(first, last + 1).map((s) => s.end));
  return { recordingId, start: Math.max(0, start - BEFORE_S), end: end + AFTER_S };
}

export function clipOf(citation: Citation, segments: Segment[]): Clip {
  const from = citation.lines[0]?.start ?? citation.play_from;
  const to = citation.lines.at(-1)?.start ?? from;
  const first = indexAt(segments, from + 0.01);
  return { recordingId: citation.recording_id, first, last: Math.max(first, indexAt(segments, to + 0.01)) };
}

export function joinOverlaps(clips: Clip[]): Clip[] {
  return clips.reduce<Clip[]>((kept, clip) => {
    const touching = kept.filter((k) => k.recordingId === clip.recordingId && k.first <= clip.last && clip.first <= k.last);
    if (touching.length === 0) return [...kept, clip];
    const all = [...touching, clip];
    const whole = { ...clip, first: Math.min(...all.map((c) => c.first)), last: Math.max(...all.map((c) => c.last)) };
    return kept.flatMap((k) => (k === touching[0] ? [whole] : touching.includes(k) ? [] : [k]));
  }, []);
}

export function shares(recording: RecordingDetail): number[] {
  const seconds = recording.speakers.map((s) => recording.segments.reduce((sum, line) => sum + (line.speaker === s.id ? line.end - line.start : 0), 0));
  const total = seconds.reduce((a, b) => a + b, 0) || 1;
  return seconds.map((s) => s / total);
}

export function voiceSample(recording: RecordingDetail, speaker: Speaker): Piece[] {
  const lines = recording.segments.filter((s) => s.speaker === speaker.id);
  const longest = lines.reduce<Segment | null>((best, s) => (best && best.end - best.start >= s.end - s.start ? best : s), null);
  if (!longest) return [];
  return [{ recordingId: recording.id, start: longest.start, end: Math.min(longest.end, longest.start + SAMPLE_S) }];
}

export function partsOf(recording: RecordingDetail, speaker: Speaker): Piece[] {
  const mine = recording.segments.filter((s) => s.speaker === speaker.id);
  const long = mine.filter((s) => s.end - s.start >= SHORT_S);
  const pieces: Piece[] = [];
  for (const s of long.length > 0 ? long : mine) {
    const last = pieces.at(-1);
    if (last && s.start - last.end < JOIN_GAP_S) last.end = Math.max(last.end, s.end + BEFORE_S);
    else pieces.push({ recordingId: recording.id, start: s.start, end: s.end + BEFORE_S });
  }
  return pieces;
}

export const lengthOf = (pieces: Piece[]) => pieces.reduce((sum, p) => sum + p.end - p.start, 0);

export interface Mention {
  line: number;
  count: number;
}

export function mentions(segments: Segment[], word: string): Mention[] {
  const wanted = stem(word);
  return segments
    .map((s, line) => ({ line, count: wordsOf(s).filter(([text]) => stem(text) === wanted).length }))
    .filter((m) => m.count > 0);
}
