import { describe, expect, it } from "vitest";
import type { RecordingDetail, Segment } from "./api";
import { clipOf, joinOverlaps, lineAt, mentions, partsOf, pieceOf, shares, voiceSample, wordAt } from "./spoken";

const line = (speaker: string, start: number, end: number, text = "one two three"): Segment => ({ speaker, start, end, text });
const segments = [line("a", 0, 4), line("a", 4.2, 5), line("b", 4.8, 9, "The LCD display"), line("a", 20, 32, "an LCD, and LCDs")];
const recording: RecordingDetail = {
  id: "r",
  name: "R",
  duration_s: 40,
  created_at: 0,
  warning: null,
  peaks: [],
  suggestions: [],
  speakers: [
    { id: "a", name: null },
    { id: "b", name: null },
  ],
  segments,
};

describe("spoken", () => {
  it("finds the line and word at a time, and the newer line when two overlap", () => {
    expect([1, 4.5, 4.9, 15, 25].map((t) => lineAt(segments, t))).toEqual([0, 1, 2, -1, 3]);
    expect(wordAt(line("a", 0, 3), 1.5)).toBe(1);
  });

  it("keeps the earlier long line while a short one inside it has ended", () => {
    expect(lineAt([line("a", 0, 10), line("b", 2, 3)], 6)).toBe(0);
  });

  it("finds the lines of a citation", () => {
    const citation = { recording_id: "r", play_from: 4.2, passage_start: 0, passage_end: 30, lines: segments.slice(1, 3) };
    expect(clipOf(citation, segments)).toEqual({ recordingId: "r", first: 1, last: 2 });
    expect(pieceOf("r", segments, 1, 2)).toEqual({ recordingId: "r", start: 4.1000000000000005, end: 9.15 });
    expect(pieceOf("r", segments, 0).start).toBe(0);
  });

  it("joins quotes that share lines and keeps the others apart", () => {
    const clip = (first: number, last: number, recordingId = "r") => ({ recordingId, first, last });
    expect(joinOverlaps([clip(5, 6), clip(6, 8), clip(1, 2), clip(5, 6, "s")])).toEqual([clip(5, 8), clip(1, 2), clip(5, 6, "s")]);
    expect(joinOverlaps([clip(1, 2), clip(9, 9), clip(4, 5), clip(2, 4)])).toEqual([clip(1, 5), clip(9, 9)]);
    expect(joinOverlaps([clip(1, 2), clip(3, 4), clip(1, 2)])).toEqual([clip(1, 2), clip(3, 4)]);
  });

  it("measures how much each person speaks", () => {
    const [a = 0, b = 0] = shares(recording);
    expect(a + b).toBeCloseTo(1);
    expect(a).toBeGreaterThan(b);
  });

  it("collects the sound of one person", () => {
    expect(voiceSample(recording, { id: "a", name: null })).toEqual([{ recordingId: "r", start: 20, end: 28 }]);
    expect(voiceSample(recording, { id: "x", name: null })).toEqual([]);
    expect(partsOf(recording, { id: "a", name: null }).map((p) => p.start)).toEqual([0, 20]);
  });

  it("counts a word in every form", () => {
    expect(mentions(segments, "lcd")).toEqual([
      { line: 2, count: 1 },
      { line: 3, count: 2 },
    ]);
  });
});
