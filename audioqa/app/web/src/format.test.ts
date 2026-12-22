import { describe, expect, it } from "vitest";
import { bars, bytes, clock, indexAt, scopeLabel, speakerColor, speakerName, timeLeft, turns } from "./format";

const line = (speaker: string, start: number) => ({ speaker, start, end: start + 4, text: "x" });

describe("format", () => {
  it("shows times", () => {
    expect([0, 59.9, 652.09, 3661].map(clock)).toEqual(["0:00", "0:59", "10:52", "1:01:01"]);
    expect([0.4, 8.2, 61].map(timeLeft)).toEqual(["almost done", "9 s left", "2 min left"]);
  });

  it("shows sizes", () => {
    expect([4.29e9, 4e8].map(bytes)).toEqual(["4.3 GB", "400 MB"]);
  });

  it("names speakers", () => {
    const speakers = [
      { id: "a", name: null },
      { id: "b", name: "Sarah" },
    ];
    expect(speakerName(speakers, "a")).toBe("Speaker 1");
    expect(speakerName(speakers, "b")).toBe("Sarah");
    expect(speakerColor(speakers, "unknown")).toBe(0);
  });

  it("joins lines of one speaker and breaks long monologues", () => {
    const result = turns([line("a", 0), line("a", 5), line("b", 10), line("a", 15), line("a", 61)]);
    expect(result.map((t) => [t.speaker, t.segments.length])).toEqual([
      ["a", 2],
      ["b", 1],
      ["a", 1],
      ["a", 1],
    ]);
  });

  it("finds the line at a time", () => {
    const items = [line("a", 1), line("a", 5), line("a", 9)];
    expect([0, 1, 6, 99].map((t) => indexAt(items, t))).toEqual([0, 0, 1, 2]);
    expect(indexAt([], 3)).toBe(0);
  });

  it("reduces loudness values and keeps the loudest", () => {
    expect(bars([0, 1, 0.2, 0.3], 2)).toEqual([1, 0.3]);
    expect(bars([0.5], 10)).toEqual([0.5]);
  });

  it("describes the scope", () => {
    const names = new Map([
      ["a", "A.wav"],
      ["b", "B.wav"],
      ["c", "C.wav"],
    ]);
    expect(scopeLabel(["a"], names)).toBe("A.wav");
    expect(scopeLabel(["a", "b"], names)).toBe("2 recordings");
    expect(scopeLabel(["a", "b", "c"], names)).toBe("All recordings");
  });
});
