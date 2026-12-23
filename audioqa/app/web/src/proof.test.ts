import { describe, expect, it } from "vitest";
import type { Segment } from "./api";
import { explain, isContent, type Said, stem, wordsOf } from "./proof";

const line = (start: number, text: string, speaker = "a"): Segment => ({ speaker, start, end: start + text.split(" ").length, text });
const said = (parts: ReturnType<typeof explain>) => parts.filter((p): p is Said => p.kind === "said");

describe("proof", () => {
  it("compares words without endings and signs", () => {
    expect(["changing", "Changed,", "'plastic'", "team's"].map(stem)).toEqual(["chang", "chang", "plastic", "team"]);
    expect(["the", "budget", "a", "बैठक"].map(isContent)).toEqual([false, true, false, true]);
  });

  it("keeps the answer text complete", () => {
    const answer = "They changed it to plastic,\n\nand a solid unit  saved money.";
    const parts = explain("Why?", answer, [[line(10, "changing it to plastic and a solid unit")]]);
    expect(parts.map((p) => p.text).join("")).toBe(answer);
  });

  it("marks words of the quotes, and words that only the app uses", () => {
    const parts = explain("How did the team save money?", "The team saved money with a plastic device.", [[line(10, "we made it plastic")]]);
    expect(said(parts).map((p) => p.text)).toEqual(["plastic"]);
    expect(parts.filter((p) => p.kind === "own").map((p) => p.text)).toEqual(["device."]);
  });

  it("points to the quote with the most matching words", () => {
    const clips = [[line(0, "the display costs a lot"), line(6, "the display is nice")], [line(100, "no point in these meetings without the display")]];
    const [first] = said(explain("Why?", "no point in the meetings without it", clips));
    expect(first?.clip).toBe(1);
    expect(first?.start).toBeGreaterThan(100);
    expect(first?.end).toBeLessThan(109);
  });

  it("splits a phrase when the words come from different places", () => {
    const parts = explain("What?", "yellow rubber case", [[line(0, "yellow buttons"), line(5, "nothing here"), line(10, "nothing there"), line(20, "rubber case")]]);
    expect(said(parts).map((p) => p.text)).toEqual(["yellow", "rubber case"]);
  });

  it("gives times to words when the transcript has none", () => {
    expect(wordsOf({ speaker: "a", start: 10, end: 12, text: "one two" })).toEqual([
      ["one", 10, 11],
      ["two", 11, 12],
    ]);
    expect(wordsOf({ speaker: "a", start: 0, end: 1, text: "x", words: [["x", 0.2, 0.4]] })).toEqual([["x", 0.2, 0.4]]);
  });

  it("works without quotes", () => {
    expect(explain("What?", "Nothing.", []).map((p) => p.text).join("")).toBe("Nothing.");
    expect(explain("What?", "", [])).toEqual([]);
  });
});
