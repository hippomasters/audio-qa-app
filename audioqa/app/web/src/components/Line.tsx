import { memo } from "react";
import type { Segment } from "../api";
import { usePlayer } from "../player";
import { isContent, stem, wordsOf } from "../proof";
import { lineAt, wordAt } from "../spoken";

interface Props {
  recordingId: string;
  segments: Segment[];
  index: number;
  lit?: string;
}

export const Line = memo(function Line({ recordingId, segments, index, lit = "" }: Props) {
  const segment = segments[index];
  const now = usePlayer((s) =>
    segment && s.owner !== null && s.recordingId === recordingId && lineAt(segments, s.time) === index ? wordAt(segment, s.time) : -1,
  );
  if (!segment) return null;
  const keys = lit ? new Set(lit.split(" ")) : null;
  return (
    <span data-line={index}>
      {wordsOf(segment).map(([text], i) => {
        const marked = keys !== null && isContent(text) && keys.has(stem(text));
        const className = ["w", i === now && "on", marked && "hit"].filter(Boolean).join(" ");
        return (
          <span key={i}>
            <span className={className} data-word={i}>
              {text}
            </span>{" "}
          </span>
        );
      })}
    </span>
  );
});
