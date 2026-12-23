import { useQueryClient } from "@tanstack/react-query";
import { useEffect, useState } from "react";
import { clipUrl, type NewNote, type RecordingDetail } from "../api";
import type { Piece } from "../player";
import { wordsOf } from "../proof";
import { PlayButton } from "./PlayButton";

interface Cut {
  piece: Piece;
  speaker: string | null;
  text: string;
  x: number;
  y: number;
}

const BEFORE_S = 0.05;
const AFTER_S = 0.1;
const EDGE_PX = 200;
const TOP_PX = 64;

const numberOf = (element: Element, name: string) => Number(element.closest(`[data-${name}]`)?.getAttribute(`data-${name}`) ?? -1);

export function ClipCutter({ onKeep }: { onKeep: (note: NewNote) => void }) {
  const client = useQueryClient();
  const [cut, setCut] = useState<Cut | null>(null);

  useEffect(() => {
    function read(): Cut | null {
      const selection = window.getSelection();
      if (!selection || selection.isCollapsed || selection.rangeCount === 0) return null;
      const range = selection.getRangeAt(0);
      const root = range.commonAncestorContainer;
      const box = (root instanceof Element ? root : root.parentElement)?.closest("[data-recording]");
      const id = box?.getAttribute("data-recording");
      const detail = id ? client.getQueryData<RecordingDetail>(["recording", id]) : undefined;
      if (!box || !detail) return null;
      const words = [...box.querySelectorAll(".w")].filter((w) => selection.containsNode(w, true)).flatMap((w) => {
        const segment = detail.segments[numberOf(w, "line")];
        const word = segment && wordsOf(segment)[numberOf(w, "word")];
        return segment && word ? [{ speaker: segment.speaker, text: word[0], start: word[1], end: word[2] }] : [];
      });
      const [first] = words;
      if (!first) return null;
      const at = range.getBoundingClientRect();
      return {
        piece: {
          recordingId: detail.id,
          start: Math.max(0, Math.min(...words.map((w) => w.start)) - BEFORE_S),
          end: Math.max(...words.map((w) => w.end)) + AFTER_S,
        },
        speaker: first.speaker,
        text: words.map((w) => w.text).join(" "),
        x: Math.max(EDGE_PX, Math.min(window.innerWidth - EDGE_PX, at.left + at.width / 2)),
        y: Math.max(TOP_PX, at.top),
      };
    }
    const show = () => setTimeout(() => setCut(read()));
    const hide = () => {
      if (window.getSelection()?.isCollapsed) setCut(null);
    };
    document.addEventListener("pointerup", show);
    document.addEventListener("keyup", show);
    document.addEventListener("selectionchange", hide);
    return () => {
      document.removeEventListener("pointerup", show);
      document.removeEventListener("keyup", show);
      document.removeEventListener("selectionchange", hide);
    };
  }, [client]);

  if (!cut) return null;
  const { recordingId, start, end } = cut.piece;
  return (
    <div className="cutter" role="toolbar" aria-label="Selected words" style={{ left: cut.x, top: cut.y }} onMouseDown={(e) => e.preventDefault()}>
      <PlayButton owner={`cut ${start} ${end}`} className="" pieces={() => [cut.piece]}>
        {(end - start).toFixed(1)} s
      </PlayButton>
      <button
        onClick={() => {
          onKeep({ question: null, speaker: cut.speaker, text: cut.text, clips: [{ recording_id: recordingId, start, end }] });
          window.getSelection()?.removeAllRanges();
        }}
      >
        Keep this clip
      </button>
      <a href={clipUrl(recordingId, start, end)} download>
        Save the sound
      </a>
    </div>
  );
}
