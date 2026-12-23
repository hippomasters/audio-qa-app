import { Play, Square } from "lucide-react";
import { useState } from "react";
import type { NewNote, RecordingDetail } from "../api";
import { clock, speakerColor, speakerName } from "../format";
import { player, usePlayer } from "../player";
import { type Clip, pieceOf } from "../spoken";
import { Line } from "./Line";

interface Props {
  id: string;
  number: number;
  clip: Clip;
  recording: RecordingDetail;
  showName: boolean;
  lit: string;
  onKeep: (note: NewNote) => void;
  onShow: (recordingId: string, time: number) => void;
}

interface Group {
  speaker: string;
  first: number;
  last: number;
  context: boolean;
}

const STEP = 2;

function groupsOf({ segments }: RecordingDetail, clip: Clip, before: number, after: number): Group[] {
  const groups: Group[] = [];
  const end = Math.min(segments.length - 1, clip.last + after);
  for (let i = Math.max(0, clip.first - before); i <= end; i++) {
    const speaker = segments[i]?.speaker ?? "";
    const context = i < clip.first || i > clip.last;
    const last = groups.at(-1);
    if (last?.speaker === speaker && last.context === context) last.last = i;
    else groups.push({ speaker, first: i, last: i, context });
  }
  return groups;
}

export function Quote({ id, number, clip, recording, showName, lit, onKeep, onShow }: Props) {
  const [before, setBefore] = useState(0);
  const [after, setAfter] = useState(0);
  const { segments } = recording;
  const start = segments[clip.first];

  function keep() {
    const piece = pieceOf(recording.id, segments, clip.first, clip.last);
    onKeep({
      question: null,
      speaker: start?.speaker ?? null,
      text: segments
        .slice(clip.first, clip.last + 1)
        .map((s) => s.text)
        .join(" "),
      clips: [{ recording_id: recording.id, start: piece.start, end: piece.end }],
    });
  }

  return (
    <section className="quote" data-clip={number} data-recording={recording.id} aria-label={`Source at ${clock(start?.start ?? 0)}`}>
      {groupsOf(recording, clip, before, after).map((g) => (
        <QuoteTurn key={g.first} owner={`quote ${id} ${number} ${g.first}`} group={g} recording={recording} lit={g.context ? "" : lit} />
      ))}
      <div className="quote-more">
        {showName && <span className="meta name">{recording.name}</span>}
        {clip.first - before > 0 && <button onClick={() => setBefore(before + STEP)}>What came before</button>}
        {clip.last + after < segments.length - 1 && <button onClick={() => setAfter(after + STEP)}>What came next</button>}
        <button onClick={keep}>Keep</button>
        <button onClick={() => onShow(recording.id, start?.start ?? 0)}>Show in transcript</button>
      </div>
    </section>
  );
}

function QuoteTurn({ owner, group, recording, lit }: { owner: string; group: Group; recording: RecordingDetail; lit: string }) {
  const { segments, speakers } = recording;
  const piece = pieceOf(recording.id, segments, group.first, group.last);
  const live = usePlayer((s) => s.playing && s.recordingId === recording.id && s.time >= piece.start && s.time < piece.end);
  const start = segments[group.first]?.start ?? 0;
  const name = speakerName(speakers, group.speaker);
  const lines = Array.from({ length: group.last - group.first + 1 }, (_, i) => group.first + i);
  return (
    <div className={`turn color-${speakerColor(speakers, group.speaker)}${group.context ? " context" : ""}`}>
      <button
        className={live ? "face live" : "face"}
        aria-label={live ? "Stop" : `Play ${name} at ${clock(start)}`}
        onClick={() => (live ? player.stop() : player.play(owner, [piece]))}
      >
        {live ? <Square className="icon solid" /> : <Play className="icon solid" />}
      </button>
      <div className="bubble">
        <b className="speaker">
          {name} <time>{clock(start)}</time>
        </b>
        <blockquote>
          {lines.map((i) => (
            <Line key={i} recordingId={recording.id} segments={segments} index={i} lit={lit} />
          ))}
        </blockquote>
      </div>
    </div>
  );
}
