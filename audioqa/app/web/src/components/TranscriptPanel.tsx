import { useQuery } from "@tanstack/react-query";
import { useVirtualizer } from "@tanstack/react-virtual";
import { Pause, Play, RotateCcw, X } from "lucide-react";
import { useEffect, useMemo, useRef } from "react";
import { api, type RecordingDetail } from "../api";
import { clock, indexAt, speakerColor, speakerName, turns } from "../format";
import { player, usePlayer } from "../player";
import { Speakers } from "./Speakers";
import { Waveform } from "./Waveform";

export interface TranscriptView {
  recordingId: string;
  time?: number;
  passage?: [number, number];
  quote?: [number, number];
}

interface Props {
  view: TranscriptView;
  onClose: () => void;
  onError: (e: unknown) => void;
}

const RATES = [0.75, 1, 1.25, 1.5, 2];
const SCROLL_PAUSE_MS = 6000;

export function TranscriptPanel({ view, onClose, onError }: Props) {
  const recording = useQuery({ queryKey: ["recording", view.recordingId], queryFn: () => api.recording(view.recordingId) });
  return (
    <aside className="transcript" aria-label="Transcript">
      <div className="transcript-head">
        <h2 className="name">{recording.data?.name ?? "Transcript"}</h2>
        <button className="icon-button" aria-label="Close the transcript" onClick={onClose}>
          <X className="icon" />
        </button>
      </div>
      {recording.isError && <p className="error">{recording.error.message}</p>}
      {recording.data && (
        <>
          <Speakers recording={recording.data} onError={onError} />
          <Lines recording={recording.data} view={view} />
          <PlayerBar recording={recording.data} />
        </>
      )}
    </aside>
  );
}

function Lines({ recording, view }: { recording: RecordingDetail; view: TranscriptView }) {
  const scroller = useRef<HTMLDivElement>(null);
  const userScrolled = useRef(0);
  const rows = useMemo(() => turns(recording.segments), [recording.segments]);
  const state = usePlayer();
  const active = state.recordingId === recording.id ? state.time : null;
  const activeRow = active === null ? -1 : indexAt(rows, active);
  // The virtual list keeps its own mutable state, which the React compiler rule cannot follow.
  // eslint-disable-next-line react-hooks/incompatible-library
  const list = useVirtualizer({
    count: rows.length,
    getScrollElement: () => scroller.current,
    estimateSize: () => 96,
    overscan: 8,
    getItemKey: (i) => rows[i]?.start ?? i,
  });

  useEffect(() => {
    if (view.time !== undefined) list.scrollToIndex(indexAt(rows, view.time), { align: "start" });
  }, [view, rows, list]);

  useEffect(() => {
    if (state.playing && activeRow >= 0 && Date.now() - userScrolled.current > SCROLL_PAUSE_MS)
      list.scrollToIndex(activeRow, { align: "auto" });
  }, [activeRow, state.playing, list]);

  const inside = (range: [number, number] | undefined, start: number) =>
    range !== undefined && start >= range[0] - 0.01 && start < range[1];

  return (
    <div
      ref={scroller}
      className="lines"
      tabIndex={0}
      role="region"
      aria-label="Transcript text"
      onWheel={() => (userScrolled.current = Date.now())}
      onTouchMove={() => (userScrolled.current = Date.now())}
    >
      <div style={{ height: list.getTotalSize(), position: "relative" }}>
        {list.getVirtualItems().map((item) => {
          const turn = rows[item.index];
          if (!turn) return null;
          return (
            <div
              key={item.key}
              ref={list.measureElement}
              data-index={item.index}
              className={inside(view.passage, turn.start) ? "turn passage" : "turn"}
              style={{ transform: `translateY(${item.start}px)` }}
            >
              <button
                className="time link"
                aria-label={`Play from ${clock(turn.start)}`}
                onClick={() => player.playFrom(recording.id, turn.start)}
              >
                {clock(turn.start)}
              </button>
              <div>
                <span className={`speaker speaker-${speakerColor(recording.speakers, turn.speaker)}`}>
                  {speakerName(recording.speakers, turn.speaker)}
                </span>
                <p className="spoken">
                  {turn.segments.map((s) => {
                    const now = active !== null && active >= s.start && active < s.end;
                    const quoted = inside(view.quote, s.start);
                    return <span key={s.start}>{now || quoted ? <mark className={now ? "now" : undefined}>{s.text}</mark> : s.text} </span>;
                  })}
                </p>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}

function PlayerBar({ recording }: { recording: RecordingDetail }) {
  const state = usePlayer();
  const mine = state.recordingId === recording.id;
  const time = mine ? state.time : 0;
  const playing = mine && state.playing;
  return (
    <div className="player">
      <button
        className="play"
        aria-label={playing ? "Pause the recording" : "Play the recording"}
        onClick={() => player.toggle(recording.id)}
      >
        {playing ? <Pause className="icon" /> : <Play className="icon" />}
      </button>
      <button className="icon-button" aria-label="Back 10 seconds" onClick={() => player.seek(recording.id, time - 10)}>
        <RotateCcw className="icon" />
      </button>
      <span className="meta time">{clock(time)}</span>
      <Waveform peaks={recording.peaks} duration={recording.duration_s} time={time} onSeek={(t) => player.seek(recording.id, t)} />
      <span className="meta time">{clock(recording.duration_s)}</span>
      <select aria-label="Speed" value={state.rate} onChange={(e) => player.setRate(Number(e.target.value))}>
        {RATES.map((r) => (
          <option key={r} value={r}>
            {r}×
          </option>
        ))}
      </select>
    </div>
  );
}
