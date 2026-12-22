import { useQuery } from "@tanstack/react-query";
import { Pause, Play } from "lucide-react";
import { api, type Citation } from "../api";
import { clock, speakerColor, speakerName, turns } from "../format";
import { player, usePlayer } from "../player";
import type { TranscriptView } from "./TranscriptPanel";
import { Waveform } from "./Waveform";

export function Evidence({ citation: c, first, onShow }: { citation: Citation; first: boolean; onShow: (view: TranscriptView) => void }) {
  const recording = useQuery({ queryKey: ["recording", c.recording_id], queryFn: () => api.recording(c.recording_id) });
  const state = usePlayer();
  const detail = recording.data;
  const until = c.lines.at(-1)?.end ?? c.passage_end;
  const here = state.recordingId === c.recording_id && state.time >= c.play_from - 0.5 && state.time <= Math.max(until, c.passage_end);
  const playing = here && state.playing;

  return (
    <section className="evidence" aria-label={`Source at ${clock(c.play_from)}`}>
      <div className="row">
        <button
          className="play"
          aria-label={playing ? "Pause" : `Play from ${clock(c.play_from)}`}
          onClick={() => (here ? player.toggle(c.recording_id) : player.playFrom(c.recording_id, c.play_from))}
        >
          {playing ? <Pause className="icon" /> : <Play className="icon" />}
        </button>
        <span className="meta time">
          {clock(c.play_from)}
          {detail && ` in ${detail.name}`}
        </span>
        <span className="spacer" />
        <button
          className="link"
          onClick={() =>
            onShow({
              recordingId: c.recording_id,
              time: c.play_from,
              passage: [c.passage_start, c.passage_end],
              quote: [c.play_from, until],
            })
          }
        >
          Show in transcript
        </button>
      </div>
      {detail &&
        turns(c.lines).map((t) => (
          <div key={t.start} className="quote">
            <span className={`speaker speaker-${speakerColor(detail.speakers, t.speaker)}`}>{speakerName(detail.speakers, t.speaker)}</span>
            <blockquote className="spoken">{t.segments.map((s) => s.text).join(" ")}</blockquote>
          </div>
        ))}
      {detail && (first || here) && (
        <Waveform
          peaks={detail.peaks}
          duration={detail.duration_s}
          time={state.recordingId === c.recording_id ? state.time : c.play_from}
          onSeek={(time) => player.seek(c.recording_id, time)}
        />
      )}
      {state.error && state.recordingId === c.recording_id && <p className="error">The audio of this recording could not be played.</p>}
    </section>
  );
}
