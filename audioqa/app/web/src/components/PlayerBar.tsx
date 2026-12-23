import { Pause, Play } from "lucide-react";
import type { RecordingDetail } from "../api";
import { clock } from "../format";
import { player, usePlayer } from "../player";
import { RATES } from "./Settings";
import { Waveform } from "./Waveform";

const TICKS_PER_S = 4;

export function PlayerBar({ recording }: { recording: RecordingDetail }) {
  const { id, duration_s, peaks } = recording;
  const time = usePlayer((s) => (s.recordingId === id ? Math.round(s.time * TICKS_PER_S) / TICKS_PER_S : 0));
  const playing = usePlayer((s) => s.playing && s.recordingId === id);
  const rate = usePlayer((s) => s.rate);
  const failed = usePlayer((s) => s.failed === id);

  function toggle() {
    if (playing || (player.snapshot().recordingId === id && player.snapshot().owner !== null)) player.pauseOrResume();
    else player.play(`transcript ${id}`, [{ recordingId: id, start: time >= duration_s - 0.5 ? 0 : time, end: Infinity }]);
  }

  return (
    <div className="player">
      <button className="face plain" aria-label={playing ? "Pause the recording" : "Play the recording"} onClick={toggle}>
        {playing ? <Pause className="icon solid" /> : <Play className="icon solid" />}
      </button>
      <span className="meta time">{clock(time)}</span>
      <Waveform peaks={peaks} duration={duration_s} time={time} onSeek={(t) => player.seek(id, t)} />
      <span className="meta time">{clock(duration_s)}</span>
      <select aria-label="Speed" value={rate} onChange={(e) => player.setRate(Number(e.target.value))}>
        {RATES.map((r) => (
          <option key={r} value={r}>
            {r}×
          </option>
        ))}
      </select>
      {failed && <p className="error">The audio of this recording could not be played.</p>}
    </div>
  );
}
