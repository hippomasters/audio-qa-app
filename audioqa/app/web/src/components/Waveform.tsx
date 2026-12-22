import type { KeyboardEvent, MouseEvent } from "react";
import { bars, clock } from "../format";

interface Props {
  peaks: number[];
  duration: number;
  time: number;
  onSeek: (time: number) => void;
}

const COUNT = 200;
const STEP_S = 5;

export function Waveform({ peaks, duration, time, onSeek }: Props) {
  const values = bars(peaks, COUNT);
  const played = (time / duration) * values.length;

  function onClick(e: MouseEvent<HTMLDivElement>) {
    const box = e.currentTarget.getBoundingClientRect();
    onSeek(((e.clientX - box.left) / box.width) * duration);
  }

  function onKeyDown(e: KeyboardEvent) {
    const step = { ArrowLeft: -STEP_S, ArrowDown: -STEP_S, ArrowRight: STEP_S, ArrowUp: STEP_S }[e.key];
    if (step === undefined) return;
    e.preventDefault();
    onSeek(Math.min(duration, Math.max(0, time + step)));
  }

  return (
    <div
      className="waveform"
      role="slider"
      tabIndex={0}
      aria-label="Position in the recording"
      aria-valuemin={0}
      aria-valuemax={Math.round(duration)}
      aria-valuenow={Math.round(time)}
      aria-valuetext={`${clock(time)} of ${clock(duration)}`}
      onClick={onClick}
      onKeyDown={onKeyDown}
    >
      <svg viewBox={`0 0 ${values.length} 28`} preserveAspectRatio="none" aria-hidden="true">
        {values.map((v, i) => {
          const height = Math.max(2, v * 28);
          return (
            <rect key={i} className={i < played ? "played" : undefined} x={i + 0.2} y={(28 - height) / 2} width={0.6} height={height} />
          );
        })}
      </svg>
      <div className="playhead" style={{ left: `${(time / duration) * 100}%` }} />
    </div>
  );
}
