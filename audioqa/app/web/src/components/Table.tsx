import { type CSSProperties, useEffect, useRef } from "react";
import type { RecordingDetail, Speaker } from "../api";
import { clock, initials, speakerColor, speakerName } from "../format";
import { player, usePlayer } from "../player";
import { wordsOf } from "../proof";
import { lineAt, shares, wordAt } from "../spoken";

interface Props {
  recording: RecordingDetail;
  chosen: string | null;
  onChoose: (speaker: string | null) => void;
}

const CENTER = { x: 156, y: 211 };
const RADIUS = { x: 116, y: 165 };
const CAPTION_WORDS = 6;
const ROOMY = 4;

function place(index: number, count: number) {
  const angle = (2 * Math.PI * index) / count - Math.PI / 2;
  return { x: CENTER.x + RADIUS.x * Math.cos(angle), y: CENTER.y + RADIUS.y * Math.sin(angle) };
}

export function Table({ recording, chosen, onChoose }: Props) {
  const { speakers, segments, id } = recording;
  const caption = usePlayer((s) => {
    if (s.owner === null || s.recordingId !== id) return null;
    const line = segments[lineAt(segments, s.time)];
    if (!line) return "";
    const from = Math.floor(wordAt(line, s.time) / CAPTION_WORDS) * CAPTION_WORDS;
    return wordsOf(line)
      .slice(from, from + CAPTION_WORDS)
      .map(([text]) => text)
      .join(" ");
  });
  const talking = usePlayer((s) => (s.playing && s.recordingId === id ? (segments[lineAt(segments, s.time)]?.speaker ?? null) : null));
  const share = shares(recording);
  const most = Math.max(...share, 0.01);
  const crowded = speakers.length > ROOMY;
  const color = talking === null ? "" : ` color-${speakerColor(speakers, talking)}`;

  return (
    <div className={`table${crowded ? " crowded" : ""}${talking ? " talking" : ""}`}>
      <div className={`table-top${color}`}>
        {caption === null ? (
          <>
            <h1>{recording.name}</h1>
            <small>
              {clock(recording.duration_s)}, {speakers.length} {speakers.length === 1 ? "voice" : "voices"}
            </small>
          </>
        ) : (
          <p>{caption}</p>
        )}
      </div>
      {speakers.map((speaker, i) => (
        <Seat
          key={speaker.id}
          speaker={speaker}
          speakers={speakers}
          size={Math.round((crowded ? 34 : 38) + ((crowded ? 20 : 42) * (share[i] ?? 0)) / most)}
          share={share[i] ?? 0}
          at={place(i, speakers.length)}
          talking={talking === speaker.id}
          chosen={chosen === speaker.id}
          onChoose={() => onChoose(chosen === speaker.id ? null : speaker.id)}
        />
      ))}
    </div>
  );
}

interface SeatProps {
  speaker: Speaker;
  speakers: Speaker[];
  size: number;
  share: number;
  at: { x: number; y: number };
  talking: boolean;
  chosen: boolean;
  onChoose: () => void;
}

function Seat({ speaker, speakers, size, share, at, talking, chosen, onChoose }: SeatProps) {
  const button = useRef<HTMLButtonElement>(null);
  const label = speakerName(speakers, speaker.id);
  const number = speakers.findIndex((s) => s.id === speaker.id) + 1;

  useEffect(() => {
    const seat = button.current;
    if (!talking || !seat) return;
    let frame = 0;
    const pulse = () => {
      seat.style.setProperty("--level", String(1 + player.level() * 0.3));
      frame = requestAnimationFrame(pulse);
    };
    pulse();
    return () => {
      cancelAnimationFrame(frame);
      seat.style.removeProperty("--level");
    };
  }, [talking]);

  const style = { left: at.x, top: at.y, "--size": `${size}px` } as CSSProperties;
  const state = `${speaker.name ? "" : " unnamed"}${talking ? " talking" : ""}`;
  return (
    <>
      <button
        ref={button}
        className={`seat color-${speakerColor(speakers, speaker.id)}${state}`}
        style={style}
        aria-pressed={chosen}
        aria-label={`${label}, ${Math.round(share * 100)}% of the talking`}
        title={label}
        onClick={onChoose}
      >
        {speaker.name ? initials(speaker.name) : number}
      </button>
      <span className="seat-name" style={{ left: at.x, top: at.y + size / 2 + 9 }} aria-hidden="true">
        {label}
      </span>
    </>
  );
}
