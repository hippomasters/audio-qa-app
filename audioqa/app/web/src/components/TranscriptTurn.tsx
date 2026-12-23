import { useState } from "react";
import type { RecordingDetail } from "../api";
import { clock, speakerColor, speakerName, type Turn } from "../format";
import { Line } from "./Line";

interface Props {
  recording: RecordingDetail;
  turn: Turn;
  cited: Set<number>;
  found: number[];
  current: number | null;
  editing: number | null;
  onChoose: (line: number) => void;
  onSave: (line: number, text: string) => void;
  onCancel: () => void;
}

export function TranscriptTurn({ recording, turn, cited, found, current, editing, onChoose, onSave, onCancel }: Props) {
  return (
    <div className={`transcript-turn color-${speakerColor(recording.speakers, turn.speaker)}`}>
      <b className="speaker">
        {speakerName(recording.speakers, turn.speaker)} <time>{clock(turn.start)}</time>
      </b>
      <div className="spoken">
        {turn.segments.map((segment, i) => {
          const line = turn.first + i;
          if (line === editing)
            return <Correction key={line} text={segment.text} onSave={(text) => onSave(line, text)} onCancel={onCancel} />;
          const className = ["line", cited.has(line) && "cited", found.includes(line) && "found", line === current && "current"]
            .filter(Boolean)
            .join(" ");
          return (
            <span
              key={line}
              role="button"
              tabIndex={0}
              className={className}
              onClick={() => onChoose(line)}
              onKeyDown={(e) => {
                if (e.key !== "Enter") return;
                e.preventDefault();
                onChoose(line);
              }}
            >
              <Line recordingId={recording.id} segments={recording.segments} index={line} />
            </span>
          );
        })}
      </div>
    </div>
  );
}

function Correction({ text, onSave, onCancel }: { text: string; onSave: (text: string) => void; onCancel: () => void }) {
  const [value, setValue] = useState(text);
  return (
    <form
      className="correction"
      onSubmit={(e) => {
        e.preventDefault();
        onSave(value.trim());
      }}
    >
      <textarea
        autoFocus
        value={value}
        maxLength={5000}
        aria-label="Corrected line"
        onChange={(e) => setValue(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
            e.preventDefault();
            onSave(value.trim());
          }
          if (e.key === "Escape") {
            e.stopPropagation();
            onCancel();
          }
        }}
      />
      <div className="row">
        <button className="button small primary">Save</button>
        <button type="button" className="button small" onClick={onCancel}>
          Cancel
        </button>
      </div>
    </form>
  );
}
