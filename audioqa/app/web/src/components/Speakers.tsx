import { Pencil } from "lucide-react";
import { useState } from "react";
import { api, type RecordingDetail } from "../api";
import { speakerColor, speakerName } from "../format";

const MAX_LENGTH = 60;

export function Speakers({ recording, onError }: { recording: RecordingDetail; onError: (e: unknown) => void }) {
  const [editing, setEditing] = useState<string | null>(null);
  return (
    <ul className="speakers" aria-label="Speakers">
      {recording.speakers.map(({ id, name }) => {
        const label = speakerName(recording.speakers, id);
        return (
          <li key={id}>
            {editing === id ? (
              <NameInput
                label={label}
                initial={name ?? ""}
                onCancel={() => setEditing(null)}
                onSave={(next) => {
                  setEditing(null);
                  if (next !== (name ?? "")) void api.renameSpeaker(recording.id, id, next).catch(onError);
                }}
              />
            ) : (
              <button
                className={`speaker-chip speaker-${speakerColor(recording.speakers, id)}`}
                aria-label={`Rename ${label}`}
                onClick={() => setEditing(id)}
              >
                {label} <Pencil className="icon" />
              </button>
            )}
          </li>
        );
      })}
    </ul>
  );
}

function NameInput({
  label,
  initial,
  onSave,
  onCancel,
}: {
  label: string;
  initial: string;
  onSave: (name: string) => void;
  onCancel: () => void;
}) {
  const [text, setText] = useState(initial);
  return (
    <input
      className="speaker-input"
      autoFocus
      value={text}
      maxLength={MAX_LENGTH}
      placeholder={label}
      aria-label={`Name of ${label}`}
      onChange={(e) => setText(e.target.value)}
      onBlur={() => onSave(text.trim())}
      onKeyDown={(e) => {
        if (e.key === "Enter") e.currentTarget.blur();
        if (e.key === "Escape") onCancel();
      }}
    />
  );
}
