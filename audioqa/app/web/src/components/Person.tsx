import { useState } from "react";
import { api, type RecordingDetail, type Speaker } from "../api";
import { clock, speakerColor, speakerName } from "../format";
import { lengthOf, partsOf, voiceSample } from "../spoken";
import { PlayButton } from "./PlayButton";

const MAX_LENGTH = 60;

interface Props {
  recording: RecordingDetail;
  speaker: Speaker;
  onError: (e: unknown) => void;
}

export function Person({ recording, speaker, onError }: Props) {
  const label = speakerName(recording.speakers, speaker.id);
  const [text, setText] = useState(speaker.name ?? "");
  const parts = partsOf(recording, speaker);

  function save() {
    const name = text.trim();
    if (name !== (speaker.name ?? "")) void api.renameSpeaker(recording.id, speaker.id, name).catch(onError);
  }

  return (
    <section className={`person color-${speakerColor(recording.speakers, speaker.id)}`} aria-label={label}>
      <PlayButton owner={`voice ${recording.id} ${speaker.id}`} className="button soft" pieces={() => voiceSample(recording, speaker)}>
        Hear this voice
      </PlayButton>
      <label>
        Name
        <input
          value={text}
          maxLength={MAX_LENGTH}
          placeholder="Listen, then type a name"
          aria-label={`Name of ${label}`}
          onChange={(e) => setText(e.target.value)}
          onBlur={save}
          onKeyDown={(e) => {
            if (e.key === "Enter") e.currentTarget.blur();
            if (e.key === "Escape") setText(speaker.name ?? "");
          }}
        />
      </label>
      <PlayButton owner={`parts ${recording.id} ${speaker.id}`} className="button soft" pieces={() => parts}>
        Play only their parts, {clock(lengthOf(parts))}
      </PlayButton>
    </section>
  );
}
