import { useQuery } from "@tanstack/react-query";
import { Search, TriangleAlert } from "lucide-react";
import { useState } from "react";
import { api, type Import, type Recording } from "../api";
import type { LiveProgress } from "../live";
import type { Upload } from "./Imports";
import { Library } from "./Library";
import { Menu } from "./Menu";
import { Person } from "./Person";
import { Table } from "./Table";

interface Props {
  recording: Recording;
  recordings: Recording[];
  imports: Import[];
  uploads: Upload[];
  progress: LiveProgress | null;
  transcriptOpen: boolean;
  onSelect: (id: string) => void;
  onFiles: (files: File[]) => void;
  onTranscript: () => void;
  onSearch: () => void;
  onSettings: () => void;
  onError: (e: unknown) => void;
}

export function Room(props: Props) {
  const { recording, onError } = props;
  const detail = useQuery({ queryKey: ["recording", recording.id], queryFn: () => api.recording(recording.id) });
  const [chosen, setChosen] = useState<string | null>(null);
  const speaker = detail.data?.speakers.find((s) => s.id === chosen);

  return (
    <aside className="room" aria-label="Recording">
      <div className="room-head">
        <span className="brand">Audio Q&amp;A</span>
        <button className="icon-button" aria-label="Search all recordings" title="Search all recordings" onClick={props.onSearch}>
          <Search className="icon" />
        </button>
        <Menu recording={recording} onSettings={props.onSettings} onError={onError} />
      </div>
      <Library {...props} />
      {recording.warning && (
        <p className="warning" role="note">
          <TriangleAlert className="icon" /> {recording.warning}
        </p>
      )}
      {detail.isError && <p className="error">{detail.error.message}</p>}
      {detail.data && (
        <>
          <Table recording={detail.data} chosen={chosen} onChoose={setChosen} />
          {speaker ? (
            <Person key={`${speaker.id} ${speaker.name ?? ""}`} recording={detail.data} speaker={speaker} onError={onError} />
          ) : (
            <p className="tip">Bigger circles spoke more. Choose a person to hear their voice, name them, or listen to them alone.</p>
          )}
        </>
      )}
      <button className="button room-foot" aria-pressed={props.transcriptOpen} onClick={props.onTranscript}>
        Full transcript
      </button>
    </aside>
  );
}
