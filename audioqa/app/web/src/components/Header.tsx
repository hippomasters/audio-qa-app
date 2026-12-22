import { AudioLines, ChevronDown, Ellipsis } from "lucide-react";
import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { api, type Import, type Library, type Recording } from "../api";
import { clock } from "../format";
import type { LiveProgress } from "../live";
import { player } from "../player";
import { Confirm } from "./Confirm";
import { AddButton, ImportList, type Upload, useImportStatus } from "./Imports";
import { Popover } from "./Popover";

interface Props {
  recordings: Recording[];
  current: Recording | null;
  imports: Import[];
  uploads: Upload[];
  progress: LiveProgress | null;
  transcriptOpen: boolean;
  onSelect: (id: string) => void;
  onFiles: (files: File[]) => void;
  onToggleTranscript: () => void;
  onDeleted: (id: string) => void;
  onError: (e: unknown) => void;
}

export function Header(props: Props) {
  const { recordings, current, imports, uploads, onError } = props;
  const [deleting, setDeleting] = useState<Recording | null>(null);
  const [quitting, setQuitting] = useState(false);
  const client = useQueryClient();

  /** The recording disappears at once. If the server cannot delete it, the refreshed library shows it again. */
  async function remove(id: string) {
    const queryKey = ["library"];
    await client.cancelQueries({ queryKey });
    client.setQueryData<Library>(queryKey, (old) => old && { ...old, recordings: old.recordings.filter((r) => r.id !== id) });
    try {
      await api.deleteRecording(id);
    } catch (e) {
      onError(e);
      void client.invalidateQueries({ queryKey });
    }
  }
  const active = imports.find((i) => i.status === "running") ?? imports.find((i) => i.status === "failed") ?? imports[0];

  return (
    <header className="header">
      <span className="brand">Audio Q&amp;A</span>
      {current && (
        <Popover
          name="Choose a recording"
          className="button picker"
          label={
            <>
              <span className="name">{current.name}</span>
              <span className="meta">{clock(current.duration_s)}</span>
              <ChevronDown className="icon" />
            </>
          }
        >
          <ul className="menu">
            {recordings.map((r) => (
              <li key={r.id}>
                <button className="menu-item" aria-current={r.id === current.id} onClick={() => props.onSelect(r.id)}>
                  <span className="name">{r.name}</span>
                  <span className="meta">{clock(r.duration_s)}</span>
                </button>
              </li>
            ))}
          </ul>
        </Popover>
      )}
      {current && <AddButton onFiles={props.onFiles} />}
      {current && imports.length + uploads.length > 0 && (
        <Popover
          name="Recordings in progress"
          className="button plain status"
          label={<Status item={active} uploads={uploads} progress={props.progress} />}
        >
          <ImportList imports={imports} uploads={uploads} progress={props.progress} onError={onError} />
        </Popover>
      )}
      <span className="spacer" />
      {current && (
        <button className="button" aria-pressed={props.transcriptOpen} onClick={props.onToggleTranscript}>
          <AudioLines className="icon" /> <span>Transcript</span>
        </button>
      )}
      <Popover name="More" align="end" className="icon-button" label={<Ellipsis className="icon" />}>
        <ul className="menu">
          {current && (
            <li>
              <button className="menu-item" onClick={() => setDeleting(current)}>
                Delete this recording
              </button>
            </li>
          )}
          <li>
            <button className="menu-item" onClick={() => setQuitting(true)}>
              Quit Audio Q&amp;A
            </button>
          </li>
        </ul>
      </Popover>
      {deleting && (
        <Confirm
          title={`Delete ${deleting.name}?`}
          action="Delete"
          onClose={() => setDeleting(null)}
          onConfirm={() => {
            player.close(deleting.id);
            props.onDeleted(deleting.id);
            void remove(deleting.id);
          }}
        >
          This deletes the copy of the audio in Audio Q&amp;A, the transcript, the speaker names and all answers that use this recording.
          Your original file stays where it is.
        </Confirm>
      )}
      {quitting && (
        <Confirm title="Quit Audio Q&A?" action="Quit" onClose={() => setQuitting(false)} onConfirm={() => void api.quit().catch(onError)}>
          Your recordings and answers are saved. A recording in progress starts again the next time you open Audio Q&amp;A.
        </Confirm>
      )}
    </header>
  );
}

function Status({ item, uploads, progress }: { item: Import | undefined; uploads: Upload[]; progress: LiveProgress | null }) {
  return item ? <ImportStatusText item={item} progress={progress} /> : <span className="name">{uploads[0]?.name}: copying the file</span>;
}

function ImportStatusText({ item, progress }: { item: Import; progress: LiveProgress | null }) {
  const { text } = useImportStatus(item, progress);
  return (
    <span className={item.status === "failed" ? "name error" : "name"}>
      {item.name}: {item.status === "failed" ? "not added" : text}
    </span>
  );
}
