import { ChevronDown } from "lucide-react";
import type { Import, Recording } from "../api";
import { clock } from "../format";
import type { LiveProgress } from "../live";
import { AddButton, ImportList, type Upload, useImportStatus } from "./Imports";
import { Popover } from "./Popover";

interface Props {
  recording: Recording;
  recordings: Recording[];
  imports: Import[];
  uploads: Upload[];
  progress: LiveProgress | null;
  onSelect: (id: string) => void;
  onFiles: (files: File[]) => void;
  onError: (e: unknown) => void;
}

export function Library({ recording, recordings, imports, uploads, progress, onSelect, onFiles, onError }: Props) {
  const active = imports.find((i) => i.status === "running") ?? imports.find((i) => i.status === "failed") ?? imports[0];
  return (
    <div className="library">
      <div className="row">
        <Popover
          name="Choose a recording"
          className="button picker"
          label={
            <>
              <span className="name">{recording.name}</span>
              <ChevronDown className="icon" />
            </>
          }
        >
          <ul className="menu">
            {recordings.map((r) => (
              <li key={r.id}>
                <button className="menu-item" aria-current={r.id === recording.id} onClick={() => onSelect(r.id)}>
                  <span className="name">{r.name}</span>
                  <span className="meta time">{clock(r.duration_s)}</span>
                </button>
              </li>
            ))}
          </ul>
        </Popover>
        <AddButton onFiles={onFiles} />
      </div>
      {imports.length + uploads.length > 0 && (
        <Popover
          name="Recordings in progress"
          className="button plain status"
          label={active ? <Status item={active} progress={progress} /> : <span className="name">{uploads[0]?.name}: copying the file</span>}
        >
          <ImportList imports={imports} uploads={uploads} progress={progress} onError={onError} />
        </Popover>
      )}
    </div>
  );
}

function Status({ item, progress }: { item: Import; progress: LiveProgress | null }) {
  const { text } = useImportStatus(item, progress);
  const failed = item.status === "failed";
  return (
    <span className={failed ? "name error" : "name"}>
      {item.name}: {failed ? "not added" : text}
    </span>
  );
}
