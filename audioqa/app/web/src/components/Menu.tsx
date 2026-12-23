import { useQueryClient } from "@tanstack/react-query";
import { Ellipsis } from "lucide-react";
import { useState } from "react";
import { api, type Library, type Recording } from "../api";
import { player } from "../player";
import { Confirm } from "./Confirm";
import { Dialog } from "./Dialog";
import { Popover } from "./Popover";

interface Props {
  recording?: Recording;
  onSettings: () => void;
  onError: (e: unknown) => void;
}

const MAX_NAME = 120;

export function Menu({ recording, onSettings, onError }: Props) {
  const [open, setOpen] = useState<"rename" | "delete" | "quit" | null>(null);
  const client = useQueryClient();
  const close = () => setOpen(null);

  async function remove(id: string) {
    const queryKey = ["library"];
    player.close(id);
    await client.cancelQueries({ queryKey });
    client.setQueryData<Library>(queryKey, (old) => old && { ...old, recordings: old.recordings.filter((r) => r.id !== id) });
    try {
      await api.deleteRecording(id);
    } catch (e) {
      onError(e);
      void client.invalidateQueries({ queryKey });
    }
  }

  return (
    <>
      <Popover name="More" align="end" className="icon-button" label={<Ellipsis className="icon" />}>
        <ul className="menu">
          {recording && (
            <>
              <Item onClick={() => setOpen("rename")}>Rename this recording</Item>
              <Item onClick={() => setOpen("delete")}>Delete this recording</Item>
            </>
          )}
          <Item onClick={onSettings}>Settings</Item>
          <Item onClick={() => setOpen("quit")}>Quit Audio Q&amp;A</Item>
        </ul>
      </Popover>
      {open === "rename" && recording && (
        <Dialog title="Rename this recording" onClose={close}>
          {(done) => (
            <form
              className="rename"
              onSubmit={(e) => {
                e.preventDefault();
                const name = String(new FormData(e.currentTarget).get("name")).trim();
                if (name && name !== recording.name) void api.renameRecording(recording.id, name).catch(onError);
                done();
              }}
            >
              <input name="name" defaultValue={recording.name} maxLength={MAX_NAME} aria-label="Name of the recording" autoFocus required />
              <div className="row end">
                <button type="button" className="button" onClick={done}>
                  Cancel
                </button>
                <button className="button primary">Rename</button>
              </div>
            </form>
          )}
        </Dialog>
      )}
      {open === "delete" && recording && (
        <Confirm title={`Delete ${recording.name}?`} action="Delete" onClose={close} onConfirm={() => void remove(recording.id)}>
          This deletes the copy of the audio in Audio Q&amp;A, the transcript, the speaker names, the notes and all answers that use this
          recording. Your original file stays where it is.
        </Confirm>
      )}
      {open === "quit" && (
        <Confirm title="Quit Audio Q&A?" action="Quit" onClose={close} onConfirm={() => void api.quit().catch(onError)}>
          Your recordings and answers are saved. A recording in progress starts again the next time you open Audio Q&amp;A.
        </Confirm>
      )}
    </>
  );
}

function Item({ onClick, children }: { onClick: () => void; children: React.ReactNode }) {
  return (
    <li>
      <button className="menu-item" onClick={onClick}>
        {children}
      </button>
    </li>
  );
}
