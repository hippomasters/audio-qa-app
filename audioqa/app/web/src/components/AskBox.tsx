import { ArrowUp, ChevronDown } from "lucide-react";
import { type FormEvent, useState } from "react";
import type { Recording } from "../api";
import { clock, scopeLabel } from "../format";
import { Popover } from "./Popover";

interface Props {
  recording: Recording;
  recordings: Recording[];
  names: Map<string, string>;
  onAsk: (question: string, scope: string[]) => Promise<void>;
  onError: (e: unknown) => void;
}

const MAX_LENGTH = 1000;

export function AskBox({ recording, recordings, names, onAsk, onError }: Props) {
  const [text, setText] = useState("");
  const [chosen, setChosen] = useState<string[]>([recording.id]);
  const [sending, setSending] = useState(false);
  const existing = chosen.filter((id) => names.has(id));
  const scope = existing.length > 0 ? existing : [recording.id];
  const everything = scope.length === recordings.length;

  async function submit(e?: FormEvent) {
    e?.preventDefault();
    const question = text.trim();
    if (!question || sending) return;
    setSending(true);
    try {
      await onAsk(question, scope);
      setText("");
    } catch (error) {
      onError(error);
    } finally {
      setSending(false);
    }
  }

  function toggle(id: string) {
    const next = scope.includes(id) ? scope.filter((s) => s !== id) : [...scope, id];
    if (next.length > 0) setChosen(next);
  }

  return (
    <form className="ask" onSubmit={(e) => void submit(e)}>
      <textarea
        rows={1}
        value={text}
        maxLength={MAX_LENGTH}
        autoFocus
        aria-label="Question"
        placeholder={scope.length === 1 ? "Ask about this recording" : "Ask about these recordings"}
        onChange={(e) => setText(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
            e.preventDefault();
            void submit();
          }
        }}
      />
      <div className="row">
        <Popover
          name="Recordings to search"
          className="button small scope"
          label={
            <>
              <span className="name">In: {scopeLabel(scope, names)}</span>
              <ChevronDown className="icon" />
            </>
          }
        >
          <fieldset className="menu">
            <legend className="visually-hidden">Recordings to search</legend>
            {recordings.length > 1 && (
              <label className="menu-item">
                <input
                  type="checkbox"
                  checked={everything}
                  onChange={() => setChosen(everything ? [recording.id] : recordings.map((r) => r.id))}
                />
                <span className="name">All recordings</span>
              </label>
            )}
            {recordings.map((r) => (
              <label key={r.id} className="menu-item">
                <input type="checkbox" checked={scope.includes(r.id)} onChange={() => toggle(r.id)} />
                <span className="name">{r.name}</span>
                <span className="meta">{clock(r.duration_s)}</span>
              </label>
            ))}
          </fieldset>
        </Popover>
        <span className="spacer" />
        <button className="send" aria-label="Ask" disabled={!text.trim() || sending}>
          <ArrowUp className="icon" />
        </button>
      </div>
    </form>
  );
}
