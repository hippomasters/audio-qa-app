import { RotateCcw, X } from "lucide-react";
import { useState } from "react";
import type { NewNote, Question } from "../api";
import { scopeLabel } from "../format";
import { Answer } from "./Answer";
import { Confirm } from "./Confirm";

const STAGES: Record<string, string> = {
  index: "Preparing the search",
  load: "Starting the answer model",
  search: "Searching the transcript",
  write: "Writing the answer",
};

interface Props {
  question: Question;
  names: Map<string, string>;
  waitingFor: string | null;
  stage: string | null;
  onKeep: (note: NewNote) => void;
  onShow: (recordingId: string, time: number) => void;
  onRemove: () => void;
  onRetry: () => void;
  onError: (e: unknown) => void;
}

export function QuestionItem({ question: q, names, waitingFor, stage, onRemove, onRetry, ...rest }: Props) {
  const [deleting, setDeleting] = useState(false);
  const working = q.status === "queued" || q.status === "running";
  const others = q.scope.some((id) => id !== q.recording_id);
  const status = q.status === "queued" && waitingFor ? `Waiting until ${waitingFor} is ready` : (stage && STAGES[stage]) || "Starting";
  return (
    <article className="question" aria-label={q.question}>
      <div className="question-head">
        <h2>{q.question}</h2>
        <button
          className="icon-button"
          aria-label={working ? "Cancel this question" : "Delete this question"}
          onClick={() => (q.status === "done" ? setDeleting(true) : onRemove())}
        >
          <X className="icon" />
        </button>
      </div>
      {others && <p className="meta">Searched in: {scopeLabel(q.scope, names)}</p>}
      {working && <p className="working">{status}</p>}
      {q.status === "failed" && (
        <div className="row">
          <p className="error">{q.error}</p>
          <button className="button small" onClick={onRetry}>
            <RotateCcw className="icon" /> Try again
          </button>
        </div>
      )}
      {q.status === "done" && <Answer question={q} {...rest} />}
      {deleting && (
        <Confirm title="Delete this answer?" action="Delete" onClose={() => setDeleting(false)} onConfirm={onRemove}>
          This deletes the question and its answer. Notes that you kept stay.
        </Confirm>
      )}
    </article>
  );
}
