import { CircleSlash, RotateCcw, X } from "lucide-react";
import type { Question } from "../api";
import { scopeLabel } from "../format";
import { Evidence } from "./Evidence";
import type { TranscriptView } from "./TranscriptPanel";

const STAGES: Record<string, string> = {
  load: "Starting the answer model",
  search: "Searching the transcript",
  write: "Writing the answer",
};

interface Props {
  question: Question;
  names: Map<string, string>;
  waitingFor: string | null;
  stage: string | null;
  onShow: (view: TranscriptView) => void;
  onRemove: () => void;
  onRetry: () => void;
}

export function QuestionItem({ question: q, names, waitingFor, stage, onShow, onRemove, onRetry }: Props) {
  const working = q.status === "queued" || q.status === "running";
  const others = q.scope.some((id) => id !== q.recording_id);
  const status = q.status === "queued" && waitingFor ? `Waiting until ${waitingFor} is ready` : (stage && STAGES[stage]) || "Starting";
  return (
    <article className="question" aria-label={q.question}>
      <div className="question-head">
        <h2>{q.question}</h2>
        <button className="icon-button" aria-label={working ? "Cancel this question" : "Delete this question"} onClick={onRemove}>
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
      {q.status === "done" && q.outcome === "answered" && (
        <>
          <p className="answer">{q.answer}</p>
          {q.citations.map((c, i) => (
            <Evidence key={`${c.recording_id} ${c.passage_start}`} citation={c} first={i === 0} onShow={onShow} />
          ))}
        </>
      )}
      {q.status === "done" && q.outcome !== "answered" && (
        <p className="refusal">
          <CircleSlash className="icon" /> {q.answer}
        </p>
      )}
    </article>
  );
}
