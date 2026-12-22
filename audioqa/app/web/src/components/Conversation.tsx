import { useQuery } from "@tanstack/react-query";
import { useCallback, useEffect, useMemo, useRef } from "react";
import { api, type Import, type Recording } from "../api";
import type { LiveProgress } from "../live";
import { AskBox } from "./AskBox";
import { QuestionItem } from "./QuestionItem";
import type { TranscriptView } from "./TranscriptPanel";

interface Props {
  recording: Recording;
  recordings: Recording[];
  imports: Import[];
  progress: LiveProgress | null;
  onShow: (view: TranscriptView) => void;
  onError: (e: unknown) => void;
}

const NEAR_END_PX = 48;

/** Show the newest answer while the content grows, unless the user scrolled up. */
function useStickToEnd() {
  const scroller = useRef<HTMLDivElement>(null);
  const content = useRef<HTMLDivElement>(null);
  const stick = useRef(true);
  const toEnd = useCallback(() => {
    stick.current = true;
    scroller.current?.scrollTo(0, scroller.current.scrollHeight);
  }, []);

  useEffect(() => {
    const box = scroller.current;
    const inner = content.current;
    if (!box || !inner) return;
    let top = box.scrollTop;
    const onScroll = () => {
      // Content that grows also moves the end away, so only a movement up means that the user left the end.
      if (box.scrollHeight - box.scrollTop - box.clientHeight < NEAR_END_PX) stick.current = true;
      else if (box.scrollTop < top) stick.current = false;
      top = box.scrollTop;
    };
    const observer = new ResizeObserver(() => {
      if (stick.current) box.scrollTo(0, box.scrollHeight);
    });
    observer.observe(inner);
    box.addEventListener("scroll", onScroll);
    return () => {
      observer.disconnect();
      box.removeEventListener("scroll", onScroll);
    };
  }, []);
  return { scroller, content, toEnd };
}

export function Conversation({ recording, recordings, imports, progress, onShow, onError }: Props) {
  const questions = useQuery({ queryKey: ["questions", recording.id], queryFn: () => api.questions(recording.id) });
  const names = useMemo(() => new Map(recordings.map((r) => [r.id, r.name])), [recordings]);
  const { scroller, content, toEnd } = useStickToEnd();
  const lastId = questions.data?.at(-1)?.id;
  useEffect(toEnd, [toEnd, lastId]);

  async function ask(question: string, scope: string[]) {
    await api.ask(recording.id, question, scope);
  }

  return (
    <main className="conversation">
      <div ref={scroller} className="questions">
        <div ref={content} aria-live="polite" aria-busy={questions.isPending}>
          {questions.data?.length === 0 && (
            <div className="hint">
              <h1>{recording.name}</h1>
              <p className="lead">The transcript is ready. Ask a question to get an answer with the words it comes from.</p>
            </div>
          )}
          {questions.isError && <p className="error">{questions.error.message}</p>}
          {questions.data?.map((q) => (
            <QuestionItem
              key={q.id}
              question={q}
              names={names}
              waitingFor={imports.find((i) => i.status === "running")?.name ?? null}
              stage={progress && "question_id" in progress && progress.question_id === q.id ? progress.stage : null}
              onShow={onShow}
              onRemove={() => void api.removeQuestion(q.id).catch(onError)}
              onRetry={() =>
                void api
                  .removeQuestion(q.id)
                  .then(() => ask(q.question, q.scope))
                  .catch(onError)
              }
            />
          ))}
        </div>
      </div>
      <AskBox recording={recording} recordings={recordings} names={names} onAsk={ask} onError={onError} />
    </main>
  );
}
