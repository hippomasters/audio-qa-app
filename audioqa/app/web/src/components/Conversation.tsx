import { useQuery } from "@tanstack/react-query";
import { type RefObject, useEffect, useMemo, useRef } from "react";
import { api, type Import, type NewNote, type Recording } from "../api";
import type { LiveProgress } from "../live";
import { AskBox } from "./AskBox";
import { QuestionItem } from "./QuestionItem";

interface Props {
  recording: Recording;
  recordings: Recording[];
  imports: Import[];
  progress: LiveProgress | null;
  onKeep: (note: NewNote) => void;
  onShow: (recordingId: string, time: number) => void;
  onError: (e: unknown) => void;
}

const USER_MOVES = ["wheel", "touchmove", "pointerdown", "keydown"];

function useNewestInView(list: RefObject<HTMLDivElement | null>, newest: string | undefined) {
  useEffect(() => {
    const element = list.current;
    if (!element || !newest) return;
    const show = () => element.querySelector("article:last-of-type")?.scrollIntoView({ block: "start" });
    const observer = new ResizeObserver(show);
    const stop = () => observer.disconnect();
    show();
    observer.observe(element);
    for (const event of USER_MOVES) window.addEventListener(event, stop, { passive: true, once: true });
    return () => {
      stop();
      for (const event of USER_MOVES) window.removeEventListener(event, stop);
    };
  }, [list, newest]);
}

export function Conversation({ recording, recordings, imports, progress, onKeep, onShow, onError }: Props) {
  const questions = useQuery({ queryKey: ["questions", recording.id], queryFn: () => api.questions(recording.id) });
  const detail = useQuery({ queryKey: ["recording", recording.id], queryFn: () => api.recording(recording.id) });
  const names = useMemo(() => new Map(recordings.map((r) => [r.id, r.name])), [recordings]);
  const list = useRef<HTMLDivElement>(null);
  useNewestInView(list, questions.data?.at(-1)?.id);
  const asked = new Set(questions.data?.map((q) => q.question));
  const suggestions = questions.data ? (detail.data?.suggestions.filter((s) => !asked.has(s)) ?? []) : [];

  return (
    <div className="conversation">
      <div className="questions">
        <div ref={list} aria-live="polite" aria-busy={questions.isPending}>
          {questions.data?.length === 0 && (
            <div className="hint">
              <h2>What do you want to know?</h2>
              <p className="lead">The transcript is ready. Every answer shows the words it comes from, and you can hear them.</p>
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
              onKeep={onKeep}
              onShow={onShow}
              onRemove={() => void api.removeQuestion(q.id).catch(onError)}
              onRetry={() => void api.retryQuestion(q.id).catch(onError)}
              onError={onError}
            />
          ))}
        </div>
      </div>
      <AskBox
        recording={recording}
        recordings={recordings}
        names={names}
        suggestions={suggestions}
        onAsk={async (question, scope) => void (await api.ask(recording.id, question, scope))}
        onError={onError}
      />
    </div>
  );
}
