import { useQueries } from "@tanstack/react-query";
import { Check, Copy } from "lucide-react";
import { useMemo, useRef, useState } from "react";
import { api, type NewNote, type Question, type RecordingDetail } from "../api";
import { clock, speakerColor, speakerName } from "../format";
import { player, usePlayer } from "../player";
import { explain } from "../proof";
import { type Clip, clipOf, joinOverlaps, lengthOf, pieceOf } from "../spoken";
import { PlayButton } from "./PlayButton";
import { ProofLine } from "./ProofLine";
import { Quote } from "./Quote";

interface Props {
  question: Question;
  onKeep: (note: NewNote) => void;
  onShow: (recordingId: string, time: number) => void;
  onError: (e: unknown) => void;
}

interface Source {
  clip: Clip;
  recording: RecordingDetail;
}

const COPIED_MS = 2000;

function useSources(question: Question) {
  const ids = [...new Set(question.citations.map((c) => c.recording_id))];
  return useQueries({
    queries: ids.map((id) => ({ queryKey: ["recording", id], queryFn: () => api.recording(id) })),
    combine: (results) => ({
      failed: results.some((r) => r.isError),
      details: results.every((r) => r.data) ? results.flatMap((r) => (r.data ? [r.data] : [])) : null,
      retry: () => results.forEach((r) => void r.refetch()),
    }),
  });
}

function sourcesOf(question: Question, details: RecordingDetail[]): Source[] {
  const byId = new Map(details.map((d) => [d.id, d]));
  const clips = question.citations.flatMap((citation) => {
    const recording = byId.get(citation.recording_id);
    return recording ? [clipOf(citation, recording.segments)] : [];
  });
  return joinOverlaps(clips).flatMap((clip) => {
    const recording = byId.get(clip.recordingId);
    return recording ? [{ clip, recording }] : [];
  });
}

const linesOf = ({ clip, recording }: Source) => recording.segments.slice(clip.first, clip.last + 1);

function asText(question: Question, sources: Source[]): string {
  const quotes = sources.map((source) => {
    const [first] = linesOf(source);
    const words = linesOf(source)
      .map((s) => s.text)
      .join(" ");
    return `“${words}” (${speakerName(source.recording.speakers, first?.speaker ?? "")}, ${source.recording.name}, ${clock(first?.start ?? 0)})`;
  });
  return [question.question, question.answer, ...quotes].join("\n\n");
}

export function Answer({ question, onKeep, onShow, onError }: Props) {
  const article = useRef<HTMLDivElement>(null);
  const [pointed, setPointed] = useState<number | null>(null);
  const [copied, setCopied] = useState(false);
  const { failed, details, retry } = useSources(question);
  const sources = useMemo(() => (details ? sourcesOf(question, details) : []), [question, details]);
  const answered = question.outcome === "answered";
  const text = question.answer ?? "";
  const parts = useMemo(
    () => (answered ? explain(question.question, text, sources.map(linesOf)) : [{ kind: "plain" as const, text }]),
    [answered, question.question, text, sources],
  );
  const prefix = `phrase ${question.id} `;
  const played = usePlayer((s) => (s.playing && s.owner?.startsWith(prefix) ? Number(s.owner.slice(prefix.length)) : null));
  const shown = pointed ?? played;
  const part = shown === null ? undefined : parts[shown];
  const proof = part?.kind === "said" ? part : null;
  const source = proof && sources[proof.clip];
  const pieces = sources.map(({ clip, recording }) => pieceOf(recording.id, recording.segments, clip.first, clip.last));

  async function copy() {
    try {
      await navigator.clipboard.writeText(asText(question, sources));
      setCopied(true);
      setTimeout(() => setCopied(false), COPIED_MS);
    } catch (e) {
      onError(e);
    }
  }

  return (
    <div ref={article} className="answer-body">
      <p className="answer">
        {parts.map((p, i) => {
          if (p.kind === "plain") return p.text;
          if (p.kind === "own")
            return (
              <span key={i} className="own" title="The app's own word. Nobody says it in these quotes.">
                {p.text}
              </span>
            );
          const play = () => {
            const recordingId = sources[p.clip]?.recording.id;
            if (recordingId) player.toggle(prefix + String(i), [{ recordingId, start: p.start, end: p.end }]);
          };
          return (
            <span
              key={i}
              role="button"
              tabIndex={0}
              className={shown === i ? "said lit" : "said"}
              data-phrase={i}
              onClick={play}
              onMouseEnter={() => setPointed(i)}
              onMouseLeave={() => setPointed(null)}
              onFocus={() => setPointed(i)}
              onBlur={() => setPointed(null)}
              onKeyDown={(e) => {
                if (e.key !== "Enter" && e.key !== " ") return;
                e.preventDefault();
                play();
              }}
            >
              {p.text}
            </span>
          );
        })}
      </p>
      {failed && (
        <div className="row">
          <p className="error">The sources of this answer could not be loaded.</p>
          <button className="button small" onClick={retry}>
            Try again
          </button>
        </div>
      )}
      {answered && sources.length > 0 && (
        <div className="answer-bar">
          <PlayButton owner={`proof ${question.id}`} className="button primary" pieces={() => pieces}>
            Hear the proof, {clock(Math.round(lengthOf(pieces)))}
          </PlayButton>
          <button
            className="button"
            onClick={() =>
              onKeep({
                question: question.question,
                speaker: null,
                text,
                clips: pieces.map((p) => ({ recording_id: p.recordingId, start: p.start, end: p.end })),
              })
            }
          >
            Keep in notes
          </button>
          <button className="button" onClick={() => void copy()}>
            {copied ? <Check className="icon" /> : <Copy className="icon" />} {copied ? "Copied" : "Copy"}
          </button>
          <span className="legend">
            <span className="said">words they used</span> <span className="own">app&apos;s wording</span>
          </span>
        </div>
      )}
      {!answered && sources.length > 0 && <p className="near">These are the closest things that were said.</p>}
      {sources.map(({ clip, recording }, i) => (
        <Quote
          key={`${clip.recordingId} ${clip.first}`}
          id={question.id}
          number={i}
          clip={clip}
          recording={recording}
          showName={question.scope.some((id) => id !== question.recording_id)}
          lit={proof?.clip === i ? proof.keys.join(" ") : ""}
          onKeep={onKeep}
          onShow={onShow}
        />
      ))}
      {proof && source && (
        <ProofLine
          key={shown}
          article={article}
          phrase={shown ?? 0}
          clip={proof.clip}
          line={source.clip.first + proof.line}
          color={speakerColor(source.recording.speakers, linesOf(source)[proof.line]?.speaker ?? "")}
        />
      )}
    </div>
  );
}
