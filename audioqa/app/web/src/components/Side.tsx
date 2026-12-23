import { useQuery } from "@tanstack/react-query";
import { X } from "lucide-react";
import { useRef } from "react";
import { api, exportUrl, type Note, type NoteClip, type Recording, type RecordingDetail } from "../api";
import { clock, speakerColor, speakerName } from "../format";
import type { Piece } from "../player";
import { plainWord, stem, wordsOf } from "../proof";
import { lengthOf, mentions, pieceOf } from "../spoken";
import { PlayButton } from "./PlayButton";

export type SideView = { tab: "notes" } | { tab: "word"; recordingId: string; word: string };

interface Props {
  recording: Recording;
  view: SideView;
  onView: (view: SideView) => void;
  onClose: () => void;
  onError: (e: unknown) => void;
}

const piecesOf = (clips: NoteClip[]): Piece[] => clips.map((c) => ({ recordingId: c.recording_id, start: c.start, end: c.end }));

export function Side({ recording, view, onView, onClose, onError }: Props) {
  const word = view.tab === "word" ? view : { recordingId: recording.id, word: "" };
  return (
    <aside className="side" aria-label={view.tab === "notes" ? "Notes" : "Word trail"}>
      <div className="side-head">
        <div className="switch" role="group" aria-label="Side panel">
          <button aria-pressed={view.tab === "notes"} onClick={() => onView({ tab: "notes" })}>
            Notes
          </button>
          <button aria-pressed={view.tab === "word"} onClick={() => onView({ tab: "word", ...word })}>
            Word trail
          </button>
        </div>
        <button className="icon-button" aria-label="Close" onClick={onClose}>
          <X className="icon" />
        </button>
      </div>
      <div className="side-body">
        {view.tab === "notes" ? <Notes recording={recording} onError={onError} /> : <WordTrail {...view} onView={onView} />}
      </div>
    </aside>
  );
}

function Notes({ recording, onError }: { recording: Recording; onError: (e: unknown) => void }) {
  const notes = useQuery({ queryKey: ["notes", recording.id], queryFn: () => api.notes(recording.id) });
  const detail = useQuery({ queryKey: ["recording", recording.id], queryFn: () => api.recording(recording.id) });
  if (notes.isError) return <p className="error">{notes.error.message}</p>;
  if (!notes.data) return null;
  if (notes.data.length === 0)
    return (
      <>
        <h2>Nothing kept yet</h2>
        <p className="lead">Keep an answer, or drag across any spoken words to cut out exactly that piece of sound.</p>
      </>
    );
  return (
    <>
      <h2>Your notes</h2>
      <p className="print-only">{recording.name}</p>
      <p className="lead">Every note keeps its sound.</p>
      <ul className="notes">
        {notes.data.map((n) => (
          <NoteItem key={n.id} note={n} detail={detail.data} onRemove={() => void api.removeNote(n.id).catch(onError)} />
        ))}
      </ul>
      <div className="row wrap">
        <a className="button primary" href={exportUrl(recording.id, "md")} download>
          Save as Markdown
        </a>
        <button className="button" onClick={() => window.print()}>
          Save as PDF
        </button>
        <PlayButton owner="all notes" pieces={() => notes.data.flatMap((n) => piecesOf(n.clips))}>
          Play all
        </PlayButton>
      </div>
    </>
  );
}

function NoteItem({ note, detail, onRemove }: { note: Note; detail: RecordingDetail | undefined; onRemove: () => void }) {
  const [first] = note.clips;
  const speakers = detail?.speakers ?? [];
  const pieces = piecesOf(note.clips);
  return (
    <li className="note">
      <div className="note-head">
        {note.question === null && note.speaker !== null && first ? (
          <span className={`speaker color-${speakerColor(speakers, note.speaker)}`}>
            {speakerName(speakers, note.speaker)} <time>{clock(first.start)}</time>
          </span>
        ) : (
          <span className="meta">{note.question}</span>
        )}
        <button className="link" aria-label={`Remove the note: ${note.text}`} onClick={onRemove}>
          Remove
        </button>
      </div>
      <p>{note.text}</p>
      {pieces.length > 0 && (
        <span className="print-only">{pieces.map((p) => clock(p.start)).join(", ")}</span>
      )}
      {pieces.length > 0 && (
        <PlayButton owner={`note ${note.id}`} className="button small" pieces={() => pieces}>
          {clock(Math.max(1, Math.round(lengthOf(pieces))))}
        </PlayButton>
      )}
    </li>
  );
}

function WordTrail({ recordingId, word, onView }: { recordingId: string; word: string; onView: (view: SideView) => void }) {
  const detail = useQuery({ queryKey: ["recording", recordingId], queryFn: () => api.recording(recordingId) });
  const input = useRef<HTMLInputElement>(null);
  const segments = detail.data?.segments ?? [];
  const speakers = detail.data?.speakers ?? [];
  const found = plainWord(word) ? mentions(segments, word) : [];
  const total = found.reduce((sum, m) => sum + m.count, 0);
  const counts = speakers
    .map((s) => ({ id: s.id, count: found.reduce((sum, m) => sum + (segments[m.line]?.speaker === s.id ? m.count : 0), 0) }))
    .filter((c) => c.count > 0)
    .sort((a, b) => b.count - a.count);
  const pieces = found.map((m) => pieceOf(recordingId, segments, m.line));

  return (
    <>
      <form
        key={word}
        className="word-form"
        onSubmit={(e) => {
          e.preventDefault();
          onView({ tab: "word", recordingId, word: input.current?.value.trim() ?? "" });
        }}
      >
        <input ref={input} defaultValue={word} aria-label="Word" placeholder="Type a word" maxLength={60} />
      </form>
      {word === "" && <p className="lead">Type a word, or click any word in a quote. You see who said it, when, and how often.</p>}
      {word !== "" && detail.data && (
        <>
          <p className="lead">{total === 0 ? "Nobody says this word." : `Said ${total} ${total === 1 ? "time" : "times"}`}</p>
          <ul className="counts">
            {counts.map((c) => (
              <li key={c.id} className={`color-${speakerColor(speakers, c.id)}`}>
                {speakerName(speakers, c.id)} ×{c.count}
              </li>
            ))}
          </ul>
          {total > 0 && (
            <PlayButton owner={`trail ${stem(word)}`} className="button primary" pieces={() => pieces}>
              Play every mention, {clock(lengthOf(pieces))}
            </PlayButton>
          )}
          <ul className="mentions">
            {found.map(({ line }) => {
              const segment = segments[line];
              if (!segment) return null;
              return (
                <li key={line} className={`mention color-${speakerColor(speakers, segment.speaker)}`}>
                  <PlayButton
                    owner={`mention ${recordingId} ${line}`}
                    className="face small"
                    label={`Play ${speakerName(speakers, segment.speaker)} at ${clock(segment.start)}`}
                    pieces={() => [pieceOf(recordingId, segments, line)]}
                  />
                  <div>
                    <span className="speaker">
                      {speakerName(speakers, segment.speaker)} <time>{clock(segment.start)}</time>
                    </span>
                    <p>
                      {wordsOf(segment).map(([text], i) => (
                        <span key={i}>{stem(text) === stem(word) ? <em>{text}</em> : text} </span>
                      ))}
                    </p>
                  </div>
                </li>
              );
            })}
          </ul>
        </>
      )}
    </>
  );
}
