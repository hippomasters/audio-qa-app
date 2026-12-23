import { Plus, RotateCcw, X } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { api, type Import } from "../api";
import { timeLeft } from "../format";
import type { LiveProgress } from "../live";

export interface Upload {
  id: string;
  name: string;
  fraction: number;
}

const STAGES: Record<string, string> = {
  ingest: "Reading the file",
  load: "Starting the speech models",
  asr: "Writing the transcript",
  diarize: "Finding the speakers",
  align: "Matching words and speakers",
  index: "Preparing the search",
};

const TYPES = ".mp3,.wav,.flac,.m4a,.aac,.ogg,.oga,.opus,.wma,.webm,.mp4,.mkv,.mov,.avi,.m4v,.mpeg,.mpg,.3gp";

export function AddButton({ onFiles, primary = false, wide = false }: { onFiles: (files: File[]) => void; primary?: boolean; wide?: boolean }) {
  const input = useRef<HTMLInputElement>(null);
  return (
    <>
      <button className={primary ? "button primary" : "button"} aria-label="Add recording" onClick={() => input.current?.click()}>
        <Plus className="icon" /> <span>{wide ? "Add recording" : "Add"}</span>
      </button>
      <input
        ref={input}
        type="file"
        multiple
        hidden
        accept={TYPES}
        aria-label="Recording files"
        onChange={(e) => {
          onFiles([...(e.target.files ?? [])]);
          e.target.value = "";
        }}
      />
    </>
  );
}

function useCountdown(progress: LiveProgress | null): number | null {
  const [now, setNow] = useState(() => Date.now());
  const remaining = progress && "remaining_s" in progress ? progress.remaining_s : null;
  useEffect(() => {
    if (remaining === null) return;
    const timer = setInterval(() => setNow(Date.now()), 500);
    return () => clearInterval(timer);
  }, [remaining]);
  if (remaining === null || !progress) return null;
  return Math.max(0, remaining - Math.max(0, now - progress.receivedAt) / 1000);
}

export function useImportStatus(item: Import, progress: LiveProgress | null) {
  const mine = progress && "import_id" in progress && progress.import_id === item.id ? progress : null;
  const seconds = useCountdown(mine);
  if (item.status === "failed") return { text: item.error ?? "Failed", fraction: null };
  if (item.status === "queued") return { text: "Waiting", fraction: null };
  const stage = mine ? (STAGES[mine.stage] ?? "Working") : "Starting";
  return { text: seconds === null ? stage : `${stage}, ${timeLeft(seconds)}`, fraction: mine && "fraction" in mine ? mine.fraction : 0 };
}

function Bar({ value, label }: { value: number; label: string }) {
  return (
    <div
      className="bar"
      role="progressbar"
      aria-label={label}
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={Math.round(value * 100)}
    >
      <div style={{ transform: `scaleX(${value})` }} />
    </div>
  );
}

function ImportRow({ item, progress, onError }: { item: Import; progress: LiveProgress | null; onError: (e: unknown) => void }) {
  const { text, fraction } = useImportStatus(item, progress);
  const failed = item.status === "failed";
  return (
    <li className="import">
      <div className="import-text">
        <span className="name">{item.name}</span>
        <span className={failed ? "meta error" : "meta"}>{text}</span>
        {fraction !== null && <Bar value={fraction} label={`Progress of ${item.name}`} />}
      </div>
      {failed && (
        <button className="icon-button" aria-label={`Try ${item.name} again`} onClick={() => void api.retryImport(item.id).catch(onError)}>
          <RotateCcw className="icon" />
        </button>
      )}
      <button
        className="icon-button"
        aria-label={failed ? `Remove ${item.name}` : `Cancel ${item.name}`}
        onClick={() => void api.removeImport(item.id).catch(onError)}
      >
        <X className="icon" />
      </button>
    </li>
  );
}

interface ImportListProps {
  imports: Import[];
  uploads: Upload[];
  progress: LiveProgress | null;
  onError: (e: unknown) => void;
}

export function ImportList({ imports, uploads, progress, onError }: ImportListProps) {
  return (
    <ul className="imports">
      {imports.map((i) => (
        <ImportRow key={i.id} item={i} progress={progress} onError={onError} />
      ))}
      {uploads.map((u) => (
        <li key={u.id} className="import">
          <div className="import-text">
            <span className="name">{u.name}</span>
            <span className="meta">Copying the file</span>
            <Bar value={u.fraction} label={`Copy of ${u.name}`} />
          </div>
        </li>
      ))}
    </ul>
  );
}

export function Welcome({ onFiles, ...list }: ImportListProps & { onFiles: (files: File[]) => void }) {
  const busy = list.imports.length + list.uploads.length > 0;
  return (
    <main className="welcome">
      <h1>{busy ? "Your first recording" : "Ask questions about a recording"}</h1>
      <p className="lead">
        {busy
          ? "You can ask questions as soon as the transcript is ready."
          : "Add a meeting, interview or lecture in English. Each answer shows the words it comes from, and you can play that moment. Your files stay on this computer."}
      </p>
      {busy && <ImportList {...list} />}
      <div className="row">
        <AddButton onFiles={onFiles} primary={!busy} wide />
        <span className="meta">or drop audio and video files here</span>
      </div>
    </main>
  );
}
