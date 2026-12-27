export interface Recording {
  id: string;
  name: string;
  duration_s: number;
  created_at: number;
  warning: string | null;
}

export interface Import {
  id: string;
  name: string;
  status: "queued" | "running" | "failed";
  error: string | null;
}

export interface Library {
  recordings: Recording[];
  imports: Import[];
}

export type TimedWord = [text: string, start: number, end: number];

export interface Segment {
  speaker: string;
  start: number;
  end: number;
  text: string;
  words?: TimedWord[];
}

export interface Speaker {
  id: string;
  name: string | null;
}

export interface RecordingDetail extends Recording {
  peaks: number[];
  speakers: Speaker[];
  segments: Segment[];
  suggestions: string[];
}

export interface NoteClip {
  recording_id: string;
  start: number;
  end: number;
}

export interface NewNote {
  question: string | null;
  speaker: string | null;
  text: string;
  clips: NoteClip[];
}

export interface Note extends NewNote {
  id: string;
}

export interface SearchHit {
  recording_id: string;
  recording: string;
  start: number;
  speaker: string;
  speaker_name: string;
  text: string;
  parts: [text: string, found: boolean][];
}

export type ExportKind = "txt" | "srt" | "md";

export interface Citation {
  recording_id: string;
  play_from: number;
  passage_start: number;
  passage_end: number;
  lines: Segment[];
}

export interface Question {
  id: string;
  recording_id: string;
  question: string;
  status: "queued" | "running" | "done" | "failed";
  outcome: "answered" | "not_found" | "unsupported" | null;
  answer: string | null;
  error: string | null;
  scope: string[];
  citations: Citation[];
}

export interface SetupItem {
  id: string;
  label: string;
  size: number;
  done: number;
}

export interface Setup {
  status: "checking" | "needed" | "running" | "failed" | "ready";
  error: string | null;
  items: SetupItem[];
}

export type Progress =
  | { type: "progress"; import_id: string; stage: string; fraction: number; remaining_s: number | null }
  | { type: "progress"; question_id: string; stage: string };

export interface AppState {
  version: string;
  logs: string;
  autostart: boolean;
  gpu: { supported: boolean; name: string | null; message: string | null };
  setup: Setup;
  progress: Progress | null;
  problem: string | null;
}

export type ServerEvent =
  | { type: "hello" | "library" | "closed" }
  | { type: "setup"; setup: Setup }
  | { type: "problem"; problem: string | null }
  | { type: "questions" | "recording" | "notes"; recording_id: string }
  | { type: "added"; import_id: string; recording_id: string; duplicate: boolean; name: string }
  | Progress;

export class ApiError extends Error {}

export const OFFLINE = "Audio Q&A does not respond. Open it again from the applications menu.";

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(path, init);
  } catch {
    throw new ApiError(OFFLINE);
  }
  if (!response.ok) throw new ApiError(await errorMessage(response));
  const text = await response.text();
  return (text ? JSON.parse(text) : null) as T;
}

function detailOf(body: string): string | null {
  try {
    const { detail } = JSON.parse(body) as { detail: unknown };
    return typeof detail === "string" ? detail : null;
  } catch {
    return null;
  }
}

async function errorMessage(response: Response): Promise<string> {
  return detailOf(await response.text()) ?? `The request failed (${response.status}). Try again.`;
}

const json = (method: string, body: unknown): RequestInit => ({
  method,
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

export const api = {
  state: () => call<AppState>("/api/state"),
  startSetup: () => call<null>("/api/setup", { method: "POST" }),
  cancelSetup: () => call<null>("/api/setup", { method: "DELETE" }),
  quit: () => call<null>("/api/quit", { method: "POST" }),
  setAutostart: (on: boolean) => call<null>("/api/autostart", json("PUT", { on })),
  library: () => call<Library>("/api/library"),
  recording: (id: string) => call<RecordingDetail>(`/api/recordings/${id}`),
  deleteRecording: (id: string) => call<null>(`/api/recordings/${id}`, { method: "DELETE" }),
  renameSpeaker: (id: string, speaker: string, name: string) =>
    call<null>(`/api/recordings/${id}/speakers/${encodeURIComponent(speaker)}`, json("PUT", { name })),
  retryImport: (id: string) => call<null>(`/api/imports/${id}/retry`, { method: "POST" }),
  removeImport: (id: string) => call<null>(`/api/imports/${id}`, { method: "DELETE" }),
  questions: (id: string) => call<Question[]>(`/api/recordings/${id}/questions`),
  ask: (id: string, question: string, recordingIds: string[]) =>
    call<{ id: string }>(`/api/recordings/${id}/questions`, json("POST", { question, recording_ids: recordingIds })),
  retryQuestion: (id: string) => call<null>(`/api/questions/${id}/retry`, { method: "POST" }),
  renameRecording: (id: string, name: string) => call<null>(`/api/recordings/${id}`, json("PATCH", { name })),
  correctLine: (id: string, line: number, text: string) => call<null>(`/api/recordings/${id}/lines/${line}`, json("PUT", { text })),
  notes: (id: string) => call<Note[]>(`/api/recordings/${id}/notes`),
  addNote: (id: string, note: NewNote) => call<{ id: string }>(`/api/recordings/${id}/notes`, json("POST", note)),
  removeNote: (id: string) => call<null>(`/api/notes/${id}`, { method: "DELETE" }),
  search: (text: string) => call<SearchHit[]>(`/api/search?q=${encodeURIComponent(text)}`),
  removeQuestion: (id: string) => call<null>(`/api/questions/${id}`, { method: "DELETE" }),
};

export function upload(file: File, onProgress: (fraction: number) => void): Promise<void> {
  return new Promise((resolve, reject) => {
    const request = new XMLHttpRequest();
    request.open("POST", `/api/imports?name=${encodeURIComponent(file.name)}`);
    request.upload.onprogress = (e) => {
      if (e.lengthComputable) onProgress(e.loaded / e.total);
    };
    request.onerror = () => reject(new ApiError(OFFLINE));
    request.onload = () => {
      if (request.status === 201) return resolve();
      reject(new ApiError(detailOf(request.responseText) ?? `The file could not be added (${request.status}).`));
    };
    request.send(file);
  });
}

export const exportUrl = (id: string, kind: ExportKind) => `/api/recordings/${id}/export?kind=${kind}`;
export const clipUrl = (id: string, start: number, end: number) =>
  `/api/recordings/${id}/clip?start=${start.toFixed(3)}&end=${end.toFixed(3)}`;
