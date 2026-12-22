export interface Recording {
  id: string;
  name: string;
  duration_s: number;
  created_at: number;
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

export interface Segment {
  speaker: string;
  start: number;
  end: number;
  text: string;
}

export interface Speaker {
  id: string;
  name: string | null;
}

export interface RecordingDetail extends Recording {
  peaks: number[];
  speakers: Speaker[];
  segments: Segment[];
}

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
  gpu: { supported: boolean; name: string | null; message: string | null };
  setup: Setup;
  progress: Progress | null;
  /** Why no job can run now, for example a full disk. */
  problem: string | null;
}

export type ServerEvent =
  | { type: "hello" | "library" | "closed" }
  | { type: "setup"; setup: Setup }
  | { type: "problem"; problem: string | null }
  | { type: "questions" | "recording"; recording_id: string }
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

async function errorMessage(response: Response): Promise<string> {
  try {
    const { detail } = (await response.json()) as { detail: unknown };
    if (typeof detail === "string") return detail;
  } catch {
    // The body is not JSON: use the general message below.
  }
  return `The request failed (${response.status}). Try again.`;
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
  removeQuestion: (id: string) => call<null>(`/api/questions/${id}`, { method: "DELETE" }),
};

/** Send one file. XMLHttpRequest, because fetch does not report upload progress. */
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
      let message = `The file could not be added (${request.status}).`;
      try {
        const { detail } = JSON.parse(request.responseText) as { detail: unknown };
        if (typeof detail === "string") message = detail;
      } catch {
        // The body is not JSON: keep the general message.
      }
      reject(new ApiError(message));
    };
    request.send(file);
  });
}
