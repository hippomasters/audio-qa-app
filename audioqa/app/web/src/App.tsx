import { useQuery } from "@tanstack/react-query";
import { type DragEvent, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api, ApiError } from "./api";
import { Conversation } from "./components/Conversation";
import { Header } from "./components/Header";
import { Welcome } from "./components/Imports";
import { Notice } from "./components/Notice";
import { ProblemScreen, SetupScreen, StoppedScreen, UnsupportedScreen } from "./components/Screens";
import { TranscriptPanel, type TranscriptView } from "./components/TranscriptPanel";
import { type Added, useLive } from "./live";
import { pinSelection, useSelection } from "./selection";
import { useUploads } from "./uploads";

export function App() {
  const [selected, select] = useSelection();
  const [view, setView] = useState<TranscriptView | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const showError = useCallback((e: unknown) => setNotice(e instanceof ApiError ? e.message : "Something went wrong. Try again."), []);

  const onAdded = useCallback(
    (event: Added) => {
      if (event.duplicate) setNotice(`${event.name} is already in your library.`);
      select((current) => (current === null || event.duplicate ? event.recording_id : current));
    },
    [select],
  );
  const { connection, progress } = useLive(onAdded);
  const state = useQuery({ queryKey: ["state"], queryFn: api.state });
  const library = useQuery({ queryKey: ["library"], queryFn: api.library });
  const { uploads, add } = useUploads(showError);

  const recordings = useMemo(() => library.data?.recordings ?? [], [library.data]);
  const current = recordings.find((r) => r.id === selected) ?? recordings[0] ?? null;
  const currentId = current?.id;
  useEffect(() => {
    if (currentId) pinSelection(currentId);
  }, [currentId]);

  if (connection === "closed") return <StoppedScreen />;
  if (state.data?.problem && !library.data) return <ProblemScreen message={state.data.problem} />;
  if (!state.data || !library.data) {
    const failed = state.isError || library.isError || connection === "lost";
    return failed ? <StoppedScreen unexpected /> : <main className="screen" aria-busy="true" />;
  }
  if (!state.data.gpu.supported) return <UnsupportedScreen message={state.data.gpu.message ?? ""} />;
  if (state.data.setup.status !== "ready") return <SetupScreen setup={state.data.setup} onError={showError} notice={notice} />;

  return (
    <DropArea onFiles={add}>
      <Header
        recordings={recordings}
        current={current}
        imports={library.data.imports}
        uploads={uploads}
        progress={progress}
        transcriptOpen={view !== null}
        onSelect={(id) => {
          select(id);
          setView((v) => v && { recordingId: id });
        }}
        onFiles={add}
        onToggleTranscript={() => setView((v) => (v || !current ? null : { recordingId: current.id }))}
        onDeleted={(id) => setView((v) => (v?.recordingId === id ? null : v))}
        onError={showError}
      />
      {connection === "lost" && (
        <p className="banner" role="status">
          The connection to Audio Q&amp;A is lost. Trying again. If this stays, open Audio Q&amp;A from the applications menu.
        </p>
      )}
      {connection !== "lost" && state.data.problem && (
        <p className="banner" role="alert">
          {state.data.problem}
        </p>
      )}
      <div className={view ? "workspace with-transcript" : "workspace"}>
        {current ? (
          <Conversation
            key={current.id}
            recording={current}
            recordings={recordings}
            imports={library.data.imports}
            progress={progress}
            onShow={setView}
            onError={showError}
          />
        ) : (
          <Welcome imports={library.data.imports} uploads={uploads} progress={progress} onFiles={add} onError={showError} />
        )}
        {view && <TranscriptPanel key={view.recordingId} view={view} onClose={() => setView(null)} onError={showError} />}
      </div>
      {notice && <Notice message={notice} onClose={() => setNotice(null)} />}
    </DropArea>
  );
}

function DropArea({ onFiles, children }: { onFiles: (files: File[]) => void; children: React.ReactNode }) {
  const [over, setOver] = useState(false);
  const depth = useRef(0);
  const hasFiles = (e: DragEvent) => e.dataTransfer.types.includes("Files");

  useEffect(() => {
    // A file that misses the drop area must not replace the page.
    const block = (e: globalThis.DragEvent) => e.preventDefault();
    window.addEventListener("dragover", block);
    window.addEventListener("drop", block);
    return () => {
      window.removeEventListener("dragover", block);
      window.removeEventListener("drop", block);
    };
  }, []);

  return (
    <div
      className="app"
      onDragEnter={(e) => {
        if (!hasFiles(e)) return;
        depth.current += 1;
        setOver(true);
      }}
      onDragLeave={(e) => {
        if (!hasFiles(e)) return;
        depth.current -= 1;
        if (depth.current === 0) setOver(false);
      }}
      onDrop={(e) => {
        if (!hasFiles(e)) return;
        depth.current = 0;
        setOver(false);
        onFiles([...e.dataTransfer.files]);
      }}
    >
      {children}
      {over && <div className="drop-overlay">Drop the files to add them</div>}
    </div>
  );
}
