import { useQuery } from "@tanstack/react-query";
import { type MouseEvent, useCallback, useEffect, useMemo, useState } from "react";
import { flushSync } from "react-dom";
import { api, ApiError, type NewNote, type Recording } from "./api";
import { ClipCutter } from "./components/ClipCutter";
import { Conversation } from "./components/Conversation";
import { DropArea } from "./components/DropArea";
import { Welcome } from "./components/Imports";
import { Menu } from "./components/Menu";
import { Notice } from "./components/Notice";
import { Room } from "./components/Room";
import { ProblemScreen, SetupScreen, StoppedScreen, UnsupportedScreen } from "./components/Screens";
import { SearchPage } from "./components/SearchPage";
import { Settings } from "./components/Settings";
import { Side, type SideView } from "./components/Side";
import { Transcript } from "./components/Transcript";
import { type Added, useLive } from "./live";
import { player, usePlayer } from "./player";
import { isContent } from "./proof";
import { pinSelection, useSelection } from "./selection";
import { useShortcuts } from "./shortcuts";
import { useUploads } from "./uploads";

type Page = { name: "search" } | { name: "transcript"; at: number | null } | null;

export function App() {
  const [selected, select] = useSelection();
  const [page, setPage] = useState<Page>(null);
  const [side, setSide] = useState<SideView | null>(null);
  const [settings, setSettings] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const showError = useCallback((e: unknown) => setNotice(e instanceof ApiError ? e.message : "Something went wrong. Try again."), []);

  const onAdded = useCallback(
    (event: Added) => {
      if (event.duplicate) setNotice(`${event.name} is already in your library.`);
      select((current) => (current === null || event.duplicate ? event.recording_id : current));
    },
    [select],
  );
  const live = useLive(onAdded);
  const state = useQuery({ queryKey: ["state"], queryFn: api.state });
  const library = useQuery({ queryKey: ["library"], queryFn: api.library });
  const { uploads, add } = useUploads(showError);
  const failedAudio = usePlayer((s) => s.failed);

  const recordings = useMemo(() => library.data?.recordings ?? [], [library.data]);
  const current = recordings.find((r) => r.id === selected) ?? recordings[0] ?? null;
  const currentId = current?.id;
  useEffect(() => {
    if (currentId) pinSelection(currentId);
  }, [currentId]);

  const toggleTranscript = () => setPage((p) => (p?.name === "transcript" ? null : { name: "transcript", at: null }));
  const toggleNotes = () => setSide((v) => (v?.tab === "notes" ? null : { tab: "notes" }));
  useShortcuts(currentId !== undefined, {
    "/": () => {
      flushSync(() => setPage(null));
      document.querySelector<HTMLElement>("[data-question]")?.focus();
    },
    " ": () => player.pauseOrResume(),
    t: toggleTranscript,
    n: toggleNotes,
    "ctrl+k": () => setPage({ name: "search" }),
    escape: () => setPage(null),
  });

  if (live.connection === "closed") return <StoppedScreen />;
  if (state.data?.problem && !library.data) return <ProblemScreen message={state.data.problem} />;
  if (!state.data || !library.data) {
    const failed = state.isError || library.isError || live.connection === "lost";
    return failed ? <StoppedScreen unexpected /> : <main className="screen" aria-busy="true" />;
  }
  if (!state.data.gpu.supported) return <UnsupportedScreen message={state.data.gpu.message ?? ""} />;
  if (state.data.setup.status !== "ready") return <SetupScreen setup={state.data.setup} onError={showError} notice={notice} />;

  const { imports } = library.data;
  const early = state.data.progress && { ...state.data.progress, receivedAt: state.dataUpdatedAt };
  const progress = live.progress ?? early;

  async function keep(home: Recording, note: NewNote) {
    try {
      await api.addNote(home.id, note);
      setSide({ tab: "notes" });
    } catch (e) {
      showError(e);
    }
  }

  function show(recordingId: string, at: number) {
    select(recordingId);
    setPage({ name: "transcript", at });
  }

  function chooseWord(e: MouseEvent) {
    const word = (e.target as Element).closest(".quote .w");
    const recordingId = word?.closest("[data-recording]")?.getAttribute("data-recording");
    const text = word?.textContent?.replace(/^[^\p{L}\p{N}€]+|[^\p{L}\p{N}]+$/gu, "") ?? "";
    if (recordingId && isContent(text) && window.getSelection()?.isCollapsed) setSide({ tab: "word", recordingId, word: text });
  }

  const banner =
    live.connection === "lost"
      ? "The connection to Audio Q&A is lost. Trying again. If this stays, open Audio Q&A from the applications menu."
      : (state.data.problem ?? (failedAudio ? "The audio of this recording could not be played." : null));

  return (
    <DropArea onFiles={add}>
      {banner && (
        <p className="banner" role="alert">
          {banner}
        </p>
      )}
      {current ? (
        <div className={side ? "app with-side" : "app"}>
          <Room
            key={current.id}
            recording={current}
            recordings={recordings}
            imports={imports}
            uploads={uploads}
            progress={progress}
            transcriptOpen={page?.name === "transcript"}
            onSelect={(id) => {
              player.stop();
              setPage((p) => (p?.name === "transcript" ? { name: "transcript", at: null } : null));
              setSide((v) => (v?.tab === "word" ? null : v));
              select(id);
            }}
            onFiles={add}
            onTranscript={toggleTranscript}
            onSearch={() => setPage({ name: "search" })}
            onSettings={() => setSettings(true)}
            onError={showError}
          />
          <main className="main" onClick={chooseWord}>
            {!side && !page && (
              <button className="button notes-button" onClick={toggleNotes}>
                Notes
              </button>
            )}
            <div className="under-page" inert={page !== null}>
              <Conversation
                key={current.id}
                recording={current}
                recordings={recordings}
                imports={imports}
                progress={progress}
                onKeep={(note) => void keep(current, note)}
                onShow={show}
                onError={showError}
              />
            </div>
            {page?.name === "transcript" && (
              <Transcript key={current.id} recordingId={current.id} at={page.at} onClose={() => setPage(null)} onError={showError} />
            )}
            {page?.name === "search" && <SearchPage onOpen={show} onClose={() => setPage(null)} />}
          </main>
          {side && <Side recording={current} view={side} onView={setSide} onClose={() => setSide(null)} onError={showError} />}
          <ClipCutter onKeep={(note) => void keep(current, note)} />
        </div>
      ) : (
        <>
          <div className="corner">
            <Menu onSettings={() => setSettings(true)} onError={showError} />
          </div>
          <Welcome imports={imports} uploads={uploads} progress={progress} onFiles={add} onError={showError} />
        </>
      )}
      {settings && <Settings state={state.data} onClose={() => setSettings(false)} onError={showError} />}
      {notice && <Notice message={notice} onClose={() => setNotice(null)} />}
    </DropArea>
  );
}
