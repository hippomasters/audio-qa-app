import { useQuery } from "@tanstack/react-query";
import { useVirtualizer } from "@tanstack/react-virtual";
import { ArrowLeft, Download, PencilLine } from "lucide-react";
import { type KeyboardEvent, useEffect, useMemo, useRef, useState } from "react";
import { api, exportUrl, type RecordingDetail } from "../api";
import { indexAt, turns } from "../format";
import { player, usePlayer } from "../player";
import { clipOf, lineAt } from "../spoken";
import { PlayerBar } from "./PlayerBar";
import { Popover } from "./Popover";
import { TranscriptTurn } from "./TranscriptTurn";

interface Props {
  recordingId: string;
  at: number | null;
  onClose: () => void;
  onError: (e: unknown) => void;
}

const USER_SCROLL_MS = 6000;
const SHORTEST_SEARCH = 2;

function useCited(recording: RecordingDetail): Set<number> {
  const questions = useQuery({ queryKey: ["questions", recording.id], queryFn: () => api.questions(recording.id) });
  return useMemo(() => {
    const cited = new Set<number>();
    for (const q of questions.data ?? []) {
      if (q.outcome !== "answered") continue;
      for (const c of q.citations.filter((c) => c.recording_id === recording.id)) {
        const { first, last } = clipOf(c, recording.segments);
        for (let i = first; i <= last; i++) cited.add(i);
      }
    }
    return cited;
  }, [questions.data, recording]);
}

export function Transcript({ recordingId, at, onClose, onError }: Props) {
  const detail = useQuery({ queryKey: ["recording", recordingId], queryFn: () => api.recording(recordingId) });
  return (
    <section className="page" aria-label="Full transcript">
      {detail.data ? (
        <Loaded recording={detail.data} at={at} onClose={onClose} onError={onError} />
      ) : (
        <div className="page-head">
          <BackButton onClose={onClose} />
          {detail.isError && <p className="error">{detail.error.message}</p>}
        </div>
      )}
    </section>
  );
}

export function BackButton({ onClose }: { onClose: () => void }) {
  return (
    <button className="button" onClick={onClose}>
      <ArrowLeft className="icon" /> Back to answers
    </button>
  );
}

function Loaded({ recording, at, onClose, onError }: Omit<Props, "recordingId"> & { recording: RecordingDetail }) {
  const { segments, id } = recording;
  const scroller = useRef<HTMLDivElement>(null);
  const userScrolled = useRef(0);
  const [text, setText] = useState("");
  const [position, setPosition] = useState(0);
  const [correcting, setCorrecting] = useState(false);
  const [editing, setEditing] = useState<number | null>(null);
  const rows = useMemo(() => turns(segments), [segments]);
  const cited = useCited(recording);
  const wanted = text.trim().toLowerCase();
  const found = useMemo(
    () => (wanted.length < SHORTEST_SEARCH ? [] : segments.flatMap((s, i) => (s.text.toLowerCase().includes(wanted) ? [i] : []))),
    [segments, wanted],
  );
  const current = found[position] ?? null;
  const spokenRow = usePlayer((s) =>
    s.playing && s.recordingId === id && lineAt(segments, s.time) >= 0 ? rows.findLastIndex((r) => r.first <= lineAt(segments, s.time)) : -1,
  );
  const list = useVirtualizer({
    count: rows.length,
    getScrollElement: () => scroller.current,
    estimateSize: () => 130,
    overscan: 6,
    getItemKey: (i) => rows[i]?.first ?? i,
  });

  useEffect(() => {
    if (at !== null) list.scrollToIndex(indexAt(rows, at + 0.02), { align: "center" });
  }, [at, rows, list]);
  useEffect(() => {
    if (current !== null) list.scrollToIndex(rows.findLastIndex((r) => r.first <= current), { align: "center" });
  }, [current, rows, list]);
  useEffect(() => {
    if (spokenRow >= 0 && Date.now() - userScrolled.current > USER_SCROLL_MS) list.scrollToIndex(spokenRow, { align: "auto" });
  }, [spokenRow, list]);

  function step(e: KeyboardEvent) {
    if (e.key !== "Enter" || found.length === 0) return;
    e.preventDefault();
    setPosition((position + (e.shiftKey ? found.length - 1 : 1)) % found.length);
  }

  function choose(line: number) {
    const segment = segments[line];
    if (!segment || !window.getSelection()?.isCollapsed) return;
    if (correcting) return setEditing(line);
    const now = player.snapshot();
    if (now.playing && now.recordingId === id && lineAt(segments, now.time) === line) player.stop();
    else player.play(`transcript ${id}`, [{ recordingId: id, start: segment.start, end: Infinity }]);
  }

  async function save(line: number, next: string) {
    setEditing(null);
    if (!next || next === segments[line]?.text) return;
    try {
      await api.correctLine(id, line, next);
    } catch (e) {
      onError(e);
    }
  }

  const status = wanted.length < SHORTEST_SEARCH ? "" : found.length ? `${position + 1} of ${found.length}` : "Nobody says this";
  return (
    <>
      <div className="page-head">
        <BackButton onClose={onClose} />
        <label className="find">
          <input
            autoFocus
            value={text}
            placeholder="Search what was said"
            aria-label="Search what was said"
            onChange={(e) => {
              setText(e.target.value);
              setPosition(0);
            }}
            onKeyDown={step}
          />
          <span role="status">{status}</span>
        </label>
        <button
          className="button"
          aria-pressed={correcting}
          title="Correct words that were misheard"
          onClick={() => {
            setCorrecting(!correcting);
            setEditing(null);
          }}
        >
          <PencilLine className="icon" /> <span>Correct</span>
        </button>
        <Popover
          name="Export"
          align="end"
          className="button"
          label={
            <>
              <Download className="icon" /> <span>Export</span>
            </>
          }
        >
          <ul className="menu">
            <Export href={exportUrl(id, "txt")}>Transcript as text</Export>
            <Export href={exportUrl(id, "srt")}>Subtitles (SRT)</Export>
            <Export href={exportUrl(id, "md")}>Notes as Markdown</Export>
          </ul>
        </Popover>
      </div>
      {correcting && <p className="banner">Choose a line to correct it. Later answers use the corrected words.</p>}
      <div
        ref={scroller}
        className={correcting ? "lines correcting" : "lines"}
        data-recording={id}
        tabIndex={0}
        role="region"
        aria-label="Transcript text"
        onWheel={() => (userScrolled.current = Date.now())}
        onTouchMove={() => (userScrolled.current = Date.now())}
      >
        <div style={{ height: list.getTotalSize(), position: "relative" }}>
          {list.getVirtualItems().map((item) => {
            const turn = rows[item.index];
            return (
              turn && (
                <div key={item.key} ref={list.measureElement} data-index={item.index} className="row-at" style={{ transform: `translateY(${item.start}px)` }}>
                  <TranscriptTurn
                    recording={recording}
                    turn={turn}
                    cited={cited}
                    found={found}
                    current={current}
                    editing={editing}
                    onChoose={choose}
                    onSave={(line, next) => void save(line, next)}
                    onCancel={() => setEditing(null)}
                  />
                </div>
              )
            );
          })}
        </div>
      </div>
      <PlayerBar recording={recording} />
    </>
  );
}

function Export({ href, children }: { href: string; children: string }) {
  return (
    <li>
      <a className="menu-item" href={href} download>
        {children}
      </a>
    </li>
  );
}
