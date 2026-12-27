import { useQuery } from "@tanstack/react-query";
import { useDeferredValue, useState } from "react";
import { api, type SearchHit } from "../api";
import { clock } from "../format";
import { BackButton } from "./Transcript";

interface Props {
  onOpen: (recordingId: string, time: number) => void;
  onClose: () => void;
}

const SHORTEST_SEARCH = 2;
const LIMIT = 200;

export function SearchPage({ onOpen, onClose }: Props) {
  const [text, setText] = useState("");
  const wanted = useDeferredValue(text.trim());
  const ready = wanted.length >= SHORTEST_SEARCH;
  const hits = useQuery({
    queryKey: ["search", wanted],
    queryFn: () => api.search(wanted),
    enabled: ready,
    staleTime: 0,
    placeholderData: (old) => old,
  });
  const groups = new Map<string, SearchHit[]>();
  if (ready) for (const hit of hits.data ?? []) groups.set(hit.recording_id, [...(groups.get(hit.recording_id) ?? []), hit]);
  const count = ready ? (hits.data?.length ?? 0) : 0;
  const status = !ready || !hits.data ? "" : count === 0 ? "Nobody says this" : count === LIMIT ? `First ${LIMIT}` : `${count} found`;

  return (
    <section className="page" aria-label="Search all recordings">
      <div className="page-head">
        <BackButton onClose={onClose} />
        <label className="find">
          <input
            autoFocus
            value={text}
            maxLength={200}
            placeholder="Search in all recordings"
            aria-label="Search in all recordings"
            onChange={(e) => setText(e.target.value)}
          />
          <span role="status">{status}</span>
        </label>
      </div>
      <div className="results">
        {hits.isError && <p className="error">{hits.error.message}</p>}
        {!ready && <p className="lead">Type a word or a few words exactly as somebody said them.</p>}
        {[...groups].map(([id, found]) => (
          <section key={id} aria-label={found[0]?.recording}>
            <h2>{found[0]?.recording}</h2>
            <ul>
              {found.map((h) => (
                <li key={h.start}>
                  <button className="result" onClick={() => onOpen(id, h.start)}>
                    <span className="meta">
                      {h.speaker_name}, <time>{clock(h.start)}</time>
                    </span>
                    <span>{h.parts.map(([part, wasFound], i) => (wasFound ? <em key={i}>{part}</em> : part))}</span>
                  </button>
                </li>
              ))}
            </ul>
          </section>
        ))}
      </div>
    </section>
  );
}
