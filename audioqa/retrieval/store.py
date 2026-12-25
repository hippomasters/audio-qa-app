"""SQLite store: chunks, FTS5 keyword index and sqlite-vec vector index in one file."""

from __future__ import annotations

import json
import re
import sqlite3
import unicodedata
from dataclasses import dataclass

import numpy as np

from .chunking import Chunk

STOPWORDS = frozenset(
    "a an and are as at be been but by did do does for from had has have how i in is it its of on or our that the their "
    "there they this to was we were what when where which who whom whose why will with would you your about into than then "
    "so if not no any".split()
)
VECTOR_BLOCK = 16  # sqlite-vec reserves whole blocks per recording and scans them; its default is 1,024 vectors


@dataclass
class Hit:
    chunk_rowid: int
    chunk_id: str
    recording_id: str
    start: float
    end: float
    text: str
    score: float          # method-specific: BM25 (higher = better), cosine similarity, or RRF score
    turns: list[dict]
    scores: dict | None = None  # per-method scores for fused hits


_ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen "
         "eighteen nineteen").split()
_TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
_NUMBERS = {w: n for n, w in enumerate(_ONES)} | {w: 10 * n for n, w in enumerate(_TENS, 2)}


def _number_forms(tokens: list[str]) -> list[str]:
    """The other spelling of the numbers 10 to 99: "twenty five" -> "25", "25" -> "twenty five".

    The speech model writes both forms ("€25", "twenty five Euros"). Smaller numbers stay words in the transcripts.
    """
    out, i = [], 0
    while i < len(tokens):
        n = _NUMBERS.get(tokens[i])
        if n is not None:
            if n >= 20 and i + 1 < len(tokens) and 0 < _NUMBERS.get(tokens[i + 1], 0) < 10:
                i += 1
                n += _NUMBERS[tokens[i]]
            if n >= 10:
                out.append(str(n))
        elif re.fullmatch(r"[1-9][0-9]", tokens[i]):
            n = int(tokens[i])
            out.append(_ONES[n] if n < 20 else _TENS[n // 10 - 2] + (f" {_ONES[n % 10]}" if n % 10 else ""))
        i += 1
    return out


def query_words(question: str) -> list[str]:
    """Words of the question in any script, without possessive endings and contractions ("don't", "they're")."""
    text = re.sub(r"[\u2019\u02bc`]", "'", unicodedata.normalize("NFC", question).lower())
    raw = re.findall(r"[^\W_]+(?:'[^\W_]+)*", text)
    return [re.sub(r"'(s|re|ve|ll|d|m)$", "", w) for w in raw if not w.endswith("n't")]


def fts_query(question: str) -> str | None:
    """Build a safe FTS5 query: content words joined by OR. None when no word remains.

    A name such as O'Brien stays one quoted string: FTS5 splits it at the apostrophe as in the index and searches the
    parts as a phrase.
    """
    tokens = query_words(question)
    words = [w for w in dict.fromkeys(tokens) if w not in STOPWORDS and w not in ("s", "t")]
    words += [n for n in dict.fromkeys(_number_forms(tokens)) if n not in words]
    return " OR ".join(f'"{w}"' for w in words) if words else None


class Store:
    def __init__(self, path: str = ":memory:", dim: int = 1024):
        import sqlite_vec

        self.dim = dim
        self.db = sqlite3.connect(path)
        self.db.enable_load_extension(True)
        sqlite_vec.load(self.db)
        self.db.enable_load_extension(False)
        self._init()

    def _init(self) -> None:
        self.db.executescript(
            f"""
            CREATE TABLE IF NOT EXISTS recordings(id TEXT PRIMARY KEY, name TEXT, duration_s REAL);
            CREATE TABLE IF NOT EXISTS chunks(
              rowid INTEGER PRIMARY KEY, id TEXT UNIQUE, recording_id TEXT NOT NULL REFERENCES recordings(id),
              ordinal INTEGER, start REAL, end REAL, text TEXT, turns_json TEXT);
            CREATE INDEX IF NOT EXISTS chunks_rec ON chunks(recording_id);
            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
              text, content='chunks', content_rowid='rowid', tokenize='porter unicode61');
            """
        )
        self._create_vectors()

    def _create_vectors(self) -> None:
        self.db.execute(f"CREATE VIRTUAL TABLE IF NOT EXISTS chunks_vec USING vec0(recording_id text partition key, "
                        f"embedding float[{self.dim}] distance_metric=cosine, chunk_size={VECTOR_BLOCK})")

    def close(self) -> None:
        self.db.close()

    # ---- write
    def add_recording(self, rec_id: str, name: str, duration_s: float = 0.0) -> None:
        self.db.execute("INSERT OR REPLACE INTO recordings VALUES (?,?,?)", (rec_id, name, duration_s))

    def add_chunks(self, chunks: list[Chunk], embeddings: np.ndarray | None = None, index_texts: list[str] | None = None) -> None:
        """Insert chunks. `index_texts` replaces the chunk text in the keyword index (for example a header)."""
        if embeddings is not None and len(embeddings) != len(chunks):
            raise ValueError("embeddings and chunks differ in length")
        if embeddings is not None and embeddings.shape[1] != self.dim:
            raise ValueError(f"embedding dim {embeddings.shape[1]} != store dim {self.dim}")
        cur = self.db.cursor()
        for i, c in enumerate(chunks):
            cur.execute("INSERT INTO chunks(id,recording_id,ordinal,start,end,text,turns_json) VALUES (?,?,?,?,?,?,?)",
                        (c.id, c.recording_id, c.ordinal, c.start, c.end, c.text, json.dumps(c.turns)))
            rowid = cur.lastrowid
            cur.execute("INSERT INTO chunks_fts(rowid,text) VALUES (?,?)", (rowid, index_texts[i] if index_texts else c.text))
            if embeddings is not None:
                cur.execute("INSERT INTO chunks_vec(rowid,recording_id,embedding) VALUES (?,?,?)",
                            (rowid, c.recording_id, np.asarray(embeddings[i], dtype=np.float32).tobytes()))
        self.db.commit()

    # ---- read
    def count(self, recording_id: str | None = None) -> int:
        if recording_id:
            return self.db.execute("SELECT COUNT(*) FROM chunks WHERE recording_id=?", (recording_id,)).fetchone()[0]
        return self.db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]

    def _hits(self, rows, score_idx_name: str = "score") -> list[Hit]:
        out = []
        for rowid, score in rows:
            r = self.db.execute("SELECT id,recording_id,start,end,text,turns_json FROM chunks WHERE rowid=?", (rowid,)).fetchone()
            out.append(Hit(rowid, r[0], r[1], r[2], r[3], r[4], float(score), json.loads(r[5])))
        return out

    def bm25_search(self, question: str, k: int = 10, recording_ids: list[str] | None = None) -> list[Hit]:
        q = fts_query(question)
        if q is None:
            return []
        sql = "SELECT f.rowid, bm25(chunks_fts) FROM chunks_fts f JOIN chunks c ON c.rowid=f.rowid WHERE chunks_fts MATCH ?"
        args: list = [q]
        if recording_ids:
            sql += f" AND c.recording_id IN ({','.join('?' * len(recording_ids))})"
            args += list(recording_ids)
        sql += " ORDER BY bm25(chunks_fts) LIMIT ?"
        args.append(k)
        rows = [(r, -s) for r, s in self.db.execute(sql, args).fetchall()]  # FTS5 bm25 is negative: lower = better
        return self._hits(rows)

    def dense_search(self, qvec: np.ndarray, k: int = 10, recording_ids: list[str] | None = None) -> list[Hit]:
        blob = np.asarray(qvec, dtype=np.float32).tobytes()
        rows: list[tuple[int, float]] = []
        scopes = recording_ids if recording_ids else [None]
        for rid in scopes:
            if rid is None:
                cur = self.db.execute("SELECT rowid, distance FROM chunks_vec WHERE embedding MATCH ? AND k = ?", (blob, k))
            else:
                cur = self.db.execute("SELECT rowid, distance FROM chunks_vec WHERE embedding MATCH ? AND k = ? AND recording_id = ?",
                                      (blob, k, rid))
            rows += [(r, 1.0 - d) for r, d in cur.fetchall()]  # cosine similarity
        rows.sort(key=lambda x: -x[1])
        return self._hits(rows[:k])

    def disk_bytes(self) -> int:
        pc = self.db.execute("PRAGMA page_count").fetchone()[0]
        ps = self.db.execute("PRAGMA page_size").fetchone()[0]
        return pc * ps
