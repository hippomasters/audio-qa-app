from __future__ import annotations

import logging
import sqlite3
from pathlib import Path

from audioqa.retrieval import Chunk, Store
from audioqa.retrieval.embed import SPECS

from .database import clean_once, empty_log

log = logging.getLogger(__name__)
EMBEDDER = SPECS["harrier-0.6b"]
CHUNKER = "turn500_o2"
PASSAGE_WORDS = 500


class LibraryIndex(Store):
    def __init__(self, path: Path | str, dim: int = EMBEDDER.dim):
        self.db = None
        try:
            super().__init__(str(path), dim)
            self.db.execute("PRAGMA busy_timeout=30000")
            self.db.execute("PRAGMA journal_mode=WAL")
            self.db.execute("PRAGMA secure_delete=ON")
            self.db.execute("CREATE TABLE IF NOT EXISTS indexed_texts(chunk_id TEXT PRIMARY KEY, text TEXT NOT NULL)")
            self.db.commit()
            self._shrink_vectors()
        except Exception:
            if self.db is not None:
                self.db.close()
            raise

    def _has_large_blocks(self) -> bool:
        return "chunk_size" not in self.db.execute("SELECT sql FROM sqlite_master WHERE name='chunks_vec'").fetchone()[0]

    def _shrink_vectors(self) -> None:
        if not self._has_large_blocks():
            return
        try:
            with self.db:
                self.db.execute("BEGIN IMMEDIATE")
                if self._has_large_blocks():
                    rows = self.db.execute("SELECT rowid, recording_id, embedding FROM chunks_vec "
                                           "WHERE rowid IN (SELECT rowid FROM chunks)").fetchall()
                    self.db.execute("DROP TABLE chunks_vec")
                    self._create_vectors()
                    self.db.executemany("INSERT INTO chunks_vec(rowid, recording_id, embedding) VALUES (?,?,?)", rows)
        except sqlite3.OperationalError:
            log.warning("the vectors of the search index keep their old layout", exc_info=True)

    def recording_ids(self) -> set[str]:
        return {r[0] for r in self.db.execute("SELECT id FROM recordings UNION SELECT recording_id FROM chunks")}

    def is_current(self, recording_id: str) -> bool:
        words = "length(trim(text)) - length(replace(trim(text), ' ', '')) + 1"
        count, longest = self.db.execute(f"SELECT count(*), max({words}) FROM chunks WHERE recording_id=?", (recording_id,)).fetchone()
        return count > 0 and longest <= PASSAGE_WORDS

    def _remove(self, recording_id: str) -> bool:
        rows = self.db.execute("SELECT c.rowid, c.id, t.text FROM chunks c JOIN indexed_texts t ON t.chunk_id=c.id WHERE c.recording_id=?",
                               (recording_id,)).fetchall()
        for rowid, chunk_id, text in rows:
            self.db.execute("INSERT INTO chunks_fts(chunks_fts, rowid, text) VALUES ('delete', ?, ?)", (rowid, text))
            self.db.execute("DELETE FROM chunks_vec WHERE rowid=?", (rowid,))
            self.db.execute("DELETE FROM indexed_texts WHERE chunk_id=?", (chunk_id,))
        removed = self.db.execute("DELETE FROM chunks WHERE recording_id=?", (recording_id,)).rowcount > 0
        self.db.execute("DELETE FROM recordings WHERE id=?", (recording_id,))
        return removed

    def _rebuild_keywords(self, db: sqlite3.Connection) -> None:
        db.execute("INSERT INTO chunks_fts(chunks_fts) VALUES ('delete-all')")
        db.execute("INSERT INTO chunks_fts(rowid, text) SELECT c.rowid, coalesce(t.text, c.text) FROM chunks c "
                   "LEFT JOIN indexed_texts t ON t.chunk_id=c.id")

    def _repair(self, db: sqlite3.Connection) -> None:
        db.execute("DELETE FROM indexed_texts WHERE chunk_id NOT IN (SELECT id FROM chunks)")
        known = {r[0] for r in db.execute("SELECT rowid FROM chunks")}
        lost = [r for r in db.execute("SELECT rowid FROM chunks_vec").fetchall() if r[0] not in known]
        db.executemany("DELETE FROM chunks_vec WHERE rowid=?", lost)
        self._rebuild_keywords(db)

    def clean(self) -> None:
        clean_once(self.db, self._repair)

    def remove_recording(self, recording_id: str) -> None:
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            if self._remove(recording_id):
                self._rebuild_keywords(self.db)
        empty_log(self.db)

    def replace_recording(self, recording_id: str, name: str, duration_s: float, chunks: list[Chunk], embeddings, texts: list[str]) -> None:
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            self._remove(recording_id)
            self.add_recording(recording_id, name, duration_s)
            self.db.executemany("INSERT INTO indexed_texts VALUES (?,?)", [(c.id, t) for c, t in zip(chunks, texts, strict=True)])
            self.add_chunks(chunks, embeddings, texts)
