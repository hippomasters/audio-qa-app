"""The pipeline's search index with the two operations an application needs: replace and remove a recording."""

from __future__ import annotations

from pathlib import Path

from audioqa.retrieval import Chunk, Store
from audioqa.retrieval.embed import SPECS

EMBEDDER = SPECS["harrier-0.6b"]


class LibraryIndex(Store):
    """``Store`` plus a copy of each indexed text.

    The keyword index does not keep its text (FTS5 external content) and can only delete an entry when it
    gets the exact text again. That text has a header, so it is not the text in ``chunks``.
    """

    def __init__(self, path: Path | str, dim: int = EMBEDDER.dim):
        super().__init__(str(path), dim)
        self.db.execute("PRAGMA busy_timeout=30000")
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("CREATE TABLE IF NOT EXISTS indexed_texts(chunk_id TEXT PRIMARY KEY, text TEXT NOT NULL)")
        self.db.commit()

    def _remove(self, recording_id: str) -> None:
        rows = self.db.execute("SELECT c.rowid, c.id, t.text FROM chunks c JOIN indexed_texts t ON t.chunk_id=c.id WHERE c.recording_id=?",
                               (recording_id,)).fetchall()
        for rowid, chunk_id, text in rows:
            self.db.execute("INSERT INTO chunks_fts(chunks_fts, rowid, text) VALUES ('delete', ?, ?)", (rowid, text))
            self.db.execute("DELETE FROM chunks_vec WHERE rowid=?", (rowid,))
            self.db.execute("DELETE FROM indexed_texts WHERE chunk_id=?", (chunk_id,))
        self.db.execute("DELETE FROM chunks WHERE recording_id=?", (recording_id,))
        self.db.execute("DELETE FROM recordings WHERE id=?", (recording_id,))

    def remove_recording(self, recording_id: str) -> None:
        with self.db:
            self._remove(recording_id)

    def replace_recording(self, recording_id: str, name: str, duration_s: float, chunks: list[Chunk], embeddings, texts: list[str]) -> None:
        """Write one recording in one transaction. A second call with the same recording gives the same index."""
        with self.db:
            self._remove(recording_id)
            self.add_recording(recording_id, name, duration_s)
            self.db.executemany("INSERT INTO indexed_texts VALUES (?,?)", [(c.id, t) for c, t in zip(chunks, texts, strict=True)])
            self.add_chunks(chunks, embeddings, texts)
