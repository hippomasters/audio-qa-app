"""SQLite metadata store: recordings, segments, chunks, speaker names, jobs, chats."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS recordings (
    id TEXT PRIMARY KEY, filename TEXT NOT NULL, duration REAL, language TEXT,
    status TEXT NOT NULL, diarization TEXT, asr_model TEXT, timings TEXT,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS segments (
    recording_id TEXT NOT NULL, id INTEGER NOT NULL, speaker TEXT NOT NULL,
    start REAL NOT NULL, "end" REAL NOT NULL, text TEXT NOT NULL,
    PRIMARY KEY (recording_id, id)
);
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY, recording_id TEXT NOT NULL, idx INTEGER NOT NULL,
    start REAL NOT NULL, "end" REAL NOT NULL, speakers TEXT NOT NULL,
    segment_ids TEXT NOT NULL, text TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_rec ON chunks(recording_id);
CREATE TABLE IF NOT EXISTS speakers (
    recording_id TEXT NOT NULL, label TEXT NOT NULL, name TEXT NOT NULL,
    PRIMARY KEY (recording_id, label)
);
CREATE TABLE IF NOT EXISTS chats (
    id INTEGER PRIMARY KEY AUTOINCREMENT, created_at REAL NOT NULL, question TEXT NOT NULL,
    recording_ids TEXT, result TEXT NOT NULL
);
"""


class Library:
    def __init__(self, path: str | Path):
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        with self._conn() as c:
            c.executescript(SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(self.path, timeout=30)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA foreign_keys=ON")
            self._local.conn = conn
        return conn

    # -- recordings -----------------------------------------------------------------------
    def upsert_recording(self, rec_id: str, filename: str, **fields) -> None:
        with self._conn() as c:
            c.execute(
                "INSERT INTO recordings(id, filename, status, created_at) VALUES(?,?,?,?) "
                "ON CONFLICT(id) DO UPDATE SET filename=excluded.filename",
                (rec_id, filename, fields.pop("status", "processing"), time.time()),
            )
            for key, value in fields.items():
                if key not in {"duration", "language", "status", "diarization", "asr_model", "timings"}:
                    raise KeyError(key)
                if isinstance(value, dict | list):
                    value = json.dumps(value)
                c.execute(f"UPDATE recordings SET {key}=? WHERE id=?", (value, rec_id))

    def get_recording(self, rec_id: str) -> dict | None:
        row = self._conn().execute("SELECT * FROM recordings WHERE id=?", (rec_id,)).fetchone()
        return self._rec(row) if row else None

    def list_recordings(self) -> list[dict]:
        rows = self._conn().execute("SELECT * FROM recordings ORDER BY created_at DESC").fetchall()
        return [self._rec(r) for r in rows]

    def _rec(self, row: sqlite3.Row) -> dict:
        d = dict(row)
        d["timings"] = json.loads(d["timings"]) if d.get("timings") else {}
        d["speakers"] = self.speaker_names(d["id"])
        d["num_segments"] = self._conn().execute(
            "SELECT COUNT(*) FROM segments WHERE recording_id=?", (d["id"],)).fetchone()[0]
        return d

    def delete_recording(self, rec_id: str) -> list[str]:
        """Delete all rows of a recording; return its chunk ids (for the vector store)."""
        with self._conn() as c:
            ids = [r[0] for r in c.execute("SELECT chunk_id FROM chunks WHERE recording_id=?", (rec_id,))]
            for table in ("segments", "chunks", "speakers"):
                c.execute(f"DELETE FROM {table} WHERE recording_id=?", (rec_id,))
            c.execute("DELETE FROM recordings WHERE id=?", (rec_id,))
        return ids

    # -- transcript -----------------------------------------------------------------------
    def save_transcript(self, rec_id: str, segments: list[dict], chunks: list[dict]) -> None:
        with self._conn() as c:
            c.execute("DELETE FROM segments WHERE recording_id=?", (rec_id,))
            c.execute("DELETE FROM chunks WHERE recording_id=?", (rec_id,))
            c.executemany(
                'INSERT INTO segments(recording_id, id, speaker, start, "end", text) VALUES(?,?,?,?,?,?)',
                [(rec_id, s["id"], s["speaker"], s["start"], s["end"], s["text"]) for s in segments],
            )
            c.executemany(
                'INSERT INTO chunks(chunk_id, recording_id, idx, start, "end", speakers, segment_ids, text) '
                "VALUES(?,?,?,?,?,?,?,?)",
                [(k["chunk_id"], rec_id, k["idx"], k["start"], k["end"], json.dumps(k["speakers"]),
                  json.dumps(k["segment_ids"]), k["text"]) for k in chunks],
            )
            for label in sorted({s["speaker"] for s in segments}):
                c.execute(
                    "INSERT OR IGNORE INTO speakers(recording_id, label, name) VALUES(?,?,?)",
                    (rec_id, label, label),
                )

    def segments(self, rec_id: str) -> list[dict]:
        rows = self._conn().execute(
            'SELECT id, speaker, start, "end", text FROM segments WHERE recording_id=? ORDER BY id', (rec_id,)
        ).fetchall()
        return [dict(r) for r in rows]

    def chunks(self, recording_ids: list[str] | None = None) -> list[dict]:
        sql = 'SELECT * FROM chunks'
        args: tuple = ()
        if recording_ids:
            sql += f" WHERE recording_id IN ({','.join('?' * len(recording_ids))})"
            args = tuple(recording_ids)
        rows = self._conn().execute(sql + " ORDER BY recording_id, idx", args).fetchall()
        return [self._chunk(r) for r in rows]

    def chunks_by_id(self, chunk_ids: list[str]) -> dict[str, dict]:
        if not chunk_ids:
            return {}
        rows = self._conn().execute(
            f"SELECT * FROM chunks WHERE chunk_id IN ({','.join('?' * len(chunk_ids))})", tuple(chunk_ids)
        ).fetchall()
        return {r["chunk_id"]: self._chunk(r) for r in rows}

    @staticmethod
    def _chunk(row: sqlite3.Row) -> dict:
        d = dict(row)
        d["speakers"] = json.loads(d["speakers"])
        d["segment_ids"] = json.loads(d["segment_ids"])
        return d

    # -- speakers -------------------------------------------------------------------------
    def speaker_names(self, rec_id: str) -> dict[str, str]:
        rows = self._conn().execute(
            "SELECT label, name FROM speakers WHERE recording_id=? ORDER BY label", (rec_id,)).fetchall()
        return {r["label"]: r["name"] for r in rows}

    def rename_speaker(self, rec_id: str, label: str, name: str) -> bool:
        with self._conn() as c:
            cur = c.execute("UPDATE speakers SET name=? WHERE recording_id=? AND label=?", (name, rec_id, label))
        return cur.rowcount > 0

    # -- chats ----------------------------------------------------------------------------
    def add_chat(self, question: str, recording_ids: list[str] | None, result: dict) -> int:
        with self._conn() as c:
            cur = c.execute(
                "INSERT INTO chats(created_at, question, recording_ids, result) VALUES(?,?,?,?)",
                (time.time(), question, json.dumps(recording_ids), json.dumps(result)),
            )
        return int(cur.lastrowid)

    def chats(self, limit: int = 100) -> list[dict]:
        rows = self._conn().execute("SELECT * FROM chats ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["recording_ids"] = json.loads(d["recording_ids"]) if d["recording_ids"] else None
            d["result"] = json.loads(d["result"])
            out.append(d)
        return out
