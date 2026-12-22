"""Application database: recordings, transcripts, speaker names, imports, questions and answers.

Every operation opens its own connection, so any thread may call any method. SQLite runs in WAL mode.
"""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
import zlib
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from audioqa.transcript import Transcript

MIGRATIONS = [
    """
    CREATE TABLE recordings(
      id TEXT PRIMARY KEY, name TEXT NOT NULL, duration_s REAL NOT NULL, created_at REAL NOT NULL,
      peaks TEXT NOT NULL, transcript BLOB NOT NULL);
    CREATE TABLE speaker_names(
      recording_id TEXT NOT NULL REFERENCES recordings(id) ON DELETE CASCADE,
      speaker TEXT NOT NULL, name TEXT NOT NULL, PRIMARY KEY(recording_id, speaker));
    CREATE TABLE imports(
      id TEXT PRIMARY KEY, name TEXT NOT NULL, path TEXT NOT NULL, status TEXT NOT NULL,
      error TEXT, created_at REAL NOT NULL);
    CREATE TABLE questions(
      id TEXT PRIMARY KEY, recording_id TEXT NOT NULL REFERENCES recordings(id) ON DELETE CASCADE,
      question TEXT NOT NULL, status TEXT NOT NULL, outcome TEXT, answer TEXT, error TEXT,
      timings TEXT, created_at REAL NOT NULL);
    CREATE INDEX questions_recording ON questions(recording_id, created_at);
    CREATE TABLE question_scope(
      question_id TEXT NOT NULL REFERENCES questions(id) ON DELETE CASCADE,
      recording_id TEXT NOT NULL REFERENCES recordings(id) ON DELETE CASCADE,
      PRIMARY KEY(question_id, recording_id));
    CREATE TABLE citations(
      question_id TEXT NOT NULL REFERENCES questions(id) ON DELETE CASCADE, position INTEGER NOT NULL,
      recording_id TEXT NOT NULL REFERENCES recordings(id) ON DELETE CASCADE,
      play_from REAL NOT NULL, passage_start REAL NOT NULL, passage_end REAL NOT NULL, lines TEXT NOT NULL,
      PRIMARY KEY(question_id, position));
    CREATE TABLE stage_costs(stage TEXT PRIMARY KEY, cost REAL NOT NULL);
    """,
]


class Database:
    def __init__(self, path: Path):
        self.path = Path(path)
        with self._connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version > len(MIGRATIONS):
                raise RuntimeError("The library was made by a newer version of Audio Q&A. Install the latest version to open it.")
            for number, script in enumerate(MIGRATIONS[version:], start=version + 1):
                db.executescript(f"BEGIN; {script} PRAGMA user_version={number}; COMMIT;")

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    # ---- recordings
    def add_recording(self, transcript: Transcript, peaks: list[float], costs: dict[str, float] | None = None,
                      import_id: str | None = None) -> None:
        """Store a finished recording. In the same step its import disappears and the learned stage costs are saved."""
        blob = zlib.compress(transcript.to_json(indent=None).encode())
        with self._connect() as db:
            db.execute("INSERT OR IGNORE INTO recordings VALUES (?,?,?,?,?,?)",
                       (transcript.recording_id, transcript.name, transcript.duration_s, time.time(), json.dumps(peaks), blob))
            db.executemany("INSERT OR REPLACE INTO stage_costs VALUES (?,?)", list((costs or {}).items()))
            db.execute("DELETE FROM imports WHERE id=?", (import_id,))

    def recordings(self) -> list[dict]:
        with self._connect() as db:
            rows = db.execute("SELECT id, name, duration_s, created_at FROM recordings ORDER BY created_at DESC, id").fetchall()
        return [dict(r) for r in rows]

    def recording(self, recording_id: str) -> dict | None:
        with self._connect() as db:
            row = db.execute("SELECT id, name, duration_s, created_at, peaks FROM recordings WHERE id=?", (recording_id,)).fetchone()
        return {**dict(row), "peaks": json.loads(row["peaks"])} if row else None

    def transcript(self, recording_id: str) -> Transcript | None:
        with self._connect() as db:
            row = db.execute("SELECT transcript FROM recordings WHERE id=?", (recording_id,)).fetchone()
        return Transcript.from_json(zlib.decompress(row["transcript"]).decode()) if row else None

    def delete_recording(self, recording_id: str) -> None:
        """Delete the recording, every question about it, every answer that cites it and every open question that includes it."""
        with self._connect() as db:
            db.execute("DELETE FROM questions WHERE id IN (SELECT question_id FROM citations WHERE recording_id=?)", (recording_id,))
            db.execute("DELETE FROM questions WHERE status!='done' AND id IN (SELECT question_id FROM question_scope WHERE recording_id=?)",
                       (recording_id,))
            db.execute("DELETE FROM recordings WHERE id=?", (recording_id,))

    def speaker_names(self, recording_id: str) -> dict[str, str]:
        with self._connect() as db:
            rows = db.execute("SELECT speaker, name FROM speaker_names WHERE recording_id=?", (recording_id,)).fetchall()
        return {r["speaker"]: r["name"] for r in rows}

    def set_speaker_name(self, recording_id: str, speaker: str, name: str) -> None:
        """An empty name restores the default label."""
        with self._connect() as db:
            if name:
                db.execute("INSERT OR REPLACE INTO speaker_names VALUES (?,?,?)", (recording_id, speaker, name))
            else:
                db.execute("DELETE FROM speaker_names WHERE recording_id=? AND speaker=?", (recording_id, speaker))

    # ---- imports
    def add_import(self, import_id: str, name: str, path: Path) -> None:
        with self._connect() as db:
            db.execute("INSERT INTO imports VALUES (?,?,?,'queued',NULL,?)", (import_id, name, str(path), time.time()))

    def imports(self) -> list[dict]:
        with self._connect() as db:
            rows = db.execute("SELECT id, name, status, error, created_at FROM imports ORDER BY created_at, id").fetchall()
        return [dict(r) for r in rows]

    def import_paths(self) -> list[str]:
        with self._connect() as db:
            return [r["path"] for r in db.execute("SELECT path FROM imports")]

    def import_(self, import_id: str) -> dict | None:
        with self._connect() as db:
            row = db.execute("SELECT * FROM imports WHERE id=?", (import_id,)).fetchone()
        return dict(row) if row else None

    def set_import(self, import_id: str, status: str, error: str | None = None) -> None:
        with self._connect() as db:
            db.execute("UPDATE imports SET status=?, error=? WHERE id=?", (status, error, import_id))

    def delete_import(self, import_id: str) -> None:
        with self._connect() as db:
            db.execute("DELETE FROM imports WHERE id=?", (import_id,))

    def next_import(self) -> dict | None:
        with self._connect() as db:
            row = db.execute("SELECT * FROM imports WHERE status='queued' ORDER BY created_at, id LIMIT 1").fetchone()
        return dict(row) if row else None

    # ---- questions
    def add_question(self, recording_id: str, question: str, scope: list[str]) -> str:
        question_id = uuid.uuid4().hex
        with self._connect() as db:
            db.execute("INSERT INTO questions(id, recording_id, question, status, created_at) VALUES (?,?,?,'queued',?)",
                       (question_id, recording_id, question, time.time()))
            db.executemany("INSERT INTO question_scope VALUES (?,?)", [(question_id, r) for r in dict.fromkeys(scope)])
        return question_id

    @staticmethod
    def _question(db: sqlite3.Connection, row: sqlite3.Row) -> dict:
        out = dict(row)
        out["timings"] = json.loads(row["timings"]) if row["timings"] else None
        scope = db.execute("SELECT recording_id FROM question_scope WHERE question_id=? ORDER BY rowid", (row["id"],))
        out["scope"] = [r["recording_id"] for r in scope]
        cites = db.execute("SELECT recording_id, play_from, passage_start, passage_end, lines FROM citations WHERE question_id=? "
                           "ORDER BY position", (row["id"],))
        out["citations"] = [{**dict(c), "lines": json.loads(c["lines"])} for c in cites]
        return out

    def questions(self, recording_id: str) -> list[dict]:
        with self._connect() as db:
            rows = db.execute("SELECT * FROM questions WHERE recording_id=? ORDER BY created_at, id", (recording_id,)).fetchall()
            return [self._question(db, r) for r in rows]

    def question(self, question_id: str) -> dict | None:
        with self._connect() as db:
            row = db.execute("SELECT * FROM questions WHERE id=?", (question_id,)).fetchone()
            return self._question(db, row) if row else None

    def next_question(self) -> dict | None:
        with self._connect() as db:
            row = db.execute("SELECT * FROM questions WHERE status='queued' ORDER BY created_at, id LIMIT 1").fetchone()
            return self._question(db, row) if row else None

    def set_question(self, question_id: str, status: str, error: str | None = None) -> None:
        with self._connect() as db:
            db.execute("UPDATE questions SET status=?, error=? WHERE id=?", (status, error, question_id))

    def answer_question(self, question_id: str, outcome: str, answer: str, citations: list[dict], timings: dict) -> None:
        with self._connect() as db:
            changed = db.execute("UPDATE questions SET status='done', outcome=?, answer=?, error=NULL, timings=? WHERE id=?",
                                 (outcome, answer, json.dumps(timings), question_id)).rowcount
            if changed:
                db.executemany("INSERT INTO citations VALUES (?,?,?,?,?,?,?)", [
                    (question_id, i, c["recording_id"], c["play_from"], c["passage_start"], c["passage_end"], json.dumps(c["lines"]))
                    for i, c in enumerate(citations)])

    def delete_question(self, question_id: str) -> None:
        with self._connect() as db:
            db.execute("DELETE FROM questions WHERE id=?", (question_id,))

    # ---- service state
    def requeue_interrupted(self) -> None:
        """Work that was running when the application stopped starts again."""
        with self._connect() as db:
            db.execute("UPDATE imports SET status='queued' WHERE status='running'")
            db.execute("UPDATE questions SET status='queued' WHERE status='running'")

    def stage_costs(self) -> dict[str, float]:
        with self._connect() as db:
            return {r["stage"]: r["cost"] for r in db.execute("SELECT stage, cost FROM stage_costs")}
