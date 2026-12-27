from __future__ import annotations

import json
import re
import sqlite3
import time
import uuid
import zlib
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

from audioqa.transcript import Transcript

from .errors import StartError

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
    "ALTER TABLE recordings ADD COLUMN warning TEXT;",
    """
    ALTER TABLE recordings ADD COLUMN suggested INTEGER NOT NULL DEFAULT 0;
    CREATE TABLE suggestions(
      recording_id TEXT NOT NULL REFERENCES recordings(id) ON DELETE CASCADE, position INTEGER NOT NULL,
      question TEXT NOT NULL, state TEXT NOT NULL, PRIMARY KEY(recording_id, position));
    CREATE TABLE notes(
      id TEXT PRIMARY KEY, recording_id TEXT NOT NULL REFERENCES recordings(id) ON DELETE CASCADE,
      question TEXT, speaker TEXT, text TEXT NOT NULL, clips TEXT NOT NULL, created_at REAL NOT NULL);
    CREATE INDEX notes_recording ON notes(recording_id, created_at);
    CREATE VIRTUAL TABLE lines USING fts5(
      text, recording_id UNINDEXED, position UNINDEXED, start UNINDEXED, speaker UNINDEXED, tokenize='unicode61');
    """,
]
SUGGESTIONS = 3
SEARCH_LIMIT = 200
CLEANED = 1


def empty_log(db: sqlite3.Connection) -> bool:
    try:
        return not db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0]
    except sqlite3.OperationalError:
        return False


def clean_once(db: sqlite3.Connection, rebuild: Callable[[sqlite3.Connection], None]) -> None:
    if db.execute("PRAGMA application_id").fetchone()[0] != CLEANED:
        with db:
            rebuild(db)
        db.execute("VACUUM")
        if empty_log(db):
            db.execute(f"PRAGMA application_id={CLEANED}")
    empty_log(db)


def rebuild_lines(db: sqlite3.Connection) -> None:
    db.execute("INSERT INTO lines(lines) VALUES ('rebuild')")


class Database:
    def __init__(self, path: Path):
        self.path = Path(path)
        with self._connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version > len(MIGRATIONS):
                raise StartError("The library was made by a newer version of Audio Q&A. Install the latest version to open it.")
            for number, script in enumerate(MIGRATIONS[version:], start=version + 1):
                db.executescript(f"BEGIN; {script} PRAGMA user_version={number}; COMMIT;")
        self._index_old_lines()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA secure_delete=ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    def clean(self) -> None:
        with self._connect() as db:
            clean_once(db, rebuild_lines)

    def _empty_log(self) -> None:
        with self._connect() as db:
            empty_log(db)

    def add_recording(self, transcript: Transcript, peaks: list[float], costs: dict[str, float] | None = None,
                      import_id: str | None = None, warning: str | None = None) -> None:
        blob = zlib.compress(transcript.to_json(indent=None).encode())
        with self._connect() as db:
            db.execute("INSERT OR IGNORE INTO recordings(id, name, duration_s, created_at, peaks, transcript, warning) "
                       "VALUES (?,?,?,?,?,?,?)",
                       (transcript.recording_id, transcript.name, transcript.duration_s, time.time(), json.dumps(peaks), blob, warning))
            self._write_lines(db, transcript)
            db.executemany("INSERT OR REPLACE INTO stage_costs VALUES (?,?)", list((costs or {}).items()))
            db.execute("DELETE FROM imports WHERE id=?", (import_id,))

    @staticmethod
    def _write_lines(db: sqlite3.Connection, transcript: Transcript) -> None:
        db.execute("DELETE FROM lines WHERE recording_id=?", (transcript.recording_id,))
        db.executemany("INSERT INTO lines(text, recording_id, position, start, speaker) VALUES (?,?,?,?,?)",
                       [(s.text, transcript.recording_id, i, s.start, s.speaker) for i, s in enumerate(transcript.segments)])

    def _index_old_lines(self) -> None:
        with self._connect() as db:
            done = {r[0] for r in db.execute("SELECT DISTINCT recording_id FROM lines")}
            missing = [r["id"] for r in db.execute("SELECT id FROM recordings") if r["id"] not in done]
        for recording_id in missing:
            transcript = self.transcript(recording_id)
            with self._connect() as db:
                self._write_lines(db, transcript)

    def rename_recording(self, recording_id: str, name: str) -> None:
        with self._connect() as db:
            db.execute("UPDATE recordings SET name=? WHERE id=?", (name, recording_id))

    def change_transcript(self, transcript: Transcript) -> None:
        blob = zlib.compress(transcript.to_json(indent=None).encode())
        with self._connect() as db:
            db.execute("UPDATE recordings SET transcript=? WHERE id=?", (blob, transcript.recording_id))
            self._write_lines(db, transcript)
            rebuild_lines(db)
        self._empty_log()

    def search(self, text: str) -> list[dict]:
        words = re.findall(r"\w+", text)
        if not words:
            return []
        with self._connect() as db:
            rows = db.execute("SELECT l.recording_id, r.name AS recording, l.start, l.speaker, l.text, "
                              "highlight(lines, 0, char(2), char(3)) AS marked FROM lines l "
                              "JOIN recordings r ON r.id=l.recording_id WHERE lines MATCH ? "
                              "ORDER BY r.created_at DESC, r.id, l.position LIMIT ?", (f'"{" ".join(words)}" *', SEARCH_LIMIT)).fetchall()
        found = [dict(r) for r in rows]
        for hit in found:
            pieces = [p.partition("\x03") for p in ("\x03" + hit.pop("marked")).split("\x02")]
            hit["parts"] = [part for said, _, rest in pieces for part in ((said, True), (rest, False)) if part[0]]
        return found

    def recordings(self) -> list[dict]:
        with self._connect() as db:
            rows = db.execute("SELECT id, name, duration_s, created_at, warning FROM recordings ORDER BY created_at DESC, id").fetchall()
        return [dict(r) for r in rows]

    def recording(self, recording_id: str) -> dict | None:
        with self._connect() as db:
            row = db.execute("SELECT id, name, duration_s, created_at, peaks, warning FROM recordings WHERE id=?",
                             (recording_id,)).fetchone()
        return {**dict(row), "peaks": json.loads(row["peaks"])} if row else None

    def transcript(self, recording_id: str) -> Transcript | None:
        with self._connect() as db:
            row = db.execute("SELECT transcript FROM recordings WHERE id=?", (recording_id,)).fetchone()
        return Transcript.from_json(zlib.decompress(row["transcript"]).decode()) if row else None

    def delete_recording(self, recording_id: str) -> None:
        with self._connect() as db:
            db.execute("DELETE FROM questions WHERE id IN (SELECT question_id FROM citations WHERE recording_id=?)", (recording_id,))
            db.execute("DELETE FROM questions WHERE status!='done' AND id IN (SELECT question_id FROM question_scope WHERE recording_id=?)",
                       (recording_id,))
            db.execute("DELETE FROM lines WHERE recording_id=?", (recording_id,))
            db.execute("DELETE FROM recordings WHERE id=?", (recording_id,))
            rebuild_lines(db)
        self._empty_log()

    def speakers(self) -> dict[str, list[str]]:
        found: dict[str, list[str]] = {}
        with self._connect() as db:
            for recording_id, speaker in db.execute("SELECT DISTINCT recording_id, speaker FROM lines"):
                found.setdefault(recording_id, []).append(speaker)
        return found

    def speaker_names(self, recording_id: str) -> dict[str, str]:
        with self._connect() as db:
            rows = db.execute("SELECT speaker, name FROM speaker_names WHERE recording_id=?", (recording_id,)).fetchall()
        return {r["speaker"]: r["name"] for r in rows}

    def set_speaker_name(self, recording_id: str, speaker: str, name: str) -> None:
        with self._connect() as db:
            if name:
                db.execute("INSERT OR REPLACE INTO speaker_names VALUES (?,?,?)", (recording_id, speaker, name))
            else:
                db.execute("DELETE FROM speaker_names WHERE recording_id=? AND speaker=?", (recording_id, speaker))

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
        self._empty_log()

    def next_import(self) -> dict | None:
        with self._connect() as db:
            row = db.execute("SELECT * FROM imports WHERE status='queued' ORDER BY created_at, id LIMIT 1").fetchone()
        return dict(row) if row else None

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
        self._empty_log()

    def requeue_interrupted(self) -> None:
        with self._connect() as db:
            db.execute("UPDATE imports SET status='queued' WHERE status='running'")
            db.execute("UPDATE questions SET status='queued' WHERE status='running'")

    def stage_costs(self) -> dict[str, float]:
        with self._connect() as db:
            return {r["stage"]: r["cost"] for r in db.execute("SELECT stage, cost FROM stage_costs")}

    def notes(self, recording_id: str) -> list[dict]:
        with self._connect() as db:
            rows = db.execute("SELECT id, question, speaker, text, clips FROM notes WHERE recording_id=? ORDER BY created_at, id",
                              (recording_id,)).fetchall()
        return [{**dict(r), "clips": json.loads(r["clips"])} for r in rows]

    def add_note(self, recording_id: str, question: str | None, speaker: str | None, text: str, clips: list[dict]) -> str:
        note_id = uuid.uuid4().hex
        with self._connect() as db:
            db.execute("INSERT INTO notes VALUES (?,?,?,?,?,?,?)",
                       (note_id, recording_id, question, speaker, text, json.dumps(clips), time.time()))
        return note_id

    def delete_note(self, note_id: str) -> str | None:
        with self._connect() as db:
            row = db.execute("SELECT recording_id FROM notes WHERE id=?", (note_id,)).fetchone()
            db.execute("DELETE FROM notes WHERE id=?", (note_id,))
        self._empty_log()
        return row["recording_id"] if row else None

    def suggestions(self, recording_id: str) -> list[str]:
        with self._connect() as db:
            rows = db.execute("SELECT question FROM suggestions WHERE recording_id=? AND state='good' ORDER BY position", (recording_id,))
            return [r["question"] for r in rows]

    def next_without_suggestions(self) -> str | None:
        with self._connect() as db:
            row = db.execute("SELECT id FROM recordings WHERE suggested=0 ORDER BY created_at DESC, id LIMIT 1").fetchone()
        return row["id"] if row else None

    def add_suggestions(self, recording_id: str, questions: list[str]) -> None:
        with self._connect() as db:
            if db.execute("UPDATE recordings SET suggested=1 WHERE id=?", (recording_id,)).rowcount:
                db.executemany("INSERT OR REPLACE INTO suggestions VALUES (?,?,?,'new')",
                               [(recording_id, i, q) for i, q in enumerate(questions)])

    def next_suggestion(self) -> dict | None:
        with self._connect() as db:
            row = db.execute("SELECT s.recording_id, s.position, s.question FROM suggestions s WHERE s.state='new' AND "
                             "(SELECT count(*) FROM suggestions g WHERE g.recording_id=s.recording_id AND g.state='good') < ? "
                             "ORDER BY s.rowid LIMIT 1", (SUGGESTIONS,)).fetchone()
        return dict(row) if row else None

    def set_suggestion(self, recording_id: str, position: int, good: bool) -> None:
        with self._connect() as db:
            db.execute("UPDATE suggestions SET state=? WHERE recording_id=? AND position=?",
                       ("good" if good else "bad", recording_id, position))
