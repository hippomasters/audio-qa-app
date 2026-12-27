import shutil
import sqlite3
import threading
import time
import zlib
from contextlib import closing

import numpy as np
import pytest

from audioqa.app.database import MIGRATIONS, Database
from audioqa.app.index import CHUNKER, LibraryIndex
from audioqa.retrieval import CHUNKERS, with_header
from audioqa.transcript import Segment, Transcript, Word

from app_helpers import wait_for

SECRET, KEPT = "qxjz", "wvhf"


def words(tag, count, seed):
    pick = np.random.default_rng(seed).integers(0, 26, (count, 7))
    return [tag + "".join(chr(97 + c) for c in row) for row in pick]


def meeting(rid, tag, lines=400, seed=1):
    vocabulary = words(tag, 4000, seed)
    pick = np.random.default_rng(seed).integers(0, len(vocabulary), (lines, 12))
    texts = [" ".join(vocabulary[i] for i in row) for row in pick]
    return Transcript(rid, f"{tag}.wav", lines * 5.0, [
        Segment(f"{rid}-{i}", f"SPEAKER_0{i % 3}", i * 5.0, i * 5.0 + 4, t, [Word(w, i * 5.0, i * 5.0 + 1) for w in t.split()])
        for i, t in enumerate(texts)])


def fill(index, transcript, seed):
    chunks = CHUNKERS[CHUNKER](transcript.segments, transcript.recording_id)
    texts = [with_header(c, transcript.name) for c in chunks]
    vectors = np.random.default_rng(seed).normal(size=(len(chunks), index.dim)).astype(np.float32)
    index.replace_recording(transcript.recording_id, transcript.name, transcript.duration_s, chunks, vectors, texts)
    return vectors


def add(db, index, transcript, seed):
    db.add_recording(transcript, [0.1])
    vectors = fill(index, transcript, seed)
    rid, word = transcript.recording_id, transcript.segments[0].text.split()[0]
    question = db.add_question(rid, f"What is {word}?", [rid])
    db.answer_question(question, "answered", f"It is {word}.", [{"recording_id": rid, "play_from": 0, "passage_start": 0, "passage_end": 4,
                                                                "lines": [{"text": transcript.segments[0].text}]}], {})
    db.add_note(rid, f"What is {word}?", None, transcript.segments[1].text, [])
    return vectors


def unpacked(data):
    start = data.find(b"x\x9c")
    while start >= 0:
        stream, out = zlib.decompressobj(), []
        try:
            for at in range(start, min(start + 2**16, len(data)), 256):
                out.append(stream.decompress(data[at:at + 256]))
        except zlib.error:
            pass
        yield b"".join(out)
        start = data.find(b"x\x9c", start + 1)


def holding(root, tag):
    needle = tag.encode()
    return sorted(p.name for p in root.rglob("*") if p.is_file()
                  and (needle in (data := p.read_bytes()) or any(needle in part for part in unpacked(data))))


def assert_searchable(db, index, transcript, vectors):
    assert db.transcript(transcript.recording_id) == transcript
    word = transcript.segments[-1].text.split()[0]
    assert db.search(word)
    assert {h.recording_id for h in index.bm25_search(word)} == {transcript.recording_id}
    for i, vector in enumerate(vectors):
        [hit] = index.dense_search(vector, 1, [transcript.recording_id])
        assert hit.score > 0.999 and hit.chunk_id.endswith(f"{i:03d}")


@pytest.fixture
def library(paths):
    db, index = Database(paths.database), LibraryIndex(paths.index)
    yield db, index
    index.close()


def test_corrected_line_leaves_no_old_text_in_any_file(paths, library, make_engine):
    db, _ = library
    line = meeting("a" * 16, KEPT)
    line.segments[7].text = f"{SECRET}word is private"
    line.segments[7].words = [Word(w, 35.0, 36.0) for w in line.segments[7].text.split()]
    db.add_recording(line, [0.1])
    assert holding(paths.root, SECRET)
    engine = make_engine()
    assert engine.correct_line(line.recording_id, 7, "nothing to see")
    assert holding(paths.root, SECRET) == []
    assert db.search("nothing to see") and not db.search(f"{SECRET}word")


def test_keywords_are_rebuilt_only_when_passages_were_removed(library, monkeypatch):
    _, index = library
    rebuilds, rebuild = [], index._rebuild_keywords
    monkeypatch.setattr(index, "_rebuild_keywords", lambda db: rebuilds.append(1) or rebuild(db))
    first = meeting("a" * 16, KEPT)
    fill(index, first, 1)
    for _ in range(3):
        index.remove_recording(first.recording_id)
    assert rebuilds == [1] and index.bm25_search(first.segments[0].text.split()[0]) == []


def test_deleted_recording_leaves_no_text_in_any_file(paths, library):
    db, index = library
    gone, kept = meeting("a" * 16, SECRET), meeting("b" * 16, KEPT, seed=2)
    add(db, index, gone, 1)
    vectors = add(db, index, kept, 2)
    assert {"index.sqlite-wal"} <= set(holding(paths.root, SECRET))
    db.delete_recording(gone.recording_id)
    index.remove_recording(gone.recording_id)
    assert holding(paths.root, SECRET) == []
    assert holding(paths.root, gone.recording_id) == []
    assert_searchable(db, index, kept, vectors)


@pytest.mark.parametrize("kind", ["question", "note", "import"])
def test_deleted_item_leaves_no_text_in_any_file(paths, library, kind):
    db, _ = library
    db.add_recording(meeting("b" * 16, KEPT, lines=20), [0.1])
    text = " ".join(words(SECRET, 3000, 5))
    for n in range(40):
        db.add_note("b" * 16, None, None, f"{KEPT} {n} " * 40, [])
    if kind == "question":
        item = db.add_question("b" * 16, text, ["b" * 16])
        db.answer_question(item, "answered", text, [{"recording_id": "b" * 16, "play_from": 0, "passage_start": 0, "passage_end": 4,
                                                     "lines": [{"text": text}]}], {})
    elif kind == "note":
        item = db.add_note("b" * 16, text, None, text, [])
    else:
        item = "i"
        db.add_import(item, f"{text}.wav", paths.uploads / "a.wav")
    assert holding(paths.root, SECRET)
    getattr(db, f"delete_{kind}")(item)
    assert holding(paths.root, SECRET) == []
    assert len(db.notes("b" * 16)) == 40


def test_many_small_changes_leave_no_deleted_text(paths, library):
    db, index = library
    random = np.random.default_rng(7)
    add(db, index, meeting("b" * 16, KEPT), 1)
    notes = []
    for n in range(600):
        tag = SECRET if random.integers(2) else KEPT
        notes.append((tag, db.add_note("b" * 16, None, None, " ".join(words(tag, int(random.integers(1, 300)), n)), [])))
        if n % 3 == 2:
            db.delete_note(notes.pop(int(random.integers(len(notes))))[1])
    for tag, note in notes:
        if tag == SECRET:
            db.delete_note(note)
    assert holding(paths.root, SECRET) == []


def old_library(paths, monkeypatch):
    real = sqlite3.connect

    class Unsafe(sqlite3.Connection):
        def execute(self, sql, *args):
            return super().execute(sql.replace("secure_delete=ON", "secure_delete=OFF"), *args)

    monkeypatch.setattr(sqlite3, "connect", lambda *a, **k: real(*a, **k, factory=Unsafe))
    db, index = Database(paths.database), LibraryIndex(paths.index)
    kept = [meeting("b" * 16, KEPT, seed=2), meeting("d" * 16, KEPT, seed=4)]
    gone = [meeting("a" * 16, SECRET), meeting("c" * 16, SECRET, seed=3)]
    vectors = [add(db, index, t, i) for i, t in enumerate([gone[0], kept[0], gone[1], kept[1]])]
    with db._connect() as raw:
        for t in gone:
            raw.execute("DELETE FROM lines WHERE recording_id=?", (t.recording_id,))
            raw.execute("DELETE FROM recordings WHERE id=?", (t.recording_id,))
    with index.db:
        for t in gone:
            index._remove(t.recording_id)
    index.close()
    monkeypatch.undo()
    assert {"app.sqlite", "index.sqlite"} <= set(holding(paths.root, SECRET))
    return list(zip(kept, vectors[1::2], strict=True))


def check_cleaned(paths, kept):
    assert holding(paths.root, SECRET) == []
    with closing(LibraryIndex(paths.index)) as index:
        for transcript, vectors in kept:
            assert_searchable(Database(paths.database), index, transcript, vectors)


def clean(paths):
    Database(paths.database).clean()
    with closing(LibraryIndex(paths.index)) as index:
        index.clean()


def marked(path):
    with closing(sqlite3.connect(path)) as db:
        return db.execute("PRAGMA application_id").fetchone()[0]


def orphans(index):
    return [index.db.execute(f"SELECT count(*) FROM {table} WHERE {key} NOT IN (SELECT {column} FROM chunks)").fetchone()[0]
            for table, key, column in (("indexed_texts", "chunk_id", "id"), ("chunks_vec", "rowid", "rowid"))]


@pytest.mark.parametrize("second", ["remove", "replace"])
def test_index_changes_at_the_same_moment_wait_for_each_other(paths, library, monkeypatch, second):
    _, worker = library
    kept, changed = meeting("b" * 16, KEPT, lines=60, seed=2), meeting("a" * 16, SECRET, lines=60)
    fill(worker, kept, 2)
    real, writing, errors = worker.add_chunks, threading.Event(), []

    def slow(*args):
        writing.set()
        time.sleep(0.5)
        return real(*args)

    def other():
        writing.wait(10)
        try:
            with closing(LibraryIndex(paths.index)) as index:
                if second == "remove":
                    index.remove_recording(changed.recording_id)
                else:
                    fill(index, changed, 3)
        except Exception as e:
            errors.append(e)

    monkeypatch.setattr(worker, "add_chunks", slow)
    thread = threading.Thread(target=other)
    thread.start()
    fill(worker, changed, 1)
    thread.join()
    monkeypatch.undo()
    assert errors == []
    assert orphans(worker) == [0, 0]
    assert (worker.count(changed.recording_id) == 0) == (second == "remove")
    if second == "remove":
        assert holding(paths.root, SECRET) == []
    fill(worker, meeting("c" * 16, KEPT, lines=60, seed=5), 5)


def test_cleaning_repairs_an_index_with_rows_that_lost_their_passage(paths, library):
    db, index = library
    gone, kept = meeting("a" * 16, SECRET, lines=60), meeting("b" * 16, KEPT, lines=60, seed=2)
    vectors = add(db, index, kept, 2)
    fill(index, gone, 1)
    with index.db:
        index.db.execute("DELETE FROM chunks WHERE recording_id=?", (gone.recording_id,))
        index.db.execute("DELETE FROM recordings WHERE id=?", (gone.recording_id,))
    assert min(orphans(index)) > 0
    with pytest.raises(sqlite3.Error):
        fill(index, gone, 1)
    index.clean()
    assert orphans(index) == [0, 0]
    assert holding(paths.root, SECRET) == []
    assert_searchable(db, index, kept, vectors)
    fill(index, gone, 1)


def test_old_library_is_cleaned_once(paths, monkeypatch):
    kept = old_library(paths, monkeypatch)
    clean(paths)
    check_cleaned(paths, kept)
    assert marked(paths.database) == marked(paths.index) == 1
    sizes = paths.database.stat().st_mtime_ns, paths.index.stat().st_mtime_ns
    clean(paths)
    assert (paths.database.stat().st_mtime_ns, paths.index.stat().st_mtime_ns) == sizes


@pytest.mark.parametrize("stop_at", ["rebuild", "VACUUM", "PRAGMA wal_checkpoint", "PRAGMA application_id="])
@pytest.mark.parametrize("file", ["app", "index"])
def test_cleaning_that_stops_in_the_middle_loses_nothing(paths, monkeypatch, file, stop_at):
    kept = old_library(paths, monkeypatch)
    real = sqlite3.connect

    class Stopping(sqlite3.Connection):
        def execute(self, sql, *args):
            if stop_at in sql or (stop_at == "rebuild" and "delete-all" in sql):
                raise KeyboardInterrupt
            return super().execute(sql, *args)

    monkeypatch.setattr(sqlite3, "connect", lambda *a, **k: real(*a, **k, factory=Stopping))
    with pytest.raises(KeyboardInterrupt):
        if file == "app":
            Database(paths.database).clean()
        else:
            with closing(LibraryIndex(paths.index)) as index:
                index.clean()
    monkeypatch.undo()
    assert marked(getattr(paths, "database" if file == "app" else "index")) == 0
    clean(paths)
    check_cleaned(paths, kept)


def test_engine_cleans_an_old_library_and_goes_on_when_the_disk_is_full(paths, monkeypatch, make_engine):
    kept = old_library(paths, monkeypatch)

    def full():
        raise sqlite3.OperationalError("database or disk is full")

    engine = make_engine()
    monkeypatch.setattr(engine.db, "clean", full)
    engine.start()
    wait_for(lambda: not engine._owed)
    engine.stop()
    assert marked(paths.database) == 0 and marked(paths.index) == 1
    assert engine.snapshot["problem"] is None
    engine = make_engine()
    engine.start()
    wait_for(lambda: marked(paths.database) == 1)
    engine.stop()
    check_cleaned(paths, kept)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
@pytest.mark.parametrize("cancelled", [False, True])
def test_recording_deleted_while_it_is_indexed_again_stays_deleted(paths, make_engine, tone, cancelled):
    engine = make_engine()
    engine.start()
    try:
        upload = paths.uploads / "a.wav"
        upload.write_bytes(tone())
        engine.add_import("a.wav", upload)
        [recording] = wait_for(engine.db.recordings)
        wait_for(lambda: engine._current is None and not engine._to_index)
        real = engine._models.run
        ran = []

        def run(job, stop):
            if job["type"] != "index":
                yield from real(job, stop)
                return
            engine.delete_recording(recording["id"])
            yield from real(job, stop)
            ran.append(True)
            if cancelled:
                raise RuntimeError("stopped after the index was written")

        engine._models.run = run
        engine.correct_line(recording["id"], 2, "Slight problem, we were six euros over budget.")
        engine._index_after = 0
        engine.wake()
        wait_for(lambda: ran and engine._current is None)
        with closing(LibraryIndex(paths.index)) as index:
            assert index.recording_ids() == set()
        assert holding(paths.root, "euros") == []
    finally:
        engine.stop()


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_delete_leaves_a_running_answer_alone(paths, make_engine, tone):
    engine = make_engine()
    engine.start()
    try:
        for n, name in enumerate(("a.wav", "b.wav")):
            upload = paths.uploads / name
            upload.write_bytes(tone(6.0 + n))
            engine.add_import(name, upload)
        first, second = wait_for(lambda: len(found := engine.db.recordings()) == 2 and found)
        wait_for(lambda: engine._current is None)
        real = engine._models.run

        def run(job, stop):
            if job["type"] == "ask":
                engine.delete_recording(second["id"])
            yield from real(job, stop)

        engine._models.run = run
        question = engine.add_question(first["id"], "How did the team get back under budget?", [first["id"]])
        wait_for(lambda: engine.db.question(question)["status"] in ("done", "failed"))
        assert engine.db.question(question)["outcome"] == "answered"
        assert engine.db.recording(second["id"]) is None
        assert holding(paths.root, second["id"]) == []
    finally:
        engine.stop()


def test_library_of_the_first_version_is_cleaned(paths):
    with closing(sqlite3.connect(paths.database)) as db:
        db.executescript(f"BEGIN; {MIGRATIONS[0]} PRAGMA user_version=1; COMMIT;")
    Database(paths.database).clean()
    assert marked(paths.database) == 1
