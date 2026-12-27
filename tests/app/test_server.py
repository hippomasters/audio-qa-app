import json
import shutil
import sqlite3
import subprocess
import time
from contextlib import closing

import numpy as np
import pytest
from fastapi.testclient import TestClient

from audioqa.app.server import create_app
from audioqa.ingest import read_wav

import fake_models
from app_helpers import PORT, wait_for
from conftest_tone import write_tone

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


def upload(client, data, name="Budget meeting.wav"):
    r = client.post("/api/imports", params={"name": name}, content=data)
    assert r.status_code == 201, r.text
    return r.json()["id"]


def library(client):
    return client.get("/api/library").json()


def add_recording(client, data, name="Budget meeting.wav"):
    before = {r["id"] for r in library(client)["recordings"]}
    upload(client, data, name)
    return wait_for(lambda: next((r["id"] for r in library(client)["recordings"] if r["id"] not in before), None))


def ask(client, recording_id, question, scope=None):
    r = client.post(f"/api/recordings/{recording_id}/questions", json={"question": question, "recording_ids": scope or [recording_id]})
    assert r.status_code == 201, r.text
    return r.json()["id"]


def finished(client, recording_id, question_id):
    def check():
        found = [q for q in client.get(f"/api/recordings/{recording_id}/questions").json() if q["id"] == question_id]
        return found[0] if found and found[0]["status"] in ("done", "failed") else None

    return wait_for(check)


def test_add_ask_and_play(client, tone, paths):
    rid = add_recording(client, tone())
    assert library(client)["imports"] == []
    wait_for(lambda: not list(paths.uploads.iterdir()))

    recording = client.get(f"/api/recordings/{rid}").json()
    assert recording["name"] == "Budget meeting.wav"
    assert recording["speakers"] == [{"id": "SPEAKER_00", "name": None}, {"id": "SPEAKER_01", "name": None}]
    assert len(recording["segments"]) == len(fake_models.SCRIPT)
    assert len(recording["peaks"]) == 1000

    q = finished(client, rid, ask(client, rid, "How did the team get back under budget?"))
    assert (q["status"], q["outcome"]) == ("done", "answered")
    [citation] = q["citations"]
    assert citation["recording_id"] == rid
    assert citation["play_from"] > citation["passage_start"]
    assert any("solid unit" in line["text"] for line in citation["lines"])

    audio = client.get(f"/api/recordings/{rid}/audio", headers={"Range": "bytes=0-99"})
    assert audio.status_code == 206 and len(audio.content) == 100


def test_answer_that_is_not_in_the_recording(client, tone):
    rid = add_recording(client, tone())
    q = finished(client, rid, ask(client, rid, "Which TV company is the buyer?"))
    assert (q["outcome"], q["citations"]) == ("not_found", [])
    assert q["answer"] == "No answer was found in this recording."


def test_broken_model_output_is_an_error_not_a_refusal(client, tone):
    rid = add_recording(client, tone())
    q = finished(client, rid, ask(client, rid, "unusable reply"))
    assert q["status"] == "failed" and "usable answer" in q["error"]


def test_same_file_is_added_once(client, tone):
    add_recording(client, tone())
    upload(client, tone(), "Copy.wav")
    wait_for(lambda: not library(client)["imports"])
    assert [r["name"] for r in library(client)["recordings"]] == ["Budget meeting.wav"]


def test_question_goes_before_waiting_recordings(client, tone):
    rid = add_recording(client, tone())
    slow = upload(client, tone(7), "slow.wav")
    wait_for(lambda: any(i["status"] == "running" for i in library(client)["imports"]))
    waiting = upload(client, tone(8), "next slow.wav")
    qid = ask(client, rid, "How did the team get back under budget?")
    client.delete(f"/api/imports/{slow}")
    assert finished(client, rid, qid)["status"] == "done"
    assert [i["id"] for i in library(client)["imports"]] == [waiting]
    client.delete(f"/api/imports/{waiting}")


def test_cancel_running_recording_leaves_nothing_behind(client, tone, paths):
    job = upload(client, tone(), "slow.wav")
    wait_for(lambda: list((paths.media / "wav").glob("*.wav")) and client.get("/api/state").json()["progress"])
    started = time.monotonic()
    assert client.delete(f"/api/imports/{job}").status_code == 204
    assert time.monotonic() - started < 10
    assert library(client) == {"recordings": [], "imports": []}
    assert list(paths.uploads.iterdir()) == [] and list((paths.media / "wav").glob("*.wav")) == []


def test_cancel_running_question(client, tone):
    rid = add_recording(client, tone())
    qid = ask(client, rid, "a slow question")
    wait_for(lambda: client.get(f"/api/recordings/{rid}/questions").json()[0]["status"] == "running")
    assert client.delete(f"/api/questions/{qid}").status_code == 204
    assert client.get(f"/api/recordings/{rid}/questions").json() == []
    assert finished(client, rid, ask(client, rid, "What about the budget?"))["status"] == "done"


def test_worker_crash_fails_the_job_and_the_next_job_works(client, tone):
    job = upload(client, tone(), "crash.wav")
    failed = wait_for(lambda: next((i for i in library(client)["imports"] if i["status"] == "failed"), None))
    assert failed["id"] == job and "stopped unexpectedly" in failed["error"]
    add_recording(client, tone(7))
    client.delete(f"/api/imports/{job}")
    assert library(client)["imports"] == []


@pytest.mark.skipif("sys.platform == 'win32'")
def test_out_of_memory_is_explained(client, tone):
    upload(client, tone(), "killed.wav")
    failed = wait_for(lambda: next((i for i in library(client)["imports"] if i["status"] == "failed"), None))
    assert "ran out of memory" in failed["error"]


def test_broken_graphics_driver_state_does_not_fail_later_jobs(client, tone):
    job = upload(client, tone(), "driver.wav")
    wait_for(lambda: any(i["status"] == "failed" for i in library(client)["imports"]))
    client.delete(f"/api/imports/{job}")
    add_recording(client, tone(7))


def test_unreadable_file_can_be_removed(client):
    upload(client, b"not audio", "broken.mp3")
    failed = wait_for(lambda: next((i for i in library(client)["imports"] if i["status"] == "failed"), None))
    assert failed["error"] == "This file could not be read. It may be damaged, or it may not be an audio or video file."


@pytest.mark.parametrize(("name", "data", "status"), [("notes.pdf", b"x", 415), ("empty.wav", b"", 422)])
def test_bad_uploads_are_refused(client, paths, name, data, status):
    assert client.post("/api/imports", params={"name": name}, content=data).status_code == status
    assert list(paths.uploads.iterdir()) == []


def test_file_names_never_become_paths(client, tone, paths):
    rid = add_recording(client, tone(), "../../../etc/evil.wav")
    assert client.get(f"/api/recordings/{rid}").json()["name"] == "evil.wav"
    assert client.get("/api/recordings/..%2F..%2Fapp/audio").status_code == 404
    assert not (paths.root.parent / "etc").exists()


def test_rename_speaker(client, tone):
    rid = add_recording(client, tone())
    url = f"/api/recordings/{rid}/speakers"
    assert client.put(f"{url}/SPEAKER_00", json={"name": "  Sarah "}).status_code == 204
    assert client.get(f"/api/recordings/{rid}").json()["speakers"][0] == {"id": "SPEAKER_00", "name": "Sarah"}
    client.put(f"{url}/SPEAKER_00", json={"name": ""})
    assert client.get(f"/api/recordings/{rid}").json()["speakers"][0]["name"] is None
    assert client.put(f"{url}/SPEAKER_09", json={"name": "x"}).status_code == 404


def test_ask_about_several_recordings_and_delete_one(client, tone, paths):
    first = add_recording(client, tone(), "First.wav")
    second = add_recording(client, tone(7), "Second.wav")
    both = finished(client, first, ask(client, first, "budget plastic", [first, second]))
    assert set(both["scope"]) == {first, second}
    cited = both["citations"][0]["recording_id"]
    kept = second if cited == first else first

    assert client.delete(f"/api/recordings/{cited}").status_code == 204
    assert [r["id"] for r in library(client)["recordings"]] == [kept]
    assert not paths.audio(cited).exists()
    remaining = client.get(f"/api/recordings/{kept}/questions").json()
    assert all(c["recording_id"] == kept for q in remaining for c in q["citations"])
    assert finished(client, kept, ask(client, kept, "budget"))["citations"][0]["recording_id"] == kept


def test_the_search_gets_the_speaker_names_of_the_user(client, tone, paths):
    first = add_recording(client, tone(), "First.wav")
    second = add_recording(client, tone(7), "Second.wav")
    assert client.put(f"/api/recordings/{first}/speakers/SPEAKER_00", json={"name": "Sarah"}).status_code == 204
    asked = finished(client, first, ask(client, first, "What did Sarah say about the budget?", [first, second]))
    assert asked["status"] == "done"
    assert json.loads((paths.media / "labels.json").read_text(encoding="utf-8")) == {
        first: {"SPEAKER_00": "Sarah", "SPEAKER_01": "Speaker 2"}, second: {"SPEAKER_00": "Speaker 1", "SPEAKER_01": "Speaker 2"}}


def test_question_needs_known_recordings(client, tone):
    rid = add_recording(client, tone())
    r = client.post(f"/api/recordings/{rid}/questions", json={"question": "x", "recording_ids": ["0" * 16]})
    assert r.status_code == 404
    assert client.post(f"/api/recordings/{rid}/questions", json={"question": "  ", "recording_ids": [rid]}).status_code == 422


@pytest.mark.parametrize("headers", [
    {"Host": "evil.example"},
    {"Origin": "https://evil.example"},
    {"Origin": "null"},
    {"Sec-Fetch-Site": "cross-site"},
    {"Sec-Fetch-Site": "same-site"},
])
def test_other_web_sites_are_refused(client, headers):
    assert client.get("/api/library", headers=headers).status_code == 403
    assert client.post("/api/quit", headers=headers).status_code == 403


def test_own_page_is_accepted(client):
    r = client.get("/api/library", headers={"Origin": str(client.base_url), "Sec-Fetch-Site": "same-origin"})
    assert r.status_code == 200
    assert "default-src 'self'" in r.headers["content-security-policy"]


def test_tone_helper_makes_different_files(tmp_path):
    assert write_tone(tmp_path / "a.wav", 1).read_bytes() != write_tone(tmp_path / "b.wav", 1, 500).read_bytes()


@needs_ffmpeg
@pytest.mark.parametrize("extension", ["wav", "flac", "m4a", "mkv", "webm"])
def test_half_a_file_is_added_with_a_warning(client, tmp_path, extension):
    source = tmp_path / f"a.{extension}"
    options = ["-movflags", "+faststart"] if extension == "m4a" else []
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=duration=120", *options, str(source)], check=True)
    data = source.read_bytes()
    rid = add_recording(client, data[: len(data) // 2], f"cut.{extension}")
    warning = client.get(f"/api/recordings/{rid}").json()["warning"]
    assert "incomplete" in warning
    assert library(client)["recordings"][0]["warning"] == warning


@needs_ffmpeg
def test_complete_file_has_no_warning(client, tone):
    assert client.get(f"/api/recordings/{add_recording(client, tone())}").json()["warning"] is None


@needs_ffmpeg
def test_file_names_keep_other_alphabets(client, tone):
    for i, name in enumerate(("बैठक.wav", "मीटिंग.wav")):
        add_recording(client, tone(6 + i), name)
    assert {r["name"] for r in library(client)["recordings"]} == {"बैठक.wav", "मीटिंग.wav"}


@needs_ffmpeg
def test_all_audio_tracks_are_mixed(client, tmp_path, paths):
    source = tmp_path / "screen.mkv"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=300:duration=10", "-f", "lavfi", "-i",
                    "sine=frequency=2000:duration=10", "-map", "0:a", "-map", "1:a", str(source)], check=True)
    audio, rate = read_wav(paths.audio(add_recording(client, source.read_bytes(), "screen.mkv")))
    strength = np.abs(np.fft.rfft(audio))
    hz = np.fft.rfftfreq(len(audio), 1 / rate)
    first, second = (strength[(hz > f - 20) & (hz < f + 20)].max() for f in (300, 2000))
    assert 0.5 < second / first < 2


@needs_ffmpeg
def test_cancel_while_the_file_is_read_leaves_nothing(client, tmp_path, paths):
    source = tmp_path / "long.flac"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "anoisesrc=duration=5400:sample_rate=48000:amplitude=0.1",
                    "-ac", "2", str(source)], check=True)
    job = upload(client, source.read_bytes(), "long.flac")
    folder = paths.media / "wav"
    wait_for(lambda: folder.exists() and list(folder.glob("*.part")), 60)
    client.delete(f"/api/imports/{job}")
    assert list(folder.iterdir()) == []


def test_answer_without_a_valid_citation_is_not_shown(client, tone):
    rid = add_recording(client, tone())
    question = finished(client, rid, ask(client, rid, "an unsupported answer"))
    assert question["outcome"] == "unsupported" and "none is shown" in question["answer"]
    assert question["citations"] == []


def test_delete_a_recording_while_a_question_about_it_runs(client, tone, paths):
    rid = add_recording(client, tone())
    ask(client, rid, "a slow question")
    wait_for(lambda: client.get(f"/api/recordings/{rid}/questions").json()[0]["status"] == "running")
    assert client.delete(f"/api/recordings/{rid}").status_code == 204
    assert library(client) == {"recordings": [], "imports": []}
    assert list((paths.media / "wav").iterdir()) == []
    add_recording(client, tone(7))


def test_try_a_failed_question_again(client, tone):
    rid = add_recording(client, tone())
    first = ask(client, rid, "What about the budget?")
    finished(client, rid, first)
    failed = ask(client, rid, "unusable once")
    assert finished(client, rid, failed)["status"] == "failed"
    assert client.post(f"/api/questions/{failed}/retry").status_code == 202
    assert finished(client, rid, failed)["status"] == "done"
    assert [q["id"] for q in client.get(f"/api/recordings/{rid}/questions").json()] == [first, failed]


def test_rename_a_recording(client, tone):
    rid = add_recording(client, tone())
    assert client.patch(f"/api/recordings/{rid}", json={"name": "  Budget, final  "}).status_code == 204
    assert library(client)["recordings"][0]["name"] == "Budget, final"
    assert client.patch(f"/api/recordings/{rid}", json={"name": " "}).status_code == 422


def test_correct_a_line_changes_transcript_search_and_later_answers(make_engine, tone):
    engine = make_engine()
    with TestClient(create_app(engine, PORT, "test", lambda: None), base_url=f"http://127.0.0.1:{PORT}") as client:
        rid = add_recording(client, tone())
        before = client.get(f"/api/recordings/{rid}").json()["segments"]
        text = "Slight problem, we were five euros under budget."
        assert client.put(f"/api/recordings/{rid}/lines/2", json={"text": text}).status_code == 204
        after = client.get(f"/api/recordings/{rid}").json()["segments"]
        assert after[2]["text"] == text
        assert (after[2]["start"], after[2]["end"]) == (before[2]["start"], before[2]["end"])
        assert after[1] == before[1] and after[3] == before[3]
        assert [h["start"] for h in client.get("/api/search", params={"q": "five euros"}).json()] == [after[2]["start"]]
        assert client.get("/api/search", params={"q": "four euros"}).json() == []
        assert finished(client, rid, ask(client, rid, "What about the budget?"))["outcome"] == "answered"
        with closing(sqlite3.connect(engine.paths.index)) as index:
            assert "five euros" in " ".join(r[0] for r in index.execute("SELECT text FROM chunks"))
        assert client.put(f"/api/recordings/{rid}/lines/99", json={"text": "x"}).status_code == 404


def test_search_in_all_recordings(client, tone):
    first, second = add_recording(client, tone(), "One.wav"), add_recording(client, tone(7), "Two.wav")
    client.put(f"/api/recordings/{first}/speakers/SPEAKER_01", json={"name": "Sarah"})
    hits = client.get("/api/search", params={"q": "ergonom"}).json()
    assert {h["recording_id"] for h in hits} == {first, second}
    assert next(h for h in hits if h["recording_id"] == first)["speaker_name"] == "Sarah"
    for odd in ('"', "* OR", "(", "   ", "NEAR("):
        assert client.get("/api/search", params={"q": odd}).status_code == 200
    client.delete(f"/api/recordings/{second}")
    assert {h["recording_id"] for h in client.get("/api/search", params={"q": "ergonom"}).json()} == {first}


def test_notes_and_exports(client, tone):
    rid = add_recording(client, tone(), "Réunion.wav")
    client.put(f"/api/recordings/{rid}/speakers/SPEAKER_00", json={"name": "Sarah"})
    clips = [{"recording_id": rid, "start": 1.0, "end": 2.5}]
    first = client.post(f"/api/recordings/{rid}/notes", json={"question": "Why?", "text": "Because.", "clips": clips}).json()["id"]
    client.post(f"/api/recordings/{rid}/notes", json={"speaker": "SPEAKER_00", "text": "Slight problem", "clips": clips})
    assert [n["text"] for n in client.get(f"/api/recordings/{rid}/notes").json()] == ["Because.", "Slight problem"]
    text = client.get(f"/api/recordings/{rid}/export", params={"kind": "md"})
    assert "## Why?" in text.text and "> Slight problem" in text.text and "> Sarah, 0:01" in text.text
    assert "R%C3%A9union.md" in text.headers["content-disposition"]
    assert "Sarah: Okay" in client.get(f"/api/recordings/{rid}/export", params={"kind": "txt"}).text
    assert "Speaker 2: The prototype" in client.get(f"/api/recordings/{rid}/export", params={"kind": "txt"}).text
    assert "00:00:01,000 -->" in client.get(f"/api/recordings/{rid}/export", params={"kind": "srt"}).text
    assert client.get(f"/api/recordings/{rid}/export", params={"kind": "exe"}).status_code == 422
    client.delete(f"/api/notes/{first}")
    assert len(client.get(f"/api/recordings/{rid}/notes").json()) == 1


def test_save_a_piece_of_sound(client, tone, tmp_path):
    rid = add_recording(client, tone())
    path = tmp_path / "clip.wav"
    path.write_bytes(client.get(f"/api/recordings/{rid}/clip", params={"start": 1, "end": 2.5}).content)
    audio, rate = read_wav(path)
    assert len(audio) / rate == pytest.approx(1.5, abs=0.01)
    for start, end in ((5, 99), (99, 100), (3, 1)):
        assert client.get(f"/api/recordings/{rid}/clip", params={"start": start, "end": end}).status_code == 200


def test_question_without_an_answer_shows_the_closest_lines(client, tone):
    rid = add_recording(client, tone())
    question = finished(client, rid, ask(client, rid, "Which TV company pays for the prototype?"))
    assert question["outcome"] == "not_found"
    assert "prototype" in question["citations"][0]["lines"][0]["text"]
    unrelated = finished(client, rid, ask(client, rid, "Which TV company?"))
    assert unrelated["citations"] == []


def test_no_answer_in_several_recordings(client, tone):
    first = add_recording(client, tone(), "First.wav")
    second = add_recording(client, tone(7), "Second.wav")
    question = finished(client, first, ask(client, first, "Which TV company pays for the prototype?", [first, second]))
    assert (question["outcome"], question["answer"]) == ("not_found", "No answer was found in the selected recordings.")


def test_words_have_times(client, tone):
    rid = add_recording(client, tone())
    assert all(isinstance(s["words"], list) for s in client.get(f"/api/recordings/{rid}").json()["segments"])


def test_answers_name_a_voice_as_the_screen_does_also_after_a_later_rename(client, tone):
    rid = add_recording(client, tone())
    qid = ask(client, rid, "Who said that the budget was too small?")
    assert finished(client, rid, qid)["answer"].startswith("Speaker 1 said")
    client.put(f"/api/recordings/{rid}/speakers/SPEAKER_00", json={"name": "Sarah"})
    assert finished(client, rid, qid)["answer"] == "Sarah said it was four euros over budget. Speaker 2 did not agree."
    client.put(f"/api/recordings/{rid}/speakers/SPEAKER_00", json={"name": ""})
    assert finished(client, rid, qid)["answer"].startswith("Speaker 1 said")


def name_voice(client, rid, speaker, name):
    assert client.put(f"/api/recordings/{rid}/speakers/{speaker}", json={"name": name}).status_code == 204


def test_saved_answers_and_notes_follow_every_rename(client, tone):
    rid = add_recording(client, tone())
    notes = f"/api/recordings/{rid}/notes"
    name_voice(client, rid, "SPEAKER_00", "Priya")
    qid = ask(client, rid, "Who said that Priya and speaker 2 were over budget?")
    saved = finished(client, rid, qid)
    assert saved["answer"] == "Speaker 1 said it was four euros over budget. Speaker 2 did not agree.".replace("Speaker 1", "Priya")
    clip = {"recording_id": rid, "start": 0, "end": 1}
    client.post(notes, json={"question": saved["question"], "text": saved["answer"], "clips": [clip]})
    client.post(notes, json={"speaker": "SPEAKER_00", "text": "Priya is not here today.", "clips": [clip]})

    name_voice(client, rid, "SPEAKER_00", "Tom")
    name_voice(client, rid, "SPEAKER_01", "Priya")
    name_voice(client, rid, "SPEAKER_00", "Anna")
    answer = "Anna said it was four euros over budget. Priya did not agree."
    saved = finished(client, rid, qid)
    assert (saved["question"], saved["answer"]) == ("Who said that Anna and Priya were over budget?", answer)
    kept, quote = client.get(notes).json()
    assert (kept["question"], kept["text"]) == (saved["question"], answer)
    assert quote["text"] == "Priya is not here today."
    exported = client.get(f"/api/recordings/{rid}/export?kind=md").text
    assert answer in exported and "> Priya is not here today." in exported and "\x02" not in exported
    name_voice(client, rid, "SPEAKER_00", "")
    assert finished(client, rid, qid)["answer"].startswith("Speaker 1 said")


def test_a_question_with_an_old_name_is_asked_again_with_the_new_name(client, tone, paths):
    rid = add_recording(client, tone())
    name_voice(client, rid, "SPEAKER_00", "Priya")
    qid = ask(client, rid, "unusable reply: what did Priya say about plastic?")
    assert finished(client, rid, qid)["status"] == "failed"
    name_voice(client, rid, "SPEAKER_00", "Anna")
    client.post(f"/api/questions/{qid}/retry")
    prompt = paths.media / "prompt.txt"
    wait_for(lambda: "what did Anna say" in prompt.read_text(encoding="utf-8"))
    assert "\x02" not in prompt.read_text(encoding="utf-8")


def test_a_deleted_recording_takes_its_speaker_names_with_it(client, tone, paths):
    first = add_recording(client, tone(), "First.wav")
    second = add_recording(client, tone(7), "Second.wav")
    name_voice(client, second, "SPEAKER_00", "Quentin")
    qid = ask(client, first, "Which TV company did Quentin mention?", [first, second])
    asked = finished(client, first, qid)
    assert asked["question"] == "Which TV company did Quentin mention?"
    client.delete(f"/api/recordings/{second}")
    left = [q["question"] for q in client.get(f"/api/recordings/{first}/questions").json()]
    assert left in ([], ["Which TV company did Speaker mention?"])
    assert not any(b"Quentin" in f.read_bytes() for f in paths.root.glob("app.sqlite*"))


def test_search_shows_which_words_were_found(client, tone):
    add_recording(client, tone())
    [hit] = client.get("/api/search", params={"q": "FOUR euro"}).json()
    assert [text for text, found in hit["parts"] if found] == ["four euros"]
    assert "".join(text for text, _ in hit["parts"]) == hit["text"]
