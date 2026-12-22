"""The HTTP interface with a real engine thread and a real worker process; only the models are fakes."""

import shutil
import time

import pytest

import fake_models
from app_helpers import wait_for
from conftest_tone import write_tone

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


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
    assert q["answer"] == "The recording does not contain the answer to this question."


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
    assert "could not decode" in failed["error"]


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
