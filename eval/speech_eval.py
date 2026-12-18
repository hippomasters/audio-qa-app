"""Speech evaluation: quality (WER, cpWER, DER) and latency of the speech pipeline.

Commands (run from the repo root, GPU commands under bench/run-env.sh):
  run     --stack decided|baseline [--repeat NAMES]   transcribe the files, save transcripts and timings
  asr-once --batch N                                  one ASR batch-size measurement (own process)
  score                                               WER / cpWER / DER from saved transcripts
  report                                              write eval/results/SPEECH.md from the saved JSON

Every number in SPEECH.md is read from JSON files that these commands write.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

RESULTS = ROOT / "eval" / "results"
TRANSCRIPTS = RESULTS / "transcripts"
MEETINGS = ["IS1009a", "ES2004a", "TS3003a", "EN2002a"]
SCORED_FILES = {m: ROOT / "eval" / "data" / "audio" / f"{m}.wav" for m in MEETINGS}
FILES = {**SCORED_FILES, "Test": ROOT / "Test.mp3"}
COLLAR = 0.25
SPEAKER_MERGE_GAP = 0.3  # s; same-speaker words closer than this form one turn in the transcript-level DER


def transcript_dir(stack: str) -> Path:
    return TRANSCRIPTS if stack == "decided" else TRANSCRIPTS / stack


def make_transcriber(stack: str, settings):
    from audioqa import Transcriber
    from audioqa.baselines import PyannoteDiarizer, WhisperASR

    if stack == "decided":
        return Transcriber(settings=settings, measure_vram=True)
    if stack == "mixed":  # Cohere ASR + pyannote community-1, chosen through the diarizer setting
        settings.diarizer = "pyannote"
        return Transcriber(settings=settings, measure_vram=True)
    return Transcriber(asr=WhisperASR(settings), diarizer=PyannoteDiarizer(settings), settings=settings, measure_vram=True)


def cmd_run(args) -> None:
    from audioqa import Settings
    from audioqa.gpu import VramMonitor

    out_json = RESULTS / "runs" / f"{args.stack}.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    tdir = transcript_dir(args.stack)
    tdir.mkdir(parents=True, exist_ok=True)
    cache = Path(tempfile.mkdtemp(prefix="audioqa-eval-"))
    settings = Settings(cache_dir=cache)
    names = list(FILES)
    repeat = names if args.repeat == "all" else [n for n in args.repeat.split(",") if n]
    with VramMonitor() as idle:
        pass
    t = make_transcriber(args.stack, settings)
    record = {
        "stack": args.stack, "started": time.strftime("%Y-%m-%d %H:%M:%S"), "idle_vram_mib": idle.peak_mib,
        "asr_batch_size": settings.asr_batch_size, "runs": [],
    }
    t0 = time.perf_counter()
    load = t.load()
    record["load_s"] = load
    record["load_wall_s"] = time.perf_counter() - t0
    record["load_vram_peak_mib"] = t.load_vram_peak_mib
    print("LOAD", json.dumps(load), "peak MiB", t.load_vram_peak_mib, flush=True)

    plan = [(n, 1) for n in names] + [(n, 2) for n in repeat]
    for name, pass_no in plan:
        src = FILES[name]
        for stale in (cache / "wav").glob("*.wav") if (cache / "wav").exists() else []:
            stale.unlink()  # decode again every run, so the ingest time is real
        tr = t.transcribe(src, display_name=src.name)
        run = {
            "file": name, "pass": pass_no, "audio_s": tr.duration_s, "timings": tr.timings,
            "words": len(tr.words), "segments": len(tr.segments), "speakers": len(tr.speakers),
            "recording_id": tr.recording_id,
        }
        record["runs"].append(run)
        if pass_no == 1:
            (tdir / f"{name}.json").write_text(tr.to_json())
            (tdir / f"{name}.srt").write_text(tr.to_srt())
            (tdir / f"{name}.txt").write_text(tr.to_txt())
        print("RUN", json.dumps(run), flush=True)
        out_json.write_text(json.dumps(record, indent=1))
    t.unload()
    shutil.rmtree(cache, ignore_errors=True)
    print("DONE", out_json, flush=True)


def cmd_asr_once(args) -> None:
    """One process, one batch size: load the ASR, run IS1009a twice, record time and peak VRAM."""
    import numpy as np

    from audioqa import Settings
    from audioqa.asr import CohereASR
    from audioqa.gpu import VramMonitor, sync_cuda
    from audioqa.ingest import read_wav

    settings = Settings(asr_batch_size=args.batch)
    audio, _ = read_wav(SCORED_FILES["IS1009a"])
    asr = CohereASR(settings)
    asr.load()
    sync_cuda()
    rows = []
    for mode in ("cold", "warm"):
        with VramMonitor() as mon:
            sync_cuda()
            t0 = time.perf_counter()
            words = asr.transcribe(audio)
            sync_cuda()
            dt = time.perf_counter() - t0
        rows.append({"mode": mode, "seconds": dt, "rtf": dt / (len(audio) / 16000), "words": len(words), "vram_peak_mib": mon.peak_mib})
    d = RESULTS / "asr_batch_sweep"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"batch{args.batch}.json").write_text(json.dumps({"batch": args.batch, "audio_s": len(audio) / 16000, "rows": rows}, indent=1))
    print(json.dumps(rows), flush=True)


THRESHOLDS = [0.5, 0.4, 0.3, 0.2, 0.1]


def cmd_threshold(args) -> None:
    """Nemotron speaker threshold sweep. The model runs once per meeting; the stored ASR words
    are aligned again with the turns of each threshold, then scored like any other run."""
    from audioqa import Settings
    from audioqa.align import align
    from audioqa.diarize import NemotronDiarizer
    from audioqa.ingest import read_wav
    from audioqa.transcript import Transcript, Word

    diar = NemotronDiarizer(Settings())
    diar.load()
    per_thr: dict[float, list[dict]] = {t: [] for t in THRESHOLDS}
    for m in MEETINGS:
        stored = json.loads((transcript_dir("decided") / f"{m}.json").read_text())
        words = [Word(w["text"], w["start"], w["end"]) for s in stored["segments"] for w in s["words"]]
        audio, _ = read_wav(SCORED_FILES[m])
        logits, mask = diar.logits(audio)
        for thr in THRESHOLDS:
            turns = diar.turns_from_logits(logits, mask, threshold=thr)
            segs = align(words, turns, stored["recording_id"])
            tr = Transcript(stored["recording_id"], m, stored["duration_s"], segs,
                            turns=[{"speaker": t.speaker, "start": t.start, "end": t.end} for t in turns]).to_dict()
            per_thr[thr].append(score_one("decided", m, tr))
        print("done", m, flush=True)
    out = {str(t): _pool(rows) for t, rows in per_thr.items()}
    (RESULTS / "nemotron_threshold.json").write_text(json.dumps(out, indent=1))
    for t, p in out.items():
        print(t, "DER", round(p["der_turns"]["der"], 4), "miss", round(p["der_turns"]["miss"], 4), "FA", round(p["der_turns"]["false_alarm"], 4),
              "conf", round(p["der_turns"]["confusion"], 4), "cpWER", round(p["cpwer"], 4), "spk acc", round(p["speaker_accuracy"]["accuracy"], 4), flush=True)


# ---------------------------------------------------------------- scoring

def _ref(meeting: str) -> dict:
    return json.loads((ROOT / "eval" / "data" / meeting / "reference.json").read_text())


def _hyp_annotation_from_words(words: list[dict]):
    from speech_metrics import annotation_from_turns

    ann = annotation_from_turns([(w["speaker"], w["start"], max(w["end"], w["start"] + 0.01)) for w in words])
    return ann.support(collar=SPEAKER_MERGE_GAP)


def score_one(stack: str, meeting: str, tr: dict | None = None) -> dict:
    import speech_metrics as sm

    if tr is None:
        tr = json.loads((transcript_dir(stack) / f"{meeting}.json").read_text())
    ref = _ref(meeting)
    ref_ann = sm.read_rttm(ROOT / "eval" / "data" / meeting / "reference.rttm")
    extent = ref_ann.get_timeline().extent()
    uem = (extent.start, extent.end)
    hyp_words = [w for s in tr["segments"] for w in s["words"]]
    hyp_in = [w for w in hyp_words if uem[0] <= (w["start"] + w["end"]) / 2 <= uem[1]]
    ref_words = sorted(ref["words"], key=lambda w: (w["s"], w["e"]))
    ref_text = " ".join(w["w"] for w in ref_words)

    res: dict = {"meeting": meeting, "stack": stack, "duration_s": tr["duration_s"], "uem": uem}
    res["wer"] = sm.wer(ref_text, " ".join(w["text"] for w in hyp_in))
    res["wer_full_file"] = sm.wer(ref_text, " ".join(w["text"] for w in hyp_words))
    ref_by_spk: dict[str, list[str]] = {}
    for w in ref_words:
        ref_by_spk.setdefault(w["spk"], []).append(w["w"])
    hyp_by_spk: dict[str, list[str]] = {}
    for w in hyp_in:
        hyp_by_spk.setdefault(w["speaker"], []).append(w["text"])
    res["cpwer"] = sm.cpwer({k: " ".join(v) for k, v in ref_by_spk.items()}, {k: " ".join(v) for k, v in hyp_by_spk.items()})
    turns = [(t["speaker"], t["start"], t["end"]) for t in tr["turns"]]
    res["der_turns"] = sm.der(ref_ann, sm.annotation_from_turns(turns), uem, collar=COLLAR)
    res["der_turns_no_collar"] = sm.der(ref_ann, sm.annotation_from_turns(turns), uem, collar=0.0)
    res["der_transcript"] = sm.der(ref_ann, _hyp_annotation_from_words(hyp_in), uem, collar=COLLAR)
    res["der_turns_no_overlap"] = sm.der(ref_ann, sm.annotation_from_turns(turns), uem, collar=COLLAR, skip_overlap=True)
    ref_tok = sm.token_stream([(w["w"], w["s"], w["e"], w["spk"]) for w in ref_words])
    hyp_tok = sm.token_stream([(w["text"], w["start"], w["end"], w["speaker"]) for w in hyp_in])
    res["speaker_accuracy"] = sm.speaker_accuracy(ref_tok, hyp_tok, res["cpwer"]["mapping"])
    res["unmatched_profile"] = sm.deletion_profile(ref_tok, hyp_tok)
    res["speakers"] = {"reference": len(ref_by_spk), "diarizer_turns": len({t[0] for t in turns}),
                       "transcript": len({w["speaker"] for w in hyp_in})}
    return res


def _pool(rows: list[dict]) -> dict:
    """Pool the meetings: errors and reference seconds are summed, then divided."""
    out: dict = {}
    n = sum(r["wer"]["ref_words"] for r in rows)
    for k in ("sub", "del", "ins", "errors"):
        out["wer_" + k] = sum(r["wer"][k] for r in rows)
    out["ref_words"] = n
    out["wer"] = out["wer_errors"] / n
    out["wer_full_file"] = sum(r["wer_full_file"]["errors"] for r in rows) / n
    out["cpwer"] = sum(r["cpwer"]["errors"] for r in rows) / n
    sa = [r["speaker_accuracy"] for r in rows]
    out["speaker_accuracy"] = {"matched_words": sum(x["matched_words"] for x in sa),
                               "right_speaker": sum(x["right_speaker"] for x in sa)}
    out["speaker_accuracy"]["accuracy"] = out["speaker_accuracy"]["right_speaker"] / out["speaker_accuracy"]["matched_words"]
    up = [r["unmatched_profile"] for r in rows]
    out["unmatched"] = {k: sum(x[k] for x in up) for k in ("ref_tokens", "unmatched_ref_tokens", "unmatched_in_overlap", "all_ref_in_overlap")}
    for key in ("der_turns", "der_turns_no_collar", "der_turns_no_overlap", "der_transcript"):
        tot = sum(r[key]["ref_speech_s"] for r in rows)
        out[key] = {c: sum(r[key][c] * r[key]["ref_speech_s"] for r in rows) / tot for c in ("der", "miss", "false_alarm", "confusion")}
    return out


def cmd_score(args) -> None:
    out = {"collar_s": COLLAR, "speaker_merge_gap_s": SPEAKER_MERGE_GAP, "stacks": {}}
    for stack in ("decided", "baseline", "mixed"):
        if not (transcript_dir(stack) / f"{MEETINGS[0]}.json").exists():
            continue
        rows = [score_one(stack, m) for m in MEETINGS]
        out["stacks"][stack] = {"meetings": rows, "pooled": _pool(rows)}
        print(stack, json.dumps(out["stacks"][stack]["pooled"]), flush=True)
    (RESULTS / "speech_scores.json").write_text(json.dumps(out, indent=1))


# ---------------------------------------------------------------- report

def pct(x: float) -> str:
    return f"{100 * x:.1f}"


def _runs(stack: str) -> dict | None:
    p = RESULTS / "runs" / f"{stack}.json"
    return json.loads(p.read_text()) if p.exists() else None


def cmd_report(args) -> None:
    scores = json.loads((RESULTS / "speech_scores.json").read_text())
    lab = {"decided": "Cohere + Nemotron", "baseline": "Whisper + pyannote", "mixed": "Cohere + pyannote"}
    L: list[str] = []
    env = json.loads((ROOT / "bench" / "environment.json").read_text())
    L += ["# Speech pipeline results", "",
          "All numbers come from runs on this laptop (`eval/results/runs/*.json`, `eval/results/speech_scores.json`).",
          f"GPU: {env['gpu']}. Fans at max (`omen-fanmax`). Model revisions: `bench/environment.json`.", ""]
    L += ["## Method", "",
          "- Data: AMI test meetings IS1009a, ES2004a, TS3003a, EN2002a (mixed headset audio, 16 kHz). Reference: AMI manual words and segments (`eval/data/*/reference.*`).",
          "- Scored span: from the first to the last reference speech time. Speech before the first reference time is not annotated in AMI and is not scored. WER also has a full-file column.",
          "- WER: Whisper English normaliser on both texts (removes uh, um, hmm, mm; spells numbers and spelling the same way). Reference words are in time order. Pooled value = total errors / total reference words.",
          "- cpWER: words of each speaker are joined in time order; reference and hypothesis speakers are paired one to one with the fewest errors.",
          f"- DER: pyannote.metrics, collar {COLLAR} s (total width, pyannote.metrics convention), overlapped speech scored, scored span as above. \"turns\" = raw output of the diarization model. \"transcript\" = speaker of each transcript word, same-speaker words closer than {SPEAKER_MERGE_GAP} s joined.",
          "- Cold = first transcription after the process starts (the models are already loaded; the load time is listed apart). Warm = later transcription in the same process. The OS file cache is not cleared.",
          "- Ingest time includes the FFmpeg decode of the file (decoded again in every run).",
          "- VRAM = total memory in use on GPU 0 (NVML, 20 ms samples). It includes the CUDA context and the desktop. Idle value before any model is loaded is listed.", ""]

    L += ["## Quality (pooled over the 4 meetings)", "",
          "| Stack | WER % | sub / del / ins (words) | WER % full file | cpWER % | Speaker accuracy % | DER % turns | DER % transcript |", "|---|---|---|---|---|---|---|---|"]
    for st, d in scores["stacks"].items():
        p = d["pooled"]
        L.append(f"| {lab[st]} | {pct(p['wer'])} | {p['wer_sub']} / {p['wer_del']} / {p['wer_ins']} of {p['ref_words']} | {pct(p['wer_full_file'])} | {pct(p['cpwer'])} | {pct(p['speaker_accuracy']['accuracy'])} | {pct(p['der_turns']['der'])} | {pct(p['der_transcript']['der'])} |")
    L += ["", "Speaker accuracy = share of correctly recognised words (matched in the word alignment) that carry the right speaker (speakers paired as in cpWER).", "",
          "DER parts (pooled, % of reference speech time):", "",
          "| Stack | Output | DER | Missed | False alarm | Confusion |", "|---|---|---|---|---|---|"]
    for st, d in scores["stacks"].items():
        p = d["pooled"]
        for key, nm in (("der_turns", "turns"), ("der_turns_no_collar", "turns, collar 0"), ("der_turns_no_overlap", "turns, overlapped speech not scored"), ("der_transcript", "transcript")):
            v = p[key]
            L.append(f"| {lab[st]} | {nm} | {pct(v['der'])} | {pct(v['miss'])} | {pct(v['false_alarm'])} | {pct(v['confusion'])} |")
    L += ["", "Reference words that the ASR did not match (deleted or replaced), pooled over the 4 meetings. "
          "Here each word is normalised alone, so the reference count differs a little from the WER count (the WER normalises the whole text).", "",
          "| Stack | Reference words | Not matched | Not matched and overlapping another speaker | All reference words overlapping another speaker |", "|---|---|---|---|---|"]
    for st, d in scores["stacks"].items():
        u = d["pooled"]["unmatched"]
        L.append(f"| {lab[st]} | {u['ref_tokens']} | {u['unmatched_ref_tokens']} | {u['unmatched_in_overlap']} | {u['all_ref_in_overlap']} |")
    L += ["", "Most frequent reference words not matched (per meeting, count):", ""]
    for st, d in scores["stacks"].items():
        for r in d["meetings"]:
            L.append(f"- {lab[st]}, {r['meeting']}: " + ", ".join(f"{w} {n}" for w, n in r["unmatched_profile"]["top_unmatched"]))
    L += ["", "## Quality per meeting", "",
          "| Meeting | Stack | Audio s | WER % | cpWER % | DER % turns | DER % transcript | Speakers ref / turns / transcript |", "|---|---|---|---|---|---|---|---|"]
    for m in MEETINGS:
        for st, d in scores["stacks"].items():
            r = next(x for x in d["meetings"] if x["meeting"] == m)
            sp = r["speakers"]
            L.append(f"| {m} | {lab[st]} | {r['duration_s']:.1f} | {pct(r['wer']['wer'])} | {pct(r['cpwer']['cpwer'])} | {pct(r['der_turns']['der'])} | {pct(r['der_transcript']['der'])} | {sp['reference']} / {sp['diarizer_turns']} / {sp['transcript']} |")

    L += ["", "## Latency per stage", ""]
    for st in ("decided", "baseline", "mixed"):
        rec = _runs(st)
        if not rec:
            continue
        L += [f"### {lab[st]}", "",
              f"Model load (s): ASR {rec['load_s']['asr']:.2f}, diarization {rec['load_s']['diarize']:.2f}. "
              f"Idle GPU memory before load: {rec['idle_vram_mib']:.0f} MiB. Peak GPU memory during load: {rec['load_vram_peak_mib']:.0f} MiB."
              + (f" ASR batch size: {rec['asr_batch_size']}." if st in ("decided", "mixed") else " (The batch setting does not apply to faster-whisper.)"), "",
              "| File | Pass | Audio s | Ingest s | ASR s | Diarize s | Align s | Total s | RTF | Peak VRAM MiB |", "|---|---|---|---|---|---|---|---|---|---|"]
        for r in rec["runs"]:
            t = r["timings"]
            kind = "cold" if (r["pass"] == 1 and r is rec["runs"][0]) else ("first (warm)" if r["pass"] == 1 else "warm repeat")
            L.append(f"| {r['file']} | {kind} | {r['audio_s']:.1f} | {t['ingest']:.2f} | {t['asr']:.2f} | {t['diarize']:.2f} | {t['align']:.3f} | {t['total']:.2f} | {t['rtf']:.4f} | {t.get('vram_peak_mib', float('nan')):.0f} |")
        L.append("")

    sweep = sorted((RESULTS / "asr_batch_sweep").glob("batch*.json"), key=lambda p: int(p.stem[5:])) if (RESULTS / "asr_batch_sweep").exists() else []
    if sweep:
        L += ["## ASR batch size (Cohere only, IS1009a, own process per row)", "",
              "| Batch (35 s chunks) | Cold s | Warm s | Warm RTF | Peak VRAM MiB (warm) | Words |", "|---|---|---|---|---|---|"]
        for p in sweep:
            d = json.loads(p.read_text())
            c, w = d["rows"]
            L.append(f"| {d['batch']} | {c['seconds']:.2f} | {w['seconds']:.2f} | {w['rtf']:.4f} | {w['vram_peak_mib']:.0f} | {w['words']} |")
        L.append("")
    thr = RESULTS / "nemotron_threshold.json"
    if thr.exists():
        d = json.loads(thr.read_text())
        L += ["## Nemotron speaker threshold (decided ASR words, pooled over the 4 meetings)", "",
              "The default is 0.5 (the model processor's own default; used in all other tables). Same ASR words, same model output, only the threshold changes.", "",
              "| Threshold | DER % turns | Missed % | False alarm % | Confusion % | cpWER % | Speaker accuracy % |", "|---|---|---|---|---|---|---|"]
        for t, p in d.items():
            v = p["der_turns"]
            L.append(f"| {t} | {pct(v['der'])} | {pct(v['miss'])} | {pct(v['false_alarm'])} | {pct(v['confusion'])} | {pct(p['cpwer'])} | {pct(p['speaker_accuracy']['accuracy'])} |")
        L.append("")
    notes = RESULTS / "notes.md"
    if notes.exists():
        L += [notes.read_text().rstrip(), ""]
    old = (RESULTS / "SPEECH.md").read_text() if (RESULTS / "SPEECH.md").exists() else ""
    a, b = old.find("<!-- library-speech:start -->"), old.find("<!-- library-speech:end -->")
    if a >= 0 and b > a:  # keep the larger-corpus section written by eval/library_speech_score.py
        L += ["", old[a : b + len("<!-- library-speech:end -->")], ""]
    (RESULTS / "SPEECH.md").write_text("\n".join(L))
    print("wrote", RESULTS / "SPEECH.md")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--stack", choices=["decided", "baseline", "mixed"], required=True)
    r.add_argument("--repeat", default="all", help="'all' or comma list of file names run a second time (warm repeat)")
    r.set_defaults(fn=cmd_run)
    a = sub.add_parser("asr-once")
    a.add_argument("--batch", type=int, required=True)
    a.set_defaults(fn=cmd_asr_once)
    sub.add_parser("threshold").set_defaults(fn=cmd_threshold)
    sub.add_parser("score").set_defaults(fn=cmd_score)
    sub.add_parser("report").set_defaults(fn=cmd_report)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
