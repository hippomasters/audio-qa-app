"""Score the speech pipeline on the whole library (WER, cpWER, speaker accuracy, DER) and append a section to SPEECH.md.

Run on the host venv, CPU only, from the repo root:
  env -u PYTHONPATH .venv/bin/python -I eval/library_speech_score.py
Input : eval/results/transcripts_library/<meeting>.json, eval/results/runs/library.json, eval/data/<meeting>/reference.*
Output: eval/results/speech_scores_library.json, section "Larger corpus" in eval/results/SPEECH.md
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

import speech_eval as se  # noqa: E402

RES = ROOT / "eval" / "results"
TL = RES / "transcripts_library"
DEV = ["ES2004a", "IS1009a", "TS3003a", "EN2002a"]
START, END = "<!-- library-speech:start -->", "<!-- library-speech:end -->"


def pct(x: float) -> str:
    return f"{100 * x:.1f}"


def main() -> None:
    lib = json.loads((ROOT / "eval/data/library.json").read_text())["meetings"]
    ids = [m["id"] for m in lib]
    kind = {m["id"]: m["type"] for m in lib}
    rows = []
    for m in ids:
        tr = json.loads((TL / f"{m}.json").read_text())
        r = se.score_one("decided", m, tr)
        r["type"] = kind[m]
        rows.append(r)
        print(m, round(r["wer"]["wer"], 3), round(r["cpwer"]["cpwer"], 3), flush=True)
    pools = {"all": se._pool(rows), "scenario": se._pool([r for r in rows if r["type"] == "scenario"]),
             "non-scenario": se._pool([r for r in rows if r["type"] != "scenario"]),
             "dev (4)": se._pool([r for r in rows if r["meeting"] in DEV]),
             "not dev": se._pool([r for r in rows if r["meeting"] not in DEV])}
    runs = json.loads((RES / "runs" / "library.json").read_text())
    (RES / "speech_scores_library.json").write_text(json.dumps({"meetings": rows, "pooled": pools, "runs": runs}, indent=1))

    L = [START, "", "## Larger corpus: 60-meeting library (decided stack Cohere + Nemotron)", "",
         "Same method as above (scored span from first to last reference word; WER normaliser; cpWER; DER collar 0.25 s; speaker accuracy). "
         "Data: `eval/results/transcripts_library/`, scores `eval/results/speech_scores_library.json`. "
         "The 4 dev meetings use the transcripts of the first run (same stack and settings). All values M (measured).", "",
         "| Subset | Meetings | Audio h | WER % | sub / del / ins (words) | cpWER % | Speaker accuracy % | DER % turns | Missed % | DER % transcript |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    counts = {"all": len(rows), "scenario": sum(r["type"] == "scenario" for r in rows), "non-scenario": sum(r["type"] != "scenario" for r in rows),
              "dev (4)": 4, "not dev": len(rows) - 4}
    for name, p in pools.items():
        sel = {"all": rows, "scenario": [r for r in rows if r["type"] == "scenario"], "non-scenario": [r for r in rows if r["type"] != "scenario"],
               "dev (4)": [r for r in rows if r["meeting"] in DEV], "not dev": [r for r in rows if r["meeting"] not in DEV]}[name]
        hrs = sum(r["duration_s"] for r in sel) / 3600
        L.append(f"| {name} | {counts[name]} | {hrs:.2f} | {pct(p['wer'])} | {p['wer_sub']} / {p['wer_del']} / {p['wer_ins']} of {p['ref_words']} | {pct(p['cpwer'])} "
                 f"| {pct(p['speaker_accuracy']['accuracy'])} | {pct(p['der_turns']['der'])} | {pct(p['der_turns']['miss'])} | {pct(p['der_transcript']['der'])} |")
    wers = [100 * r["wer"]["wer"] for r in rows]
    cps = [100 * r["cpwer"]["cpwer"] for r in rows]
    sps = [100 * r["speaker_accuracy"]["accuracy"] for r in rows]
    L += ["", "Spread over the meetings (per-meeting values, not pooled):", "",
          "| Value | min | p25 | median | p75 | max |", "|---|---|---|---|---|---|"]
    for nm, xs in (("WER %", wers), ("cpWER %", cps), ("Speaker accuracy %", sps)):
        q = np.percentile(xs, [0, 25, 50, 75, 100])
        L.append(f"| {nm} | " + " | ".join(f"{v:.1f}" for v in q) + " |")
    spk_ok = sum(r["speakers"]["reference"] == r["speakers"]["diarizer_turns"] for r in rows)
    L += ["", f"Speaker count: the diarizer found the reference number of speakers in {spk_ok} of {len(rows)} meetings.", ""]
    rr = runs["runs"]
    tot_audio = sum(r["audio_s"] for r in rr)
    tot = sum(r["timings"]["total"] for r in rr)
    rtf = [r["timings"]["rtf"] for r in rr]
    L += [f"Latency of the {len(rr)} meetings run in this job (the 4 dev meetings are not in it; model already loaded; fans at max): "
          f"audio {tot_audio / 3600:.2f} h, wall time {tot / 60:.1f} min, pooled RTF {tot / tot_audio:.4f}, per-meeting RTF p50 {np.percentile(rtf, 50):.4f} / p95 {np.percentile(rtf, 95):.4f}, "
          f"ASR {sum(r['timings']['asr'] for r in rr):.0f} s, diarization {sum(r['timings']['diarize'] for r in rr):.0f} s. "
          f"Load: ASR {runs['load_s']['asr']:.1f} s, diarization {runs['load_s']['diarize']:.1f} s. "
          f"Peak GPU memory {max(r['timings'].get('vram_peak_mib', 0) for r in rr):.0f} MiB. "
          f"The job paused {runs.get('thermal_paused_s', 0):.0f} s in total for the CPU temperature rule (95 C pause, 90 C resume).", "",
          "### Per meeting", "",
          "| Meeting | Type | Audio s | Ref words | WER % | cpWER % | Speaker acc % | DER % turns | Speakers ref / turns / transcript |", "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        sp = r["speakers"]
        L.append(f"| {r['meeting']} | {r['type']} | {r['duration_s']:.0f} | {r['wer']['ref_words']} | {pct(r['wer']['wer'])} | {pct(r['cpwer']['cpwer'])} "
                 f"| {pct(r['speaker_accuracy']['accuracy'])} | {pct(r['der_turns']['der'])} | {sp['reference']} / {sp['diarizer_turns']} / {sp['transcript']} |")
    L += ["", END, ""]
    text = (RES / "SPEECH.md").read_text()
    text = re.sub(re.escape(START) + r".*?" + re.escape(END) + r"\n?", "", text, flags=re.S).rstrip() + "\n\n" + "\n".join(L)
    (RES / "SPEECH.md").write_text(text)
    print("appended to SPEECH.md")


if __name__ == "__main__":
    main()
