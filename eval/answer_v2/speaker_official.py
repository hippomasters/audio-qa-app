"""Official speech metrics (eval/speech_eval.py) on the 60 library transcripts, before and after audioqa.align.repair_sentences.

Host venv, CPU only: python speaker_official.py <app checkout with the data>
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]; APP = Path(sys.argv[1])
sys.path[:0] = [str(ROOT), str(APP / "eval")]
import speech_metrics as sm  # noqa: E402

from audioqa.align import repair_sentences  # noqa: E402
from audioqa.transcript import Word  # noqa: E402


def score(m, words, uem, ref):
    inside = [w for w in words if uem[0] <= (w.start + w.end) / 2 <= uem[1]]
    by = lambda items: {k: " ".join(t for s, t in items if s == k) for k in dict.fromkeys(s for s, _ in items)}
    cp = sm.cpwer(by([(w["spk"], w["w"]) for w in ref]), by([(w.speaker, w.text) for w in inside]))
    acc = sm.speaker_accuracy(sm.token_stream([(w["w"], w["s"], w["e"], w["spk"]) for w in ref]), sm.token_stream([(w.text, w.start, w.end, w.speaker) for w in inside]), cp["mapping"])
    return cp["ref_words"], cp["errors"], acc["matched_words"], acc["right_speaker"]


rows = {}
for f in sorted((APP / "eval/results/transcripts_library").glob("*.json")):
    m = f.stem; words = [Word(w["text"], w["start"], w["end"], w["speaker"]) for s in json.loads(f.read_text())["segments"] for w in s["words"]]
    ext = sm.read_rttm(APP / f"eval/data/{m}/reference.rttm").get_timeline().extent()
    ref = sorted(json.loads((APP / f"eval/data/{m}/reference.json").read_text())["words"], key=lambda w: (w["s"], w["e"]))
    rows[m] = [score(m, words, (ext.start, ext.end), ref), score(m, repair_sentences(words), (ext.start, ext.end), ref)]
order = sorted(rows); out = {}
for name, ms in (("all 60", order), ("30 not used to choose the rule", order[1::2])):
    r = {}
    for k, label in ((0, "before"), (1, "after")):
        s = [sum(rows[m][k][j] for m in ms) for j in range(4)]
        r[label] = {"cpwer": s[1] / s[0], "speaker_accuracy": s[3] / s[2]}
    r["meetings_better"] = sum(rows[m][1][1] < rows[m][0][1] for m in ms); r["meetings_worse"] = sum(rows[m][1][1] > rows[m][0][1] for m in ms)
    out[name] = r; print(name, json.dumps(r))
(Path(__file__).parent / "speaker_repair.json").write_text(json.dumps({"summary": out, "per_meeting": rows}, indent=1))
