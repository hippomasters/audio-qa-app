"""R1 and R2 offline checks (no model calls) on saved prompts and saved model outputs.

Run with the LangChain test venv:  python eval/langchain_ab/offline.py  -> eval/langchain_ab/out/offline.json
DATA points to the main checkout, which holds the gitignored retrieval results.
"""
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = Path.home() / "Documents/Hermes/audio-qa-app/eval/results"
sys.path[:0] = [str(ROOT), str(ROOT / "eval")]

from audioqa import lc  # noqa: E402
from audioqa.answer import SYSTEM_PROMPT, build_user_prompt, parse_json_output  # noqa: E402


class Hit:
    def __init__(self, d):
        self.chunk_id, self.recording_id, self.start, self.end = d["chunk_id"], d["recording_id"], d["start"], d["end"]
        self.text, self.score, self.turns = d["text"], d["score"], d["turns"]


def load_rows(p):
    return json.loads(p.read_text())["rows"]


def main():
    sets = {"final": (DATA / "final/retrieval.json", DATA / "final"), "dev": (DATA / "answer/retrieval.json", DATA / "answer")}
    out = {"R1": {}, "R2": {}}
    for name, (rp, gen_dir) in sets.items():
        rows = load_rows(rp)
        qs = {}
        qfile = ROOT / "eval/questions" / ("test_v3.jsonl" if name == "final" else "test_v1.jsonl")
        for line in qfile.read_text().splitlines():
            q = json.loads(line)
            qs[q["id"]] = q["question"]
        n = same = 0
        for qid, r in rows.items():
            for k in (3, 5, 8):
                hits = [Hit(h) for h in r["hits"][:k]]
                msgs = lc.ANSWER_PROMPT.format_messages(**lc.prompt_vars(qs[qid], hits))
                n += 1
                same += msgs[0].content == SYSTEM_PROMPT and msgs[1].content == build_user_prompt(qs[qid], hits)
        out["R1"][name] = {"prompts": n, "identical": same}
        files = sorted(gen_dir.glob("gen_*.jsonl")) + sorted((gen_dir / "kaggle").glob("gen_*.jsonl")) \
            + sorted((gen_dir / "latency").glob("gen_*.jsonl"))
        for f in files:
            k = int(f.stem.rsplit("_k", 1)[1])
            c = Counter()
            for line in f.read_text().splitlines():
                g = json.loads(line)
                if g["id"] not in rows:
                    continue
                hits = [Hit(h) for h in rows[g["id"]]["hits"][:k]]
                a = lc.verified_tuple(parse_json_output(g["text"] or ""), hits)
                b = lc.verified_tuple(lc.parse_with_langchain(g["text"] or ""), hits)
                c["n"] += 1
                c["identical"] += a == b
                c["current_parse_failed"] += parse_json_output(g["text"] or "") is None
                c["langchain_parse_failed"] += lc.parse_with_langchain(g["text"] or "") is None
            out["R2"][f"{name}/{f.relative_to(gen_dir)}"] = dict(c)
    (HERE / "out").mkdir(exist_ok=True)
    (HERE / "out/offline.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
