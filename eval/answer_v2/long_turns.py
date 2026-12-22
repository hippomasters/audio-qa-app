"""Check the cut of long turns: prompt size and evidence for talks with one speaker, and keyword search on the 60 meetings.

python long_turns.py <tokenizer.json> <app checkout with the data>
"""
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); APP = Path(sys.argv[2])
from tokenizers import Tokenizer  # noqa: E402

from audioqa.answer import SYSTEM_PROMPT, build_user_prompt  # noqa: E402
from audioqa.retrieval import Store, chunking, with_header  # noqa: E402
from audioqa.retrieval.embed import FakeEmbedder  # noqa: E402
from audioqa.retrieval.search import hybrid  # noqa: E402

tok = Tokenizer.from_file(sys.argv[1]); size = lambda t: len(tok.encode(t).ids)
old_file = Path("/tmp/old_chunking.py"); old_file.write_bytes(subprocess.check_output(["git", "-C", str(ROOT), "show", "app:audioqa/retrieval/chunking.py"]))
spec = importlib.util.spec_from_file_location("old_chunking", old_file); old = importlib.util.module_from_spec(spec); sys.modules["old_chunking"] = old; spec.loader.exec_module(old)
load = lambda m: json.loads((APP / f"eval/results/transcripts_library/{m}.json").read_text())["segments"]
meetings = sorted(p.stem for p in (APP / "eval/results/transcripts_library").glob("*.json"))


def solo(minutes, fact_at=None):
    """Real transcript segments of several meetings, all given to one speaker, 170 words a minute."""
    out, n, t = [], 0, 0.0
    for m in meetings * 4:
        for s in load(m):
            if n >= minutes * 170:
                break
            k = len(s["text"].split()); d = k * 60 / 170
            out.append({"id": str(len(out)), "speaker": "SPEAKER_00", "start": t, "end": t + d, "text": s["text"]}); n += k; t += d
    if fact_at is not None:
        s = out[min(len(out) - 1, int(fact_at * len(out)))]; s["text"] += " The parking code is 4417."
    return out


def prompt_tokens(chunks):
    return size(SYSTEM_PROMPT) + size(build_user_prompt("What was decided about the budget?", chunks))


print("talks with one speaker: largest prompt that any five passages can give (limit 8192 - 512 = 7680)")
for minutes in (5, 20, 36, 60, 120, 240):
    row = []
    for name, mod in (("before", old), ("after", chunking)):
        ch = mod.CHUNKERS["turn500_o2"](solo(minutes), "r"); big = sorted(ch, key=lambda c: -size(c.text))[:5]
        row.append(f"{name}: {len(ch)} passages, longest {max(c.n_words for c in ch)} words, prompt {prompt_tokens(big)} tokens")
    print(f"  {minutes:3d} min  " + " | ".join(row))
found = 0; places = [i / 20 for i in range(21)]
for at in places:
    st = Store(":memory:", 64); emb = FakeEmbedder(64); ch = chunking.CHUNKERS["turn500_o2"](solo(60, at), "r"); st.add_recording("r", "r")
    txt = [with_header(c, "talk") for c in ch]; st.add_chunks(ch, emb.encode_documents(txt), txt); q = "What is the parking code?"
    found += any("4417" in h.text for h in hybrid(st, q, emb.encode_queries([q])[0], k=5))
print(f"fact in the prompt of a 60 minute talk: {found} of {len(places)} positions")

sys.path.insert(0, str(APP / "eval")); sys.argv = sys.argv[:1]
Q = [json.loads(x) for x in open(APP / "eval/questions/test_v3.jsonl")]
Q = [q for q in Q if q["answerable"] and len(q["meetings"]) == 1 and q.get("aligned", True)]


def places_of(q):
    from library_retrieval import required_places
    return required_places(q)


from library_retrieval import covers  # noqa: E402
res = {}; changed = []
for name, mod in (("before", old), ("after", chunking)):
    st = Store(":memory:", 64); ids = {}
    for m in meetings:
        ch = mod.CHUNKERS["turn500_o2"](load(m), m); ids[m] = [c.text for c in ch]; st.add_recording(m, m); st.add_chunks(ch, None, [with_header(c, m + ".wav") for c in ch])
    res[name] = [[bool(p) and any(covers(h, iv) for h in hits for iv in p) for p in places_of(q)] for q in Q for hits in [st.bm25_search(q["question"], 5, q["meetings"])]]
    changed.append(ids)
diff = [m for m in meetings if changed[0][m] != changed[1][m]]; print("meetings with changed passages:", len(diff))
for label, ix in (("all questions", range(len(Q))), ("questions about changed meetings", [k for k, q in enumerate(Q) if q["meetings"][0] in diff])):
    b = np.array([any(res["before"][k]) for k in ix]); a = np.array([any(res["after"][k]) for k in ix])
    print(f"keyword search, right place in the top 5, {label}: n={len(b)} {100 * b.mean():.1f} -> {100 * a.mean():.1f} %, gained {int((a & ~b).sum())}, lost {int((b & ~a).sum())}")
