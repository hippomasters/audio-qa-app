"""Check the token estimate of audioqa/context.py against a real tokenizer on all library transcripts."""
import glob
import json
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
pk = types.ModuleType("audioqa"); pk.__path__ = [str(ROOT / "audioqa")]; sys.modules["audioqa"] = pk
from tokenizers import Tokenizer  # noqa: E402

from audioqa.context import estimate_tokens, make_blocks, render  # noqa: E402

tk = Tokenizer.from_file(sys.argv[1])
rows = []
for f in sorted(glob.glob(sys.argv[2] + "/*.json")):
    d = json.load(open(f))
    b = make_blocks(d["segments"], "x"); txt = render(b)
    rows.append((len(tk.encode(txt).ids), estimate_tokens(txt), sum(len(s["text"].split()) for s in d["segments"]), len(b), Path(f).stem))
rows.sort()
print("smallest", rows[0], "median", rows[30]); print(*rows[45:], sep="\n")
print("estimate / true: min", min(r[1] / r[0] for r in rows), "max", max(r[1] / r[0] for r in rows))
d = json.load(open(sys.argv[2] + "/ES2004b.json")); print(render(make_blocks(d["segments"], "x"))[3000:6000])
