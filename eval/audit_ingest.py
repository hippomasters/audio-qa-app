"""Turn the raw Gemma kernel output into reviewer_gemma.jsonl (parsed verdicts).
Usage: python3 eval/audit_ingest.py <kernel reviewer_gemma.jsonl> [more files...]   (merges; later files fill ids that failed before)"""
import json
import sys
from pathlib import Path

AUD = Path(__file__).resolve().parents[1] / "eval/questions/audit"
OUT = AUD / "reviewer_gemma.jsonl"


def parse(txt):
    a, b = txt.find("{"), txt.rfind("}")
    if a < 0 or b < 0:
        return None
    try:
        j = json.loads(txt[a:b + 1])
    except Exception:
        return None
    return j if isinstance(j, dict) and "verdicts" in j and "overall" in j else None


have = {}
if OUT.exists():
    for line in OUT.read_text().splitlines():
        r = json.loads(line)
        have[r["id"]] = r
for fn in sys.argv[1:]:
    for line in Path(fn).read_text().splitlines():
        r = json.loads(line)
        r["parsed"] = parse(r.get("raw", ""))
        if r["id"] not in have or (r["parsed"] and not have[r["id"]].get("parsed")):
            have[r["id"]] = r
OUT.write_text("".join(json.dumps(r) + "\n" for r in have.values()))
print(len(have), "records;", sum(1 for r in have.values() if r.get("parsed")), "parsed")
