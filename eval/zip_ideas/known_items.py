"""Idea 2, added test: made queries with numbers, accents and apostrophes over the 60 meetings (CPU, no model).

python eval/zip_ideas/known_items.py <checkout with the new query> <app checkout with the data>
"""
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
from search import ask, build, old, package_store, paired  # noqa: E402

from library_retrieval import covers  # noqa: E402

FILLERS = {"uh", "um", "er", "ah", "oh", "hm", "hmm", "mm", "mhm", "yeah", "okay"}


def near(words, lo, hi):
    """The 4 nearest content words around words[lo:hi]."""
    out = []
    for d in range(1, 7):
        for i in (lo - d, hi - 1 + d):
            if 0 <= i < len(words) and len(out) < 4:
                w = re.sub(r"[^a-z]", "", words[i][0].lower())
                if len(w) > 2 and w not in old.STOPWORDS and w not in FILLERS:
                    out.append(w)
    return out


def numbers(new, app, m):
    ref = json.loads((app / f"eval/data/{m}/reference.json").read_text())
    for spk in sorted({w["spk"] for w in ref["words"]}):
        words = [(w["w"].lower().replace("-", " "), w["s"], w["e"]) for w in sorted(ref["words"], key=lambda w: w["s"]) if w["spk"] == spk]
        i = 0
        while i < len(words):
            parts, j = words[i][0].split(), i + 1
            if parts and all(p in new._NUMBERS for p in parts):
                n = new._NUMBERS[parts[0]]
                if len(parts) == 1 and n >= 20 and j < len(words) and 0 < new._NUMBERS.get(words[j][0], 0) < 10:
                    parts, j = parts + [words[j][0]], j + 1
                form = new._number_forms(parts)
                after = words[j][0].split()[:1] if j < len(words) else []
                before = words[i - 1][0].split()[-1:] if i else []
                alone = not any(p in new._NUMBERS or p in ("hundred", "thousand", "point") for p in after + before)
                if len(form) == 1 and alone:
                    around = near(words, i, j)
                    if len(around) >= 2:
                        yield {"m": m, "span": (words[i][1], words[j - 1][2]), "words": " ".join([*parts, *around]), "digits": " ".join([form[0], *around]), "digit": form[0]}
            i = j


def special(app, m):
    d = json.loads((app / f"eval/results/transcripts_library/{m}.json").read_text())
    words = [(w["text"], w["start"], w["end"]) for s in d["segments"] for w in s["words"]]
    for i, (t, s, e) in enumerate(words):
        core = t.strip(".,?!\"").replace("\u2019", "'")
        accent = any(ord(c) > 127 and c.isalpha() for c in core)
        inner = re.fullmatch(r"[A-Za-z]+'[A-Za-z]+", core) and not re.search(r"(?i)'(s|re|ve|ll|d|m|t|em|clock|all|am)$", core)
        if accent or inner:
            yield {"m": m, "span": (s, max(e, s + .31)), "kind": "accent" if accent else "apostrophe", "word": core, "query": " ".join([core, *near(words, i, i + 1)])}


def compare(st, new, items, field):
    right = lambda f, x, k: float(any(covers(h, (x["m"], x["span"][0], max(x["span"][1], x["span"][0] + .31))) for h in ask(st, f(x[field]), k, None)))
    for k in (5, 20):
        print(f"    top {k:2d}: " + paired([right(old.fts_query, x, k) for x in items], [right(new.fts_query, x, k) for x in items], [x["m"][:6] for x in items]))


def main():
    new, app = package_store(Path(sys.argv[1])), Path(sys.argv[2])
    meetings = sorted(p.stem for p in (app / "eval/results/transcripts_library").glob("*.json"))
    st = build(app, meetings)
    items = [x for m in meetings for x in numbers(new, app, m)]
    heard = {m: [(w["text"], (w["start"] + w["end"]) / 2) for s in json.loads((app / f"eval/results/transcripts_library/{m}.json").read_text())["segments"] for w in s["words"]] for m in meetings}
    digit = [any(x["digit"] in re.findall(r"\d+", t) for t, at in heard[x["m"]] if x["span"][0] - 1 <= at <= x["span"][1] + 1) for x in items]
    print(f"spoken numbers 10 to 99: {len(items)}; the speech model wrote {sum(digit)} with digits. Examples: {[x['digits'] for x in items[:3]]}")
    for field in ("digits", "words"):
        print(f"  asked with {field}")
        compare(st, new, items, field)
    both = [SimpleNamespace(**x) for x in items]
    print(f"  different places {len({(x.m, x.span) for x in both})}")
    marks = [x for m in meetings for x in special(app, m)]
    for kind in ("accent", "apostrophe"):
        part = [x for x in marks if x["kind"] == kind]
        print(f"{kind}: {len(part)} words, {sorted({x['word'] for x in part})[:12]}")
        if part:
            compare(st, new, part, "query")


if __name__ == "__main__":
    main()
