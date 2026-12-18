"""Build eval/questions/test_v1.jsonl: public (QMSum, MISeD) + own AI-drafted questions, all checked by script.

Commands (repo root):
  check  <draft.json> ...   check own drafts against the AMI reference; print every error; exit 1 on error
  build                     public questions (aligned to AMI times) + all drafts in eval/questions/own_drafts_v1/
                            -> eval/questions/test_v1.jsonl, test_v1_stats.json

Draft file = JSON list of items (own questions; roles come only from the AMI role labels):
  {"type": "multi_turn" | "multi_place" | "decision_reason" | "change_of_opinion" | "disagreement"
           | "cross" | "unanswerable" | "cross_unanswerable",
   "meeting": "ES2007b",                      # main meeting (not for cross types)
   "question": "...", "answer": "...",        # answer is null for the unanswerable types
   "self_contained": true|false,              # true only if the question names a detail that identifies the content
   "places": [ {"meeting": "ES2007b", "label": "decision",
                "quotes": [ {"text": "exact words from the reference", "near": 612.0, "role": "PM"} ]} ],
   "roles_in_answer": ["PM", "ME"],           # every speaker role the answer names (AMI labels)
   "absent": ["term", ...],                   # unanswerable types: words that must not occur in any library meeting
   "related_meeting": "ES2007b",              # unanswerable types: the meeting the question looks like it belongs to
   "note": "free text for the spot-check"}

Rules checked by script:
  * every quote is a word-for-word (normalised) substring of ONE reference segment, found within 90 s of `near`
    and unique there; at least 4 words;
  * the `role` of a quote equals the AMI role label of the speaker of that segment (scenario meetings only);
  * a place spans from the first to the last located segment: gold = that interval;
  * multi_turn: 1 place, >= 3 quotes in >= 3 different segments, span 40-300 s;
  * multi_place / decision_reason / change_of_opinion / disagreement: 2-3 places in ONE meeting, each place
    separated from the next by >= 60 s, each place <= 300 s, 3-8 quotes in total... (>= 2 quotes per place for >= 1 place);
  * cross: places in >= 2 meetings (>= 1 place each), same limits per place;
  * roles_in_answer must be roles of quote speakers in the item;
  * unanswerable types: none of the `absent` terms (whole words) occurs in ANY reference transcript of the library.
No evidence meeting may be a dev meeting (ES2004a, IS1009a, TS3003a, EN2002a).
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "eval" / "data"
QDIR = ROOT / "eval" / "questions"
DRAFTS = QDIR / "own_drafts_v1"
sys.path.insert(0, str(ROOT / "eval"))
NOTE = "AI-drafted, needs spot-check"
DEV = {"ES2004a", "IS1009a", "TS3003a", "EN2002a"}
SINGLE_MEETING = {"multi_turn", "multi_place", "decision_reason", "change_of_opinion", "disagreement"}
MULTI_PLACE_TYPES = SINGLE_MEETING - {"multi_turn"}
ROLES = {"PM", "UI", "ME", "ID"}


def norm(text: str) -> str:
    text = re.sub(r"\{[^}]*\}", " ", text.lower()).replace("_", " ").replace("-", " ")
    return " ".join(re.findall(r"[a-z0-9']+", text))


def library_ids() -> list[str]:
    return [m["id"] for m in json.loads((DATA / "library.json").read_text())["meetings"]]


class Refs:
    def __init__(self) -> None:
        self.ref: dict[str, dict] = {}
        self.segnorm: dict[str, list[str]] = {}
        self.fulltext: dict[str, str] = {}

    def get(self, m: str) -> dict:
        if m not in self.ref:
            r = json.loads((DATA / m / "reference.json").read_text())
            self.ref[m] = r
            self.segnorm[m] = [norm(s["text"]) for s in r["segments"]]
            self.fulltext[m] = " " + " ".join(self.segnorm[m]) + " "
        return self.ref[m]


def locate(refs: Refs, m: str, quote: str, near: float):
    """Return (segment, error)."""
    r = refs.get(m)
    q = norm(quote)
    if len(q.split()) < 4:
        return None, f"quote too short (< 4 words): {quote!r}"
    cands = [s for s, sn in zip(r["segments"], refs.segnorm[m])
             if q in sn and abs((s["start"] + s["end"]) / 2 - near) <= 90 + (s["end"] - s["start"]) / 2]
    if not cands:
        anywhere = [s for s, sn in zip(r["segments"], refs.segnorm[m]) if q in sn]
        where = f" (found at {[round(s['start']) for s in anywhere[:4]]} s: fix `near`)" if anywhere else ""
        return None, f"quote not found near {near} in {m}: {quote!r}{where}"
    if len(cands) > 1:
        return None, f"quote ambiguous ({len(cands)} segments near {near}) in {m}: {quote!r}"
    return cands[0], None


ROLE_NAMES = {"PM": "Project Manager", "UI": "User Interface Designer", "ME": "Marketing Expert", "ID": "Industrial Designer"}
_PRON = re.compile(r"\b(he|she|him|himself|herself|his)\b", re.I)


def neutralise_pronouns(text: str, roles: list[str]) -> str:
    """AMI role labels do not give gender and the drafts must not guess it: gendered pronouns that refer to a speaker are replaced.
    With exactly one role in the answer the pronoun becomes that role; otherwise 'the same speaker'."""
    def sub(m: re.Match) -> str:
        w = m.group(1).lower()
        start = m.start() == 0 or text[max(0, m.start() - 2) : m.start()] in (". ", "? ", "! ")
        out = {"he": "they", "she": "they", "his": "their", "him": "them", "himself": "themselves", "herself": "themselves"}[w]
        return out.capitalize() if start else out

    out = _PRON.sub(sub, text)
    for a, b in ((r"\b(They|they) was\b", r"\1 were"), (r"\b(They|they) is\b", r"\1 are"), (r"\b(They|they) has\b", r"\1 have"),
                 (r"\b(They|they) does\b", r"\1 do"), (r"\b(They|they) wasn't\b", r"\1 weren't"), (r"\b(They|they) doesn't\b", r"\1 don't"),
                 (r"\b(They|they) isn't\b", r"\1 aren't"), (r"\b(They|they) hasn't\b", r"\1 haven't"), (r"\b(They|they) wants\b", r"\1 want"),
                 (r"\b(They|they) thinks\b", r"\1 think"), (r"\b(They|they) says\b", r"\1 say")):
        out = re.sub(a, b, out)
    out = re.sub(r"\b(They|they) ((?:\w+ly )?)(like|think|save|need|feel|believe|prefer|mean|seem|know|get|take|make|see|ask|put|state|suggest|design|use)s\b",
                 r"\1 \2\3", out)
    return out


def check_item(refs: Refs, it: dict, lib: set[str]) -> tuple[dict | None, list[str]]:
    errs: list[str] = []
    typ = it.get("type")
    tag = f"[{typ} {it.get('meeting') or ''} {str(it.get('question'))[:50]!r}]"
    valid = SINGLE_MEETING | {"cross", "unanswerable", "cross_unanswerable"}
    if typ not in valid:
        return None, [f"{tag} unknown type"]
    if not it.get("question"):
        errs.append(f"{tag} no question")
    unans = typ in ("unanswerable", "cross_unanswerable")
    if unans:
        if it.get("answer"):
            errs.append(f"{tag} unanswerable item must not have an answer")
        absent = it.get("absent") or []
        if not absent:
            errs.append(f"{tag} no `absent` terms")
        for t in absent:
            for m in lib:
                refs.get(m)
                if f" {norm(t)} " in refs.fulltext[m]:
                    errs.append(f"{tag} absent term {t!r} occurs in {m}")
                    break
        rel = it.get("related_meeting")
        if typ == "unanswerable" and rel not in lib:
            errs.append(f"{tag} related_meeting missing or not in library")
        if rel in DEV:
            errs.append(f"{tag} related meeting is a dev meeting")
        row = {"type": typ, "meetings": [rel] if rel else [], "cross": typ == "cross_unanswerable",
               "question": it.get("question"), "answerable": False, "answer": None, "gold": {}, "places": [],
               "gold_total_s": 0.0, "absent_terms_checked": absent, "self_contained": bool(it.get("self_contained")),
               "note": it.get("note")}
        return (None if errs else row), errs
    if not it.get("answer"):
        errs.append(f"{tag} no answer")
    places_in = it.get("places") or []
    placed: list[dict] = []
    roles_seen: set[str] = set()
    for pi, p in enumerate(places_in):
        m = p.get("meeting") or it.get("meeting")
        if m not in lib:
            errs.append(f"{tag} place {pi}: meeting {m} not in library")
            continue
        if m in DEV:
            errs.append(f"{tag} place {pi}: dev meeting {m}")
            continue
        scenario = m[:2] in ("ES", "IS", "TS")
        segs, quotes = [], []
        for q in p.get("quotes") or []:
            seg, e = locate(refs, m, q.get("text", ""), float(q.get("near", -1e9)))
            if e:
                errs.append(f"{tag} place {pi}: {e}")
                continue
            role = q.get("role")
            if scenario:
                if role != seg.get("role"):
                    errs.append(f"{tag} place {pi}: role {role!r} but AMI label of {seg['speaker']} is {seg.get('role')!r} in {m}: {q['text']!r}")
                    continue
                roles_seen.add(role)
            elif role:
                errs.append(f"{tag} place {pi}: {m} has no AMI role labels; do not give a role")
            segs.append(seg)
            if any(x["segment_id"] == seg["id"] for x in quotes):
                continue  # a second quote from the same line adds nothing
            quotes.append({"text": q["text"], "segment_id": seg["id"], "speaker": seg["speaker"], "role": seg.get("role"),
                           "start": seg["start"], "end": seg["end"], "reference_text": seg["text"]})
        if not segs:
            errs.append(f"{tag} place {pi}: no located quote")
            continue
        s, e = min(x["start"] for x in segs), max(x["end"] for x in segs)
        placed.append({"meeting": m, "label": p.get("label"), "span": [round(s, 2), round(e, 2)], "quotes": quotes,
                       "n_segments": len({x["id"] for x in segs}), "length_s": round(e - s, 1)})
    if errs:
        return None, errs
    # shape rules
    meetings = sorted({p["meeting"] for p in placed})
    if typ == "multi_turn":
        if len(placed) != 1:
            errs.append(f"{tag} multi_turn needs exactly 1 place")
        else:
            p = placed[0]
            if p["n_segments"] < 3:
                errs.append(f"{tag} multi_turn needs quotes in >= 3 different segments (has {p['n_segments']})")
            if not 40 <= p["length_s"] <= 300:
                errs.append(f"{tag} multi_turn span must be 40-300 s (is {p['length_s']})")
    elif typ in MULTI_PLACE_TYPES:
        if not 2 <= len(placed) <= 3:
            errs.append(f"{tag} needs 2-3 places (has {len(placed)})")
        if len(meetings) != 1:
            errs.append(f"{tag} all places must be in one meeting")
        pl = sorted(placed, key=lambda p: p["span"][0])
        for a, b in zip(pl, pl[1:]):
            if b["span"][0] - a["span"][1] < 60:
                errs.append(f"{tag} places closer than 60 s ({a['span']} and {b['span']})")
        for p in placed:
            if p["length_s"] > 300:
                errs.append(f"{tag} place longer than 300 s ({p['length_s']})")
    elif typ == "cross":
        if len(meetings) < 2:
            errs.append(f"{tag} cross needs places in >= 2 meetings")
        for p in placed:
            if p["length_s"] > 300:
                errs.append(f"{tag} place longer than 300 s ({p['length_s']})")
        for m in meetings:  # places of the same meeting must not overlap or touch within 60 s
            pl = sorted((p for p in placed if p["meeting"] == m), key=lambda p: p["span"][0])
            for a, b in zip(pl, pl[1:]):
                if b["span"][0] - a["span"][1] < 60:
                    errs.append(f"{tag} places in {m} closer than 60 s")
    extra = set(it.get("roles_in_answer") or []) - roles_seen
    if extra:
        errs.append(f"{tag} answer names roles {sorted(extra)} that no quote of the item supports")
    if any(r not in ROLES for r in (it.get("roles_in_answer") or [])):
        errs.append(f"{tag} roles_in_answer must be among {sorted(ROLES)}")
    gold: dict[str, list] = {}
    for p in placed:
        gold.setdefault(p["meeting"], []).append(p["span"])
    roles_ans = it.get("roles_in_answer") or []
    ans = neutralise_pronouns(it["answer"], roles_ans)
    qtext = neutralise_pronouns(it["question"], roles_ans)
    row = {"type": typ, "meetings": meetings, "cross": typ == "cross", "question": qtext, "answerable": True,
           "answer": ans, "answer_draft": it["answer"] if ans != it["answer"] else None,
           "question_draft": it["question"] if qtext != it["question"] else None, "gold": gold, "places": placed,
           "gold_total_s": round(sum(e - s for v in gold.values() for s, e in v), 1),
           "n_places": len(placed), "n_quote_segments": sum(p["n_segments"] for p in placed),
           "self_contained": bool(it.get("self_contained")), "roles_in_answer": it.get("roles_in_answer") or [],
           "note": it.get("note")}
    return (None if errs else row), errs


def check_files(paths: list[Path]) -> tuple[list[dict], list[str]]:
    refs = Refs()
    lib = set(library_ids())
    rows, errs = [], []
    for p in paths:
        items = json.loads(p.read_text())
        for i, it in enumerate(items):
            row, e = check_item(refs, it, lib)
            errs += [f"{p.name}#{i}: {x}" for x in e]
            if row:
                row["draft"] = f"{p.name}#{i}"
                rows.append(row)
    return rows, errs


def cmd_check(args) -> int:
    rows, errs = check_files([Path(a) for a in args])
    for e in errs:
        print("ERROR", e)
    from collections import Counter
    print("ok items:", len(rows), dict(Counter(r["type"] for r in rows)), "errors:", len(errs))
    return 1 if errs else 0


def cmd_build(_args) -> int:
    import build_public_questions as bp

    lib = json.loads((DATA / "library.json").read_text())["meetings"]
    scen = [m["id"] for m in lib if m["type"] == "scenario" and not m["dev"]]
    pub, stats = bp.build(scen)
    for r in pub:
        r.update(cross=False, n_places=None, self_contained=False, type=r["query_type"])
    rows, errs = check_files(sorted(DRAFTS.glob("*.json")))
    for e in errs:
        print("ERROR", e)
    own = []
    counter: dict[str, int] = {}
    for r in rows:
        key = r["type"]
        counter[key] = counter.get(key, 0) + 1
        r.update(id=f"own-{key}-{counter[key]:03d}", source="own", aligned=True, query_type=r["type"], status=NOTE)
        own.append(r)
    allrows = pub + own
    (QDIR / "test_v1.jsonl").write_text("".join(json.dumps(r) + "\n" for r in allrows))
    from collections import Counter
    ans = [r for r in allrows if r["answerable"]]
    st = {"public_alignment": stats, "total": len(allrows), "answerable": len(ans),
          "by_source_type": dict(Counter(f"{r['source']}/{r['type']}/{'ans' if r['answerable'] else 'unans'}" for r in allrows)),
          "own_errors": errs}
    pa = [r for r in pub if r["answerable"]]
    st["public_share_aligned"] = {"answerable": len(pa), "aligned": sum(1 for r in pa if r["aligned"]),
                                  "share": round(sum(1 for r in pa if r["aligned"]) / max(len(pa), 1), 3)}
    (QDIR / "test_v1_stats.json").write_text(json.dumps(st, indent=1))
    print(json.dumps({k: v for k, v in st.items() if k != "public_alignment"}, indent=1))
    return 1 if errs else 0


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "check":
        sys.exit(cmd_check(sys.argv[2:]))
    if cmd == "build":
        sys.exit(cmd_build(sys.argv[2:]))
    print(__doc__)
    sys.exit(2)
