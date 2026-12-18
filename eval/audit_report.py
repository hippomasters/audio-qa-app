"""Agreement statistics and corrected set for the question audit.

Commands (repo root):
  python3 eval/audit_report.py report   kappa per rubric item, disagreements -> eval/questions/audit/agreement.json
  python3 eval/audit_report.py build    corrected set eval/questions/test_v2.jsonl + audit/decisions.json
Rules for build (own items only; public items are copied unchanged):
  both reviewers "accept"                     -> kept
  both not "accept", both "fixable", a fix is valid (script check) -> fixed
  both not "accept", otherwise                -> removed
  one accepts, one does not                   -> disputed (kept in test_v2 with audit="disputed")
"""
from __future__ import annotations

import copy
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_questions import AUD, ITEMS, QDIR, ROOT, load_refs  # noqa: E402

REVIEWERS = {"gpt": "reviewer_gpt.jsonl", "gemma": "reviewer_gemma.jsonl"}


def load_reviews(fn: str) -> dict[str, dict]:
    p = AUD / fn
    out: dict[str, dict] = {}
    if p.exists():
        for line in p.read_text().splitlines():
            r = json.loads(line)
            if r.get("parsed"):
                out[r["id"]] = r["parsed"]
    return out


def verdict(rv: dict, k: str) -> str:
    v = ((rv.get("verdicts") or {}).get(k) or {}).get("v")
    return v if v in ("pass", "fail", "na") else "na"


def overall(rv: dict) -> str:
    o = rv.get("overall")
    return o if o in ("accept", "fixable", "reject") else "reject"


def kappa(pairs: list[tuple[str, str]]) -> dict:
    n = len(pairs)
    if n == 0:
        return {"n": 0, "agree": None, "kappa": None}
    cats = sorted({x for p in pairs for x in p})
    po = sum(a == b for a, b in pairs) / n
    pe = sum((sum(a == c for a, _ in pairs) / n) * (sum(b == c for _, b in pairs) / n) for c in cats)
    k = None if pe == 1 else round((po - pe) / (1 - pe), 3)
    return {"n": n, "agree": round(po, 3), "kappa": k, "kappa_note": "undefined (no variation)" if k is None else ""}


def cmd_report() -> None:
    A, B = load_reviews(REVIEWERS["gpt"]), load_reviews(REVIEWERS["gemma"])
    ids = sorted(set(A) & set(B))
    res: dict = {"reviewer_1_items": len(A), "reviewer_2_items": len(B), "both": len(ids), "per_item": {}}
    for k in ITEMS:
        pr = [(verdict(A[i], k), verdict(B[i], k)) for i in ids if verdict(A[i], k) != "na" and verdict(B[i], k) != "na"]
        res["per_item"][k] = kappa(pr)
        res["per_item"][k]["na_mismatch"] = sum((verdict(A[i], k) == "na") != (verdict(B[i], k) == "na") for i in ids)
    res["overall_accept_vs_not"] = kappa([("accept" if overall(A[i]) == "accept" else "not", "accept" if overall(B[i]) == "accept" else "not") for i in ids])
    res["overall_3way"] = kappa([(overall(A[i]), overall(B[i])) for i in ids])
    dis = []
    for i in ids:
        diffs = [k for k in ITEMS if verdict(A[i], k) != verdict(B[i], k)]
        if diffs or overall(A[i]) != overall(B[i]):
            dis.append({"id": i, "rubric_items": diffs, "overall": [overall(A[i]), overall(B[i])],
                        "reviewer_1": A[i].get("summary"), "reviewer_2": B[i].get("summary")})
    res["disagreements"] = dis
    (AUD / "agreement.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "disagreements"}, indent=1), "\ndisagreements:", len(dis))


def apply_fix(draft: dict, fix: dict, refs: dict) -> dict | None:
    """Apply a reviewer fix to the ORIGINAL draft item. A quote is only added if it lies inside the named segment."""
    from build_test_questions import norm
    d = copy.deepcopy(draft)
    if fix.get("question"):
        d["question"] = fix["question"]
    if fix.get("answer") and d.get("answer") is not None:
        d["answer"] = fix["answer"]

    def seg_of(m: str, q: dict):
        return next((s for s in refs[m]["segments"] if norm(q["text"]) in norm(s["text"])
                     and abs((s["start"] + s["end"]) / 2 - q["near"]) <= 90 + (s["end"] - s["start"]) / 2), None)

    for sid in fix.get("remove_segment_ids") or []:
        for pl in d.get("places", []):
            m = pl.get("meeting") or d.get("meeting")
            pl["quotes"] = [q for q in pl["quotes"] if not ((s := seg_of(m, q)) and s["id"] == sid)]
    d["places"] = [p for p in d.get("places", []) if p["quotes"]]
    for aq in fix.get("add_quotes") or []:
        m, sid, text = aq.get("meeting"), aq.get("segment_id"), aq.get("text", "")
        if m not in refs:
            return None
        seg = next((s for s in refs[m]["segments"] if s["id"] == sid), None)
        if not seg or norm(text) not in norm(seg["text"]):
            return None
        mid_t = (seg["start"] + seg["end"]) / 2
        q = {"text": text, "near": seg["start"], "role": seg.get("role")}
        best = None
        for pl in d["places"]:
            if (pl.get("meeting") or d.get("meeting")) == m:
                dist = min(abs(mid_t - x["near"]) for x in pl["quotes"])
                if dist <= 120 and (best is None or dist < best[0]):
                    best = (dist, pl)
        if best:
            best[1]["quotes"].append(q)
        else:
            d["places"].append({"meeting": m, "label": "added by audit", "quotes": [q]})
    roles = {q.get("role") for pl in d["places"] for q in pl["quotes"] if q.get("role")}
    d["roles_in_answer"] = [r for r in (d.get("roles_in_answer") or []) if r in roles]
    return d


def cmd_build() -> None:
    import build_test_questions as bt
    A, B = load_reviews(REVIEWERS["gpt"]), load_reviews(REVIEWERS["gemma"])
    refs = load_refs()
    chk, lib = bt.Refs(), set(bt.library_ids())
    rows = [json.loads(line) for line in (QDIR / "test_v1.jsonl").read_text().splitlines()]
    out_rows, decisions = [], {}
    for r in rows:
        if r["source"] != "own":
            out_rows.append(r)
            continue
        i = r["id"]
        if i not in A or i not in B:
            raise SystemExit(f"missing review for {i}")
        oa, ob = overall(A[i]), overall(B[i])
        dec = {"id": i, "type": r["type"], "reviewer_1": oa, "reviewer_2": ob}
        decisions[i] = dec
        if oa == "accept" and ob == "accept":
            dec["decision"] = "kept"
            r["audit"] = "kept"
            out_rows.append(r)
        elif oa != "accept" and ob != "accept":
            new, why = None, []
            fn, idx = r["draft"].split("#")
            draft = json.loads((QDIR / "own_drafts_v1" / fn).read_text())[int(idx)]
            if oa == "fixable" and ob == "fixable":
                for who, rv in (("reviewer_1", A[i]), ("reviewer_2", B[i])):
                    fx = rv.get("fix")
                    if not fx:
                        why.append(f"{who}: no fix given")
                        continue
                    nd = apply_fix(draft, fx, refs)
                    if not nd:
                        why.append(f"{who}: fix quote is not inside the named segment")
                        continue
                    row, errs = bt.check_item(chk, nd, lib)
                    if row:
                        new, dec["fix_source"] = row, who
                        break
                    why.append(f"{who}: fix fails the script check: {errs[:2]}")
            else:
                why.append(f"reviewers: {oa} / {ob}")
            if new:
                new.update(id=i, source="own", aligned=True, query_type=new["type"], status=bt.NOTE, draft=r["draft"], audit="fixed")
                out_rows.append(new)
                dec.update(decision="fixed", old={"question": r["question"], "answer": r["answer"]})
            else:
                dec.update(decision="removed", why=why)
        else:
            dec["decision"] = "disputed"
            r["audit"] = "disputed"
            r["audit_reasons"] = {"reviewer_1": A[i].get("summary"), "reviewer_2": B[i].get("summary")}
            out_rows.append(r)
    (QDIR / "test_v2.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out_rows))
    (AUD / "decisions.json").write_text(json.dumps(decisions, indent=1))
    c = Counter((d["type"], d["decision"]) for d in decisions.values())
    print(json.dumps({f"{t}/{k}": v for (t, k), v in sorted(c.items())}, indent=1))
    print("totals", dict(Counter(d["decision"] for d in decisions.values())), "test_v2 rows", len(out_rows))


def cmd_build_v3() -> None:
    """Aditya's ruling (2026-12-16): disputed items follow reviewer 1 (GPT-6.3 Astra).
    R1 accept -> kept as is. R1 fixable -> R1 fix applied to the draft; used only if the script check passes,
    else removed (same rule as for the 'fixed' items). Input test_v2.jsonl, output test_v3.jsonl."""
    import build_test_questions as bt
    A = load_reviews(REVIEWERS["gpt"])
    refs = load_refs()
    chk, lib = bt.Refs(), set(bt.library_ids())
    decisions = json.loads((AUD / "decisions.json").read_text())
    rows = [json.loads(line) for line in (QDIR / "test_v2.jsonl").read_text().splitlines()]
    out_rows, log = [], {}
    for r in rows:
        if r.get("audit") != "disputed":
            out_rows.append(r)
            continue
        i = r["id"]
        oa = overall(A[i])
        ent = {"id": i, "type": r["type"], "reviewer_1": oa, "reviewer_2": decisions[i]["reviewer_2"]}
        if oa == "accept":
            r["audit"] = "disputed_kept_r1"
            out_rows.append(r)
            ent["decision"] = "kept_r1"
        elif oa == "fixable" and A[i].get("fix"):
            fn, idx = r["draft"].split("#")
            draft = json.loads((QDIR / "own_drafts_v1" / fn).read_text())[int(idx)]
            nd = apply_fix(draft, A[i]["fix"], refs)
            row, errs = (bt.check_item(chk, nd, lib) if nd else (None, ["fix quote is not inside the named segment"]))
            if row:
                row.update(id=i, source="own", aligned=True, query_type=row["type"], status=bt.NOTE,
                           draft=r["draft"], audit="disputed_fixed_r1")
                out_rows.append(row)
                ent.update(decision="fixed_r1", old={"question": r["question"], "answer": r["answer"]},
                           new={"question": row["question"], "answer": row["answer"]},
                           wording_changed=(row["question"] != r["question"] or row["answer"] != r["answer"]))
            else:
                ent.update(decision="removed", why=[str(e) for e in errs[:3]])
        else:
            ent.update(decision="removed", why=[f"reviewer_1 {oa}, no fix"])
        log[i] = ent
    (QDIR / "test_v3.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out_rows))
    (AUD / "decisions_v3_disputed.json").write_text(json.dumps(log, indent=1))
    print("disputed:", dict(Counter(e["decision"] for e in log.values())), "test_v3 rows", len(out_rows))
    print(json.dumps({f"{t}/{k}": v for (t, k), v in sorted(Counter((e["type"], e["decision"]) for e in log.values()).items())}, indent=1))


if __name__ == "__main__":
    {"report": cmd_report, "build": cmd_build, "build_v3": cmd_build_v3}.get(sys.argv[1] if len(sys.argv) > 1 else "", lambda: print(__doc__))()
