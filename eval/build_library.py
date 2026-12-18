"""Choose the ~60-meeting AMI test library and prepare its reference data and audio.

Commands (run from the repo root):
  select    write eval/data/library.json (meeting list with the reason for each pick)
  prepare   build reference.json / reference.rttm / transcript.txt for every library meeting
            and download the Mix-Headset audio (CC BY 4.0) that is missing

Selection rule (deterministic, no hand picking):
  1. Dev series stay in: ES2004, IS1009, TS3003 (all four parts a-d) and EN2002 (a-d).
  2. Scenario series (ES, IS, TS) need all four parts a-d in the AMI manual annotation, in QMSum
     and in MISeD. More series are added in the order of sha1("audioqa-library-v1:" + series)
     until the target per type is reached: ES 5 series, IS 4, TS 3 (48 meetings with the dev series).
  3. Non-scenario meetings (EN): no QMSum / MISeD coverage exists. EN2001 (a, b, d, e), EN2002 (a-d),
     EN2003a, EN2004a, EN2005a, EN2006a: 12 meetings.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "eval" / "data"
RAW = DATA / "raw"
sys.path.insert(0, str(ROOT / "eval"))

DEV_MEETINGS = ["ES2004a", "IS1009a", "TS3003a", "EN2002a"]
DEV_SERIES = ["ES2004", "IS1009", "TS3003", "EN2002"]
TARGET_SERIES = {"ES": 5, "IS": 4, "TS": 3}
NON_SCENARIO = ["EN2001a", "EN2001b", "EN2001d", "EN2001e", "EN2002a", "EN2002b", "EN2002c", "EN2002d",
                "EN2003a", "EN2004a", "EN2005a", "EN2006a"]
SEED = "audioqa-library-v1:"


def qmsum_ids() -> dict[str, int]:
    out = {}
    for p in (RAW / "qmsum/repo/data/ALL").glob("*/*.json"):
        if p.stem[:2] in ("ES", "IS", "TS"):
            out[p.stem] = len(json.loads(p.read_text())["specific_query_list"])
    return out


def misd_ids() -> dict[str, int]:
    out: dict[str, int] = {}
    for sp in ("test", "train", "validation"):
        for line in (RAW / "misd/repo/mised" / f"{sp}.jsonl").read_text().splitlines():
            d = json.loads(line)
            mid = d["meeting"]["meetingId"]
            turns = d["dialog"]["dialogTurns"] if "dialogTurns" in d["dialog"] else d["dialog"][0]["dialogTurns"]
            out[mid] = out.get(mid, 0) + len(turns)
    return out


def ami_ids() -> set[str]:
    return {f.split(".")[0] for f in os.listdir(RAW / "ami_manual" / "words")}


def select() -> dict:
    ami, qm, mi = ami_ids(), qmsum_ids(), misd_ids()
    series: dict[str, list[str]] = {}
    for m in sorted(ami):
        if m[:2] in ("ES", "IS", "TS"):
            series.setdefault(m[:-1], []).append(m)
    full = {s: ms for s, ms in series.items()
            if [m[-1] for m in ms] == list("abcd") and all(m in qm and m in mi for m in ms)}
    picked: dict[str, str] = {}  # series -> reason
    for typ, n in TARGET_SERIES.items():
        cand = sorted((s for s in full if s.startswith(typ)),
                      key=lambda s: hashlib.sha1((SEED + s).encode()).hexdigest())
        order = [s for s in DEV_SERIES if s in full and s.startswith(typ)]
        order += [s for s in cand if s not in order]
        for s in order[:n]:
            picked[s] = "dev series (part a is the dev meeting and a distractor; parts b-d are test meetings)" if s in DEV_SERIES else \
                f"hash rank {cand.index(s) + 1} of {len(cand)} complete {typ} series"
    meetings = []
    for s, why in picked.items():
        for m in full[s]:
            meetings.append({"id": m, "type": "scenario", "series": s, "qmsum_questions": qm.get(m, 0),
                             "misd_dialogs_turns": mi.get(m, 0), "dev": m in DEV_MEETINGS, "reason": why})
    for m in NON_SCENARIO:
        assert m in ami, m
        meetings.append({"id": m, "type": "non-scenario", "series": m[:-1], "qmsum_questions": 0,
                         "misd_dialogs_turns": 0, "dev": m in DEV_MEETINGS,
                         "reason": "non-scenario, no public question set; own questions only"})
    return {"seed": SEED, "meetings": meetings,
            "complete_series_available": {t: sum(1 for s in full if s.startswith(t)) for t in ("ES", "IS", "TS")}}


def cmd_select(_a) -> None:
    lib = select()
    (DATA / "library.json").write_text(json.dumps(lib, indent=1))
    ms = lib["meetings"]
    print(len(ms), "meetings;", sum(1 for m in ms if m["type"] == "scenario"), "scenario;", lib["complete_series_available"])
    print(" ".join(m["id"] for m in ms))


def cmd_prepare(_a) -> None:
    import prepare_data as pdt

    lib = json.loads((DATA / "library.json").read_text())
    ids = [m["id"] for m in lib["meetings"]]
    for m in ids:
        if (DATA / m / "reference.json").exists():
            continue
        ref = pdt.build_reference(m)
        out = DATA / m
        out.mkdir(parents=True, exist_ok=True)
        (out / "reference.json").write_text(json.dumps(ref, indent=1, ensure_ascii=False))
        pdt.write_rttm(ref, out / "reference.rttm")
        with open(out / "transcript.txt", "w") as f:
            for s in ref["segments"]:
                f.write(f"[{s['start']:8.2f}-{s['end']:8.2f}] {s['speaker']}({s['role']}): {s['text']}\n")
        print(f"{m}: {len(ref['segments'])} segments, {len(ref['words'])} words, {ref['duration']:.0f}s", flush=True)
    (DATA / "audio").mkdir(parents=True, exist_ok=True)
    for m in ids:
        wav = DATA / "audio" / f"{m}.wav"
        if wav.exists() and wav.stat().st_size > 1000:
            continue
        ok = pdt.fetch_audio_mirror(m, wav)
        print("audio", m, "ok" if ok else "FAILED", flush=True)


def cmd_doc(_a) -> None:
    """Write eval/data/LIBRARY.md from library.json, the references and eval/questions/test_v1.jsonl."""
    lib = json.loads((DATA / "library.json").read_text())
    qs = [json.loads(line) for line in (ROOT / "eval/questions/test_v1.jsonl").read_text().splitlines()]
    index = {}
    for p in (ROOT / "eval/results/library").glob("index_*.json"):
        index[p.stem[6:]] = json.loads(p.read_text())
    rows, tot_s, tot_w = [], 0.0, 0
    for m in lib["meetings"]:
        ref = json.loads((DATA / m["id"] / "reference.json").read_text())
        n_sp = len(ref["speakers"])
        mq = [q for q in qs if m["id"] in q["meetings"] or m["id"] in q.get("gold", {})]
        cnt = lambda src: sum(1 for q in mq if q["source"] == src and not q.get("cross"))  # noqa: E731
        rows.append((m, ref["duration"], len(ref["words"]), n_sp, cnt("qmsum"), cnt("misd"), cnt("own"),
                     sum(1 for q in mq if q.get("cross"))))
        tot_s += ref["duration"]
        tot_w += len(ref["words"])
    L = ["# Test library: 60 AMI meetings", "",
         "Made by `eval/build_library.py` (select, prepare, doc). Audio: AMI Mix-Headset (CC BY 4.0), 16 kHz. Reference: AMI manual annotation v1.6.2 (CC BY 4.0). "
         "All counts come from the files in `eval/data/` and `eval/questions/test_v1.jsonl`.", "",
         "## Selection rule", "",
         "The rule has no hand picking. It is in the docstring of `eval/build_library.py` and in `eval/data/library.json` (with the reason for each meeting).", "",
         "1. The 4 dev meetings stay in the library as distractors: ES2004a, IS1009a, TS3003a, EN2002a. Their questions are not in `test_v1.jsonl`; "
         "no question of the test set has evidence in a dev meeting. The other parts of the dev series (ES2004b-d, IS1009b-d, TS3003b-d, EN2002b-d) are test meetings: "
         "the decided retrieval design was tuned on questions of the dev meetings only.",
         "2. Scenario meetings (ES, IS, TS: the remote-control design project, 4 meetings a-d per team). Only teams with all four parts in the AMI annotation, in QMSum and in MISeD can be chosen "
         f"(complete series available: {lib['complete_series_available']}). The three dev series are in. More series are added in the order of the SHA-1 of "
         f"`{lib['seed']}<series>` until ES 5, IS 4, TS 3 series are reached. Whole series (a-d) are kept so that questions across recordings of one team are possible.",
         "3. Non-scenario meetings (EN, natural conversation, no role labels): QMSum and MISeD do not cover them, so they have own questions only. EN2001 (a, b, d, e), EN2002 (a-d), EN2003a, EN2004a, EN2005a, EN2006a.",
         "4. Not chosen: IB, IN (other non-scenario sets), and the remaining ES/IS/TS series. Reason: 60 meetings were the target size. Nothing else was tested.", "",
         "## Library size", "",
         f"- Meetings: {len(rows)} ({sum(1 for r in rows if r[0]['type'] == 'scenario')} scenario, {sum(1 for r in rows if r[0]['type'] != 'scenario')} non-scenario).",
         f"- Audio: {tot_s / 3600:.2f} h ({tot_s:.0f} s, reference span first to last annotated word). Reference words: {tot_w}."]
    for ek, d in index.items():
        for ck, c in d["chunkers"].items():
            L.append(f"- Chunks, {ck}, library index: {c['chunks']} (mean {c['mean_words']} words, max {c['max_words']}); index time {c['index_total_s']} s with {ek}; SQLite file {c['db_bytes'] / 1e6:.1f} MB.")
    L += ["", "## Licences", "",
          "- AMI audio and annotations: CC BY 4.0 (documented, `eval/data/raw/ami_manual/LICENCE.txt`).",
          "- QMSum: MIT (documented, file in the repository).",
          "- MISeD: no licence file in the repository and no licence reported by the GitHub API (not found, checked 15 Dec 2026). Used for local tests only; its question text is not redistributed outside `eval/questions/`.", "",
          "## Meetings", "",
          "Question counts count each question once under its first meeting, except the last column (cross-recording questions with evidence in this meeting). "
          "Own = AI-drafted, needs spot-check.", "",
          "| Meeting | Type | Series | Dev | Audio min | Ref words | Speakers | QMSum q | MISeD q | Own q | Cross q | Reason |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for m, dur, nw, nsp, a, b, c, x in rows:
        L.append(f"| {m['id']} | {m['type']} | {m['series']} | {'yes' if m['dev'] else ''} | {dur / 60:.1f} | {nw} | {nsp} | {a} | {b} | {c} | {x} | {m['reason']} |")
    (DATA / "LIBRARY.md").write_text("\n".join(L) + "\n")
    print("wrote", DATA / "LIBRARY.md")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("select").set_defaults(fn=cmd_select)
    sub.add_parser("prepare").set_defaults(fn=cmd_prepare)
    sub.add_parser("doc").set_defaults(fn=cmd_doc)
    a = ap.parse_args()
    a.fn(a)
