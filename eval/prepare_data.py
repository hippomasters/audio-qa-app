"""Build the AMI evaluation data: reference transcripts, RTTM, and audio.

Inputs (downloaded into eval/data/raw/, gitignored):
  * AMI manual annotations v1.6.2 (NXT XML):
      https://groups.inf.ed.ac.uk/ami/AMICorpusAnnotations/ami_public_manual_1.6.2.zip
  * Mix-Headset audio, either
      - the Edinburgh mirror:
        https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/<M>/audio/<M>.Mix-Headset.wav
      - or (fallback) the Hugging Face parquet export of the same Mix-Headset
        audio: diarizers-community/ami, config "ihm", split "test".

Outputs per meeting:
  eval/data/<M>/reference.json   segments (speaker/start/end/text) + words
  eval/data/<M>/reference.rttm   speaker turns for DER
  eval/data/audio/<M>.wav        16 kHz mono audio (gitignored)

Usage:
  python eval/prepare_data.py --meetings ES2004a IS1009a TS3003a EN2002a [--audio]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
import zipfile
try:  # downloaded XML is untrusted: prefer the hardened parser
    import defusedxml.ElementTree as ET
except ImportError:  # pragma: no cover
    import xml.etree.ElementTree as ET
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
DATA = EVAL_DIR / "data"
RAW = DATA / "raw"
MANUAL_ZIP_URL = "https://groups.inf.ed.ac.uk/ami/AMICorpusAnnotations/ami_public_manual_1.6.2.zip"
AUDIO_URL = "https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/{m}/audio/{m}.Mix-Headset.wav"
HF_PARQUET_URL = "https://huggingface.co/datasets/diarizers-community/ami/resolve/main/ihm/test-0000{i}-of-00003.parquet"
NITE = "{http://nite.sourceforge.net/}"
DEFAULT_MEETINGS = ["ES2004a", "IS1009a", "TS3003a", "EN2002a"]


def manual_dir() -> Path:
    d = RAW / "ami_manual"
    if not (d / "words").is_dir():
        d.mkdir(parents=True, exist_ok=True)
        z = d / "ami_public_manual_1.6.2.zip"
        if not z.exists():
            print("downloading", MANUAL_ZIP_URL)
            urllib.request.urlretrieve(MANUAL_ZIP_URL, z)
        with zipfile.ZipFile(z) as zf:
            zf.extractall(d)
    return d


def speaker_roles(mdir: Path, meeting: str) -> dict[str, dict]:
    tree = ET.parse(mdir / "corpusResources" / "meetings.xml")
    for m in tree.getroot():
        if m.get("observation") == meeting:
            return {
                s.get("nxt_agent"): {"role": s.get("role"), "global_name": s.get("global_name")}
                for s in m
            }
    return {}


def _join(tokens: list[tuple[str, bool]]) -> str:
    out = ""
    for tok, punc in tokens:
        if punc or not out:
            out += tok
        else:
            out += " " + tok
    return out.strip()


def load_words(mdir: Path, meeting: str, agent: str) -> tuple[list[dict], dict[str, int]]:
    """Return word list (incl. punctuation flagged) and nite:id -> index."""
    root = ET.parse(mdir / "words" / f"{meeting}.{agent}.words.xml").getroot()
    words, index = [], {}
    for el in root:
        wid = el.get(f"{NITE}id")
        index[wid] = len(words)
        tag = el.tag
        if tag != "w":
            words.append({"kind": tag})
            continue
        st, en = el.get("starttime"), el.get("endtime")
        words.append({
            "kind": "w",
            "text": (el.text or "").strip(),
            "start": float(st) if st else None,
            "end": float(en) if en else None,
            "punc": el.get("punc") == "true",
        })
    return words, index


_HREF = re.compile(r"#id\(([^)]+)\)(?:\.\.id\(([^)]+)\))?")


def build_reference(meeting: str) -> dict:
    mdir = manual_dir()
    roles = speaker_roles(mdir, meeting)
    segments, all_words = [], []
    for agent in "ABCDE":
        wfile = mdir / "words" / f"{meeting}.{agent}.words.xml"
        if not wfile.exists():
            continue
        words, index = load_words(mdir, meeting, agent)
        sroot = ET.parse(mdir / "segments" / f"{meeting}.{agent}.segments.xml").getroot()
        for seg in sroot:
            child = seg.find(f"{NITE}child")
            if child is None:
                continue
            m = _HREF.search(child.get("href", ""))
            if not m:
                continue
            a = index[m.group(1)]
            b = index[m.group(2)] if m.group(2) else a
            toks, times, seg_words = [], [], []
            for w in words[a:b + 1]:
                if w["kind"] != "w" or not w["text"]:
                    continue
                toks.append((w["text"], w["punc"]))
                if not w["punc"] and w["start"] is not None:
                    times.append((w["start"], w["end"]))
                    seg_words.append({"w": w["text"], "s": w["start"], "e": w["end"]})
            text = _join(toks)
            if not seg_words:
                continue  # vocal sounds only
            segments.append({
                "speaker": agent,
                "role": roles.get(agent, {}).get("role"),
                "start": round(min(t[0] for t in times), 3),
                "end": round(max(t[1] for t in times), 3),
                "text": text,
            })
            for w in seg_words:
                w["spk"] = agent
            all_words.extend(seg_words)
    segments.sort(key=lambda s: (s["start"], s["end"], s["speaker"]))
    for i, s in enumerate(segments):
        s["id"] = f"{meeting}-{i:04d}"
    all_words.sort(key=lambda w: (w["s"], w["e"]))
    return {
        "meeting_id": meeting,
        "source": "AMI Meeting Corpus manual annotations v1.6.2 (words + segments layers), CC BY 4.0",
        "speakers": roles,
        "duration": max(s["end"] for s in segments),
        "segments": [{k: s[k] for k in ("id", "speaker", "role", "start", "end", "text")} for s in segments],
        "words": all_words,
    }


def write_rttm(ref: dict, path: Path) -> None:
    """One RTTM turn per reference segment (word-boundary start/end)."""
    lines = []
    for s in ref["segments"]:
        dur = round(s["end"] - s["start"], 3)
        if dur <= 0:
            continue
        lines.append(f"SPEAKER {ref['meeting_id']} 1 {s['start']:.3f} {dur:.3f} <NA> <NA> {s['speaker']} <NA> <NA>")
    path.write_text("\n".join(lines) + "\n")


# ----------------------------------------------------------------- audio ---

def fetch_audio_mirror(meeting: str, out: Path) -> bool:
    try:
        print("trying Edinburgh mirror for", meeting)
        urllib.request.urlretrieve(AUDIO_URL.format(m=meeting), out)
        with open(out, "rb") as f:
            if f.read(4) != b"RIFF":
                raise ValueError("not a wav (mirror returned an error page)")
        return True
    except Exception as e:  # noqa: BLE001
        print("  mirror failed:", e)
        out.unlink(missing_ok=True)
        return False


def fetch_audio_hf(meetings: list[str]) -> dict[str, Path]:
    """Match HF diarizers-community/ami ihm/test rows to meetings.

    The parquet rows carry no meeting id, so each row is matched by its first
    speech timestamp and total duration against our reference (tolerance 1 s).
    """
    import io
    import pyarrow.parquet as pq
    import soundfile as sf

    hf_dir = RAW / "hf_ami_ihm_test"
    hf_dir.mkdir(parents=True, exist_ok=True)
    refs = {m: json.loads((DATA / m / "reference.json").read_text()) for m in meetings}
    found: dict[str, Path] = {}
    for i in range(3):
        pfile = hf_dir / f"test-0000{i}-of-00003.parquet"
        if not pfile.exists():
            print("downloading", pfile.name)
            urllib.request.urlretrieve(HF_PARQUET_URL.format(i=i), pfile)
        pf = pq.ParquetFile(pfile)
        for batch in pf.iter_batches(batch_size=1):
            row = batch.to_pylist()[0]
            starts = row["timestamps_start"]
            ends = row["timestamps_end"]
            if not starts:
                continue
            first, last = min(starts), max(ends)
            for m, ref in refs.items():
                if m in found:
                    continue
                r_first = ref["segments"][0]["start"]
                if abs(first - r_first) < 1.0 and abs(last - ref["duration"]) < 2.0:
                    data, sr = sf.read(io.BytesIO(row["audio"]["bytes"]))
                    out = DATA / "audio" / f"{m}.wav"
                    sf.write(out, data, sr)
                    print(f"  matched {m} -> {pfile.name} ({len(data)/sr:.0f}s @ {sr} Hz)")
                    found[m] = out
    return found


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--meetings", nargs="+", default=DEFAULT_MEETINGS)
    ap.add_argument("--audio", action="store_true", help="also fetch Mix-Headset audio")
    ap.add_argument("--hf-only", action="store_true", help="skip the Edinburgh mirror")
    args = ap.parse_args(argv)

    for m in args.meetings:
        ref = build_reference(m)
        out = DATA / m
        out.mkdir(parents=True, exist_ok=True)
        (out / "reference.json").write_text(json.dumps(ref, indent=1, ensure_ascii=False))
        write_rttm(ref, out / "reference.rttm")
        # Human-readable transcript for QA authoring / review.
        with open(out / "transcript.txt", "w") as f:
            for s in ref["segments"]:
                f.write(f"[{s['start']:8.2f}-{s['end']:8.2f}] {s['speaker']}({s['role']}): {s['text']}\n")
        print(f"{m}: {len(ref['segments'])} segments, {len(ref['words'])} words, {ref['duration']:.0f}s")

    if args.audio:
        (DATA / "audio").mkdir(parents=True, exist_ok=True)
        missing = []
        for m in args.meetings:
            wav = DATA / "audio" / f"{m}.wav"
            if wav.exists():
                continue
            if args.hf_only or not fetch_audio_mirror(m, wav):
                missing.append(m)
        if missing:
            got = fetch_audio_hf(missing)
            for m in missing:
                if m not in got:
                    print("WARNING: no audio for", m, file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
