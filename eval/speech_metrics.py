"""Speech metrics: normalised WER, cpWER and DER. Pure functions, no GPU."""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
from rapidfuzz.distance import Levenshtein
from scipy.optimize import linear_sum_assignment


@lru_cache(maxsize=1)
def _normalizer():
    """Whisper English text normaliser (lower case, numbers, spelling, removes uh/um/hmm/mm)."""
    from huggingface_hub import snapshot_download
    from transformers.models.whisper.english_normalizer import EnglishTextNormalizer

    d = snapshot_download("openai/whisper-base", local_files_only=True, allow_patterns=["normalizer.json"])
    return EnglishTextNormalizer(json.loads((Path(d) / "normalizer.json").read_text()))


def normalise(text: str) -> list[str]:
    """Text -> list of normalised words."""
    return _normalizer()(text).split()


def edit_counts(ref: list[str], hyp: list[str]) -> dict:
    """Word-level edit counts between two word lists."""
    ops = Levenshtein.opcodes(ref, hyp)
    sub = dele = ins = 0
    for op in ops:
        if op.tag == "replace":
            n_r, n_h = op.src_end - op.src_start, op.dest_end - op.dest_start
            sub += min(n_r, n_h)
            dele += max(0, n_r - n_h)
            ins += max(0, n_h - n_r)
        elif op.tag == "delete":
            dele += op.src_end - op.src_start
        elif op.tag == "insert":
            ins += op.dest_end - op.dest_start
    n = len(ref)
    errors = sub + dele + ins
    return {"ref_words": n, "hyp_words": len(hyp), "sub": sub, "del": dele, "ins": ins,
            "errors": errors, "wer": errors / n if n else float("nan")}


def wer(ref_text: str, hyp_text: str) -> dict:
    return edit_counts(normalise(ref_text), normalise(hyp_text))


def cpwer(ref_by_speaker: dict[str, str], hyp_by_speaker: dict[str, str]) -> dict:
    """Concatenated minimum-permutation WER.

    Each speaker's words are joined in time order. Reference and hypothesis speakers are matched
    one to one so that the total number of word errors is smallest (assignment problem). Extra
    hypothesis speakers count their words as insertions; unmatched reference speakers count as deletions.
    """
    refs = {k: normalise(v) for k, v in ref_by_speaker.items()}
    hyps = {k: normalise(v) for k, v in hyp_by_speaker.items()}
    rk, hk = list(refs), list(hyps)
    size = max(len(rk), len(hk))
    cost = np.zeros((size, size))
    for i in range(size):
        for j in range(size):
            r = refs[rk[i]] if i < len(rk) else []
            h = hyps[hk[j]] if j < len(hk) else []
            cost[i, j] = Levenshtein.distance(r, h)
    rows, cols = linear_sum_assignment(cost)
    total = sum(len(v) for v in refs.values())
    errors = int(sum(cost[i, j] for i, j in zip(rows, cols)))
    mapping = {rk[i]: (hk[j] if j < len(hk) else None) for i, j in zip(rows, cols) if i < len(rk)}
    return {"ref_words": total, "errors": errors, "cpwer": errors / total if total else float("nan"),
            "ref_speakers": len(rk), "hyp_speakers": len(hk), "mapping": mapping}


def token_stream(items: list[tuple[str, float, float, str]]) -> list[tuple[str, float, float, str]]:
    """(word, start, end, speaker) items -> normalised tokens, each keeping time and speaker.

    Words are normalised one by one, so a word that the normaliser removes (uh, mm) is dropped.
    """
    out = []
    for text, s, e, spk in items:
        for tok in normalise(text):
            out.append((tok, s, e, spk))
    return out


def speaker_accuracy(ref_tokens, hyp_tokens, mapping: dict[str, str | None]) -> dict:
    """Word-level speaker accuracy.

    Reference and hypothesis token streams are aligned (Levenshtein). For every token that matches
    in both, the hypothesis speaker must equal ``mapping[reference speaker]`` (the cpWER pairing).
    Returns the count of matched tokens and the count with the right speaker.
    """
    ref = [t[0] for t in ref_tokens]
    hyp = [t[0] for t in hyp_tokens]
    matched = right = 0
    for op in Levenshtein.opcodes(ref, hyp):
        if op.tag != "equal":
            continue
        for k in range(op.src_end - op.src_start):
            matched += 1
            if mapping.get(ref_tokens[op.src_start + k][3]) == hyp_tokens[op.dest_start + k][3]:
                right += 1
    return {"matched_words": matched, "right_speaker": right, "accuracy": right / matched if matched else float("nan")}


def deletion_profile(ref_tokens, hyp_tokens, top: int = 10) -> dict:
    """Which reference tokens are not matched (deleted or replaced), and how many of them
    overlap in time with a word of another reference speaker."""
    import bisect
    from collections import Counter

    ref = [t[0] for t in ref_tokens]
    hyp = [t[0] for t in hyp_tokens]
    missed: list[int] = []
    for op in Levenshtein.opcodes(ref, hyp):
        if op.tag in ("delete", "replace"):
            missed += range(op.src_start, op.src_end)
    by_start = sorted((t[1], t[2], t[3]) for t in ref_tokens)
    starts = [x[0] for x in by_start]

    def overlaps(tok) -> bool:
        _, s, e, spk = tok
        lo = bisect.bisect_left(starts, s - 10.0)
        hi = bisect.bisect_left(starts, e)
        return any(o[2] != spk and o[0] < e and o[1] > s for o in by_start[lo:hi])

    return {
        "ref_tokens": len(ref), "unmatched_ref_tokens": len(missed),
        "unmatched_in_overlap": sum(overlaps(ref_tokens[i]) for i in missed),
        "all_ref_in_overlap": sum(overlaps(t) for t in ref_tokens),
        "top_unmatched": Counter(ref[i] for i in missed).most_common(top),
    }


def read_rttm(path: str | Path):
    """RTTM file -> pyannote Annotation."""
    from pyannote.core import Annotation, Segment

    ann = Annotation()
    for line in Path(path).read_text().splitlines():
        p = line.split()
        if len(p) < 8 or p[0] != "SPEAKER":
            continue
        start, dur = float(p[3]), float(p[4])
        if dur > 0:
            ann[Segment(start, start + dur)] = p[7]
    return ann


def annotation_from_turns(turns: list[tuple[str, float, float]]):
    from pyannote.core import Annotation, Segment

    ann = Annotation()
    for spk, start, end in turns:
        if end > start:
            ann[Segment(start, end)] = spk
    return ann


def der(reference, hypothesis, uem: tuple[float, float], collar: float = 0.25, skip_overlap: bool = False) -> dict:
    """Diarization error rate (pyannote.metrics). ``collar`` is the total width removed around
    each reference boundary (pyannote.metrics convention). Overlapped speech is scored."""
    os.environ.setdefault("PYANNOTE_METRICS_ENABLED", "0")
    from pyannote.core import Segment, Timeline
    from pyannote.metrics.diarization import DiarizationErrorRate

    metric = DiarizationErrorRate(collar=collar, skip_overlap=skip_overlap)
    detail = metric(reference, hypothesis, uem=Timeline([Segment(*uem)]), detailed=True)
    total = detail["total"]
    return {
        "der": detail["diarization error rate"],
        "miss": detail["missed detection"] / total, "false_alarm": detail["false alarm"] / total,
        "confusion": detail["confusion"] / total, "ref_speech_s": total,
    }
