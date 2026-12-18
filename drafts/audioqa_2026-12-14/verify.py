"""Stage 9: citation verification and refusal.

Two gates, both deterministic:
1. Before generation: if the best rerank score is below ``refuse_below`` the
   recordings almost certainly do not cover the question -> refuse without an LLM call.
2. After generation: drop citations that were not in the context; if the model
   claims an answer but no valid citation remains, refuse.
"""

from __future__ import annotations

REFUSAL = "I couldn't find this in the recordings."


def should_refuse_early(scores: list[float], threshold: float) -> bool:
    return not scores or max(scores) < threshold


def verify(llm_out: dict, context_ids: list[str]) -> dict:
    """Return ``{'answer', 'answerable', 'citations': [chunk_id], 'reason'}``."""
    allowed = set(context_ids)
    seen: set[str] = set()
    valid = []
    for cid in llm_out.get("citations") or []:
        if cid in allowed and cid not in seen:
            seen.add(cid)
            valid.append(cid)
    answer = (llm_out.get("answer") or "").strip()
    if not llm_out.get("answerable"):
        return {"answer": answer or REFUSAL, "answerable": False, "citations": [], "reason": "model-refused"}
    if not valid:
        return {"answer": REFUSAL, "answerable": False, "citations": [], "reason": "no-valid-citation"}
    if not answer:
        return {"answer": REFUSAL, "answerable": False, "citations": [], "reason": "empty-answer"}
    return {"answer": answer, "answerable": True, "citations": valid, "reason": "ok"}
