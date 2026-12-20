"""LangChain A/B retrieval test on the laptop (PLAN.md rows R5-R9 and R11), development questions only.

Arms (all: search in the question's recording scope, top 20 to the reranker, ranked list kept):
  cur   current code: HFEmbedder (CPU) + hybrid (FTS5 + sqlite-vec, own RRF) + QwenReranker (GPU)
  lc    R5+R6: the same parts as a LangChain retriever + ContextualCompressionRetriever
  ce    R7: same hybrid list, reranked by HuggingFaceCrossEncoder + CrossEncoderReranker (our instruction, fp16, 1,536 tokens)
  hfe   R8: HuggingFaceEmbeddings for questions and for a re-built library index, then hybrid + QwenReranker
  ens   R9: BM25Retriever (rank_bm25) + our dense list, fused by EnsembleRetriever, then QwenReranker
  split R11: RecursiveCharacterTextSplitter chunks in a re-built index, then hybrid + QwenReranker
Run:  bench/run-env.sh <lc venv python> eval/langchain_ab/search_ab.py  -> eval/langchain_ab/laptop/search.json
"""
import gc
import json
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MAIN = Path.home() / "Documents/Hermes/audio-qa-app"
sys.path[:0] = [str(ROOT), str(ROOT / "eval")]

import torch  # noqa: E402

import thermal  # noqa: E402
from audioqa import lc  # noqa: E402
from audioqa.retrieval import CHUNKERS, Store, with_header  # noqa: E402
from audioqa.retrieval.chunking import Chunk, merge_turns  # noqa: E402
from audioqa.retrieval.embed import QUERY_TASK, SPECS, HFEmbedder  # noqa: E402
from audioqa.retrieval.rerank import INSTRUCT, QwenReranker, rerank_with  # noqa: E402
from audioqa.retrieval.search import hybrid  # noqa: E402
from audioqa.retrieval.store import Hit  # noqa: E402

DB = MAIN / "eval/results/library/db/harrier-0.6b/turn500_o2+hdr.sqlite"
TRANSCRIPTS = MAIN / "eval/results/transcripts_library"
LIBRARY = MAIN / "eval/data/library.json"
INPUTS = MAIN / "eval/evidence_pilot/cloud_data/dev_inputs.jsonl"
EMB = "harrier-0.6b"
POOL, RERANK_POOL = 50, 20
OUT = HERE / "laptop"


def segments(m):
    return json.loads((TRANSCRIPTS / f"{m}.json").read_text())["segments"]


def turn500(m):
    chunks = CHUNKERS["turn500_o2"](segments(m), m)
    return chunks, [with_header(c, f"{m}.wav") for c in chunks]


def split_chunks(m, splitter):
    turns = [t for t in merge_turns(segments(m)) if t["text"].strip()]
    lines, spans, pos = [], [], 0
    for t in turns:
        line = f"{t['speaker']}: {t['text']}"
        spans.append((pos, pos + len(line)))
        lines.append(line)
        pos += len(line) + 1
    chunks = []
    for d in splitter.create_documents(["\n".join(lines)]):
        a = d.metadata["start_index"]
        b = a + len(d.page_content)
        inside = [t for t, (s, e) in zip(turns, spans) if s < b and e > a]
        chunks.append(Chunk(m, len(chunks), inside[0]["start"], max(t["end"] for t in inside), d.page_content, [dict(t) for t in inside]))
    return chunks, [with_header(c, f"{m}.wav") for c in chunks]


def build_store(path, per_rec, encode):
    st = Store(str(path), SPECS[EMB].dim)
    t = time.perf_counter()
    for m, (chunks, texts) in per_rec.items():
        st.add_recording(m, f"{m}.wav")
        st.add_chunks(chunks, encode(texts), texts)
    return st, time.perf_counter() - t


def free():
    gc.collect()
    torch.cuda.empty_cache()


def ranked(hits):
    return [[h.chunk_id, h.recording_id, h.start, h.end] for h in hits]


class FnRetriever(lc.BaseRetriever):
    fn: object

    def _get_relevant_documents(self, query, *, run_manager):
        return self.fn(query)


def main():
    from langchain_classic.retrievers import ContextualCompressionRetriever, EnsembleRetriever
    from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
    from langchain_community.cross_encoders import HuggingFaceCrossEncoder
    from langchain_community.retrievers import BM25Retriever
    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    torch.set_num_threads(12)
    rows = [json.loads(l) for l in INPUTS.read_text().splitlines()]
    assert len(rows) == 119
    meetings = [m["id"] for m in json.loads(LIBRARY.read_text())["meetings"]]
    OUT.mkdir(parents=True, exist_ok=True)
    info = {}

    # ---- the two re-built indexes (GPU embedding, one model at a time)
    base = {m: turn500(m) for m in meetings}
    mean_chars = sum(len(c.text) for ch, _ in base.values() for c in ch) / sum(len(ch) for ch, _ in base.values())
    turns_all = [t for m in meetings for t in merge_turns(segments(m))]
    overlap = int(min(2 * sum(len(t["text"]) for t in turns_all) / len(turns_all), mean_chars / 2))
    splitter = RecursiveCharacterTextSplitter(chunk_size=int(mean_chars), chunk_overlap=overlap, add_start_index=True)
    split = {m: split_chunks(m, splitter) for m in meetings}
    tmp = Path(tempfile.mkdtemp(prefix="aqa_lc_ab_", dir=Path.home() / ".cache"))
    thermal.guard()
    emb_gpu = HFEmbedder(SPECS[EMB], "cuda", 1024)
    split_store, t_split = build_store(tmp / "split.sqlite", split, lambda tx: emb_gpu.encode_documents(tx, 16))
    emb_gpu.unload()
    del emb_gpu
    free()
    thermal.guard()
    hf_gpu = HuggingFaceEmbeddings(model_name=SPECS[EMB].hf_id, model_kwargs={"device": "cuda", "local_files_only": True,
                                   "model_kwargs": {"dtype": torch.float16}}, encode_kwargs={"normalize_embeddings": True, "batch_size": 16})
    import numpy as np
    hfe_store, t_hfe = build_store(tmp / "hfe.sqlite", base, lambda tx: np.asarray(hf_gpu.embed_documents(tx), dtype=np.float32))
    del hf_gpu
    free()
    info["index"] = {"split": {"chunks": sum(len(c) for c, _ in split.values()), "chunk_size_chars": int(mean_chars),
                               "overlap_chars": overlap, "index_s": t_split,
                               "mean_words": sum(c.n_words for c, _ in [(x, 0) for ch, _ in split.values() for x in ch]) / sum(len(c) for c, _ in split.values())},
                     "turn500": {"chunks": sum(len(c) for c, _ in base.values()), "mean_chars": mean_chars,
                                 "mean_words": sum(x.n_words for ch, _ in base.values() for x in ch) / sum(len(ch) for ch, _ in base.values())},
                     "hfe": {"index_s": t_hfe}}

    # ---- models for the question loop: embedders on the CPU, rerankers on the GPU (as in the app)
    store = Store(str(DB), SPECS[EMB].dim)
    emb = HFEmbedder(SPECS[EMB], "cpu", 512)
    hf_cpu = HuggingFaceEmbeddings(model_name=SPECS[EMB].hf_id, model_kwargs={"device": "cpu", "local_files_only": True,
                                   "model_kwargs": {"dtype": torch.float32}},  # same CPU precision as HFEmbedder
                                   encode_kwargs={"normalize_embeddings": True},
                                   query_encode_kwargs={"normalize_embeddings": True, "prompt": f"Instruct: {QUERY_TASK}\nQuery: "})
    rr = QwenReranker(device="cuda", max_length=1536)
    # R7: with the model's shipped chat template, sentence-transformers refuses query/document pairs
    # (first laptop run, 2026-12-20). Its error message names the fix: a chat template that renders both roles.
    # This template renders the same text as audioqa/retrieval/rerank.py (prefix, instruction, query, document, suffix).
    from audioqa.retrieval.rerank import PREFIX, SUFFIX
    template = (PREFIX + "<Instruct>: " + INSTRUCT
                + "\n<Query>: {{ messages | selectattr('role', 'eq', 'query') | map(attribute='content') | first }}"
                + "\n<Document>: {{ messages | selectattr('role', 'eq', 'document') | map(attribute='content') | first }}" + SUFFIX)
    ce_error = None
    try:
        ce = HuggingFaceCrossEncoder(model_name="Qwen/Qwen3-Reranker-0.6B", model_kwargs={
            "device": "cuda", "max_length": 1536, "local_files_only": True, "model_kwargs": {"dtype": torch.float16},
            # The model config sets a default web-search prompt; an empty named prompt keeps the query text unchanged.
            "prompts": {"none": ""}, "default_prompt_name": "none",
            "processor_kwargs": {"chat_template": template}})
        ce_rerank = CrossEncoderReranker(model=ce, top_n=RERANK_POOL)
        ce.score([("warm up", "warm up document")] * 4)
    except Exception as exc:  # noqa: BLE001  (recorded as an R7 failure; the other arms still run)
        ce_error = f"{type(exc).__name__}: {str(exc)[:300]}"
        free()
    info["R7_setup_error"] = ce_error
    for warm in ("warm up", "second warm up"):
        emb.encode_queries([warm], 1)
        hf_cpu.embed_query(warm)
        rr.score(warm, ["warm up document"] * 4)
    chunk_docs = {m: [lc.to_doc(Hit(None, c.id, m, c.start, c.end, c.text, 0.0, c.turns)) for c in base[m][0]] for m in meetings}
    for m in meetings:
        for d, text in zip(chunk_docs[m], base[m][1]):
            d.page_content = text  # BM25 sees the same header + text as FTS5
    bm25_cache = {}
    agree = []
    results = {a: {} for a in ("cur", "lc", "ce", "hfe", "ens", "split")}
    order = ["cur", "lc", "ce", "hfe", "ens", "split"]
    for n, r in enumerate(rows):
        if n % 10 == 0:
            thermal.guard()
            print(n, r["id"], flush=True)
        q, scope = r["question"], r["scope"]
        s = n % len(order)
        for arm in order[s:] + order[:s]:
            tm = {}
            if arm == "cur":
                t = time.perf_counter(); qv = emb.encode_queries([q])[0]; tm["embed"] = time.perf_counter() - t
                t = time.perf_counter(); hits = hybrid(store, q, qv, k=RERANK_POOL, recording_ids=scope); tm["search"] = time.perf_counter() - t
                t = time.perf_counter(); out = rerank_with(rr, q, hits); tm["rerank"] = time.perf_counter() - t
            elif arm == "lc":
                ret = lc.retriever(store, emb, rr, top_k=RERANK_POOL, pool=RERANK_POOL, recording_ids=scope)
                t = time.perf_counter(); docs = ret.invoke(q); tm["total"] = time.perf_counter() - t
                tm.update(ret.base_retriever.timings, **ret.base_compressor.timings)
                out = [d.metadata["hit"] for d in docs]
            elif arm == "ce" and ce_error:
                out, tm["error"] = [], ce_error
            elif arm == "ce":
                t = time.perf_counter(); qv = emb.encode_queries([q])[0]; tm["embed"] = time.perf_counter() - t
                t = time.perf_counter(); hits = hybrid(store, q, qv, k=RERANK_POOL, recording_ids=scope); tm["search"] = time.perf_counter() - t
                t = time.perf_counter()
                try:
                    docs = ce_rerank.compress_documents([lc.to_doc(h) for h in hits], q)
                    out = [d.metadata["hit"] for d in docs]
                except torch.cuda.OutOfMemoryError as exc:
                    free()
                    out, tm["error"] = [], f"CUDA out of memory: {str(exc)[:160]}"
                tm["rerank"] = time.perf_counter() - t
            elif arm == "hfe":
                t = time.perf_counter(); qv = np.asarray(hf_cpu.embed_query(q), dtype=np.float32); tm["embed"] = time.perf_counter() - t
                cur_qv = emb.encode_queries([q])[0]
                agree.append(float(np.dot(qv, cur_qv)))
                t = time.perf_counter(); hits = hybrid(hfe_store, q, qv, k=RERANK_POOL, recording_ids=scope); tm["search"] = time.perf_counter() - t
                t = time.perf_counter(); out = rerank_with(rr, q, hits); tm["rerank"] = time.perf_counter() - t
            elif arm == "ens":
                t = time.perf_counter(); qv = emb.encode_queries([q])[0]; tm["embed"] = time.perf_counter() - t
                key = tuple(scope or meetings)
                if key not in bm25_cache:
                    t = time.perf_counter()
                    bm25_cache[key] = BM25Retriever.from_documents([d for m in key for d in chunk_docs[m]], k=POOL)
                    tm["bm25_build"] = time.perf_counter() - t
                dense_r = FnRetriever(fn=lambda _q, qv=qv: [lc.to_doc(h) for h in store.dense_search(qv, POOL, scope)])
                ens = EnsembleRetriever(retrievers=[dense_r, bm25_cache[key]], weights=[0.5, 0.5], c=60, id_key="chunk_id")
                t = time.perf_counter(); docs = ens.invoke(q)[:RERANK_POOL]; tm["search"] = time.perf_counter() - t
                t = time.perf_counter(); out = rerank_with(rr, q, [d.metadata["hit"] for d in docs]); tm["rerank"] = time.perf_counter() - t
            else:
                t = time.perf_counter(); qv = emb.encode_queries([q])[0]; tm["embed"] = time.perf_counter() - t
                t = time.perf_counter(); hits = hybrid(split_store, q, qv, k=RERANK_POOL, recording_ids=scope); tm["search"] = time.perf_counter() - t
                t = time.perf_counter(); out = rerank_with(rr, q, hits); tm["rerank"] = time.perf_counter() - t
            results[arm][r["id"]] = {"ranked": ranked(out), "t": tm}
    # document-side agreement for R8: HuggingFaceEmbeddings index vectors vs the current library index
    doc_cos = []
    for m in meetings[:10]:
        for c in base[m][0][:5]:
            a = store.db.execute("SELECT v.embedding FROM chunks c JOIN chunks_vec v ON v.rowid=c.rowid WHERE c.id=?", (c.id,)).fetchone()
            b = hfe_store.db.execute("SELECT v.embedding FROM chunks c JOIN chunks_vec v ON v.rowid=c.rowid WHERE c.id=?", (c.id,)).fetchone()
            doc_cos.append(float(np.dot(np.frombuffer(a[0], np.float32), np.frombuffer(b[0], np.float32))))
    info["R8_vector_agreement"] = {"query_cos_min": min(agree), "query_cos_mean": sum(agree) / len(agree),
                                   "doc_cos_min": min(doc_cos), "doc_cos_mean": sum(doc_cos) / len(doc_cos), "n_docs": len(doc_cos)}
    (OUT / "search.json").write_text(json.dumps({"info": info, "results": results}))
    print("SEARCH_AB_COMPLETE", json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
