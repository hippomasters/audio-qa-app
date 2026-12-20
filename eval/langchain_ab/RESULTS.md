# LangChain A/B test: results

Rules and data: `PLAN.md` (written before the runs). All numbers: `RESULTS.json` (made by `score.py`).
Development questions only (119; 91 answerable with gold places). Laptop runs on AC power, fans at max.

## Decision per place

| Row | Place | LangChain part | Result | Decision |
|---|---|---|---|---|
| R1 | Answer prompt | `ChatPromptTemplate` | 3,552 of 3,552 saved prompts identical | **Use** (equal) |
| R2 | JSON parsing | `PydanticOutputParser` | 5,445 of 5,445 saved outputs give the same checked answer | **Use** (equal) |
| R3 | Model client | `ChatOllama` | Kaggle: 119/119 byte-identical answers. Laptop (n = 60): median generation 3.321 vs 3.320 s, p95 5.392 vs 5.385 s, intervals contain 0 | **Use** (equal) |
| R4 | Structured output | `with_structured_output` (Pydantic) | Kaggle: 119/119 byte-identical. Laptop: median +0.006 s (interval contains 0); p95 +0.020 s [+0.007, +0.020], inside the ±5 % band | **Use** (equal) |
| R5+R6 | Retriever + reranker step | `BaseRetriever` + `ContextualCompressionRetriever` | 119/119 identical rankings; search+rerank median 0.725 vs 0.727 s, intervals contain 0 | **Use** (equal) |
| R12 | Full question flow | LCEL chain | Unit test: same output as `Pipeline.ask`; parts R1–R6 are identical | **Use** (equal) |
| R7 | Reranker model call | `HuggingFaceCrossEncoder` + `CrossEncoderReranker` | Does not run with the model as shipped (needs our own chat template). With it: R@1 −2.2 points [−5.5, 0], MRR −1.1 [−2.8, +0.1], p95 latency +0.08 s [+0.01, +0.28] | **Keep ours** (worse) |
| R8 | Embedder | `HuggingFaceEmbeddings` | R@1, R@5, MRR identical; 115/119 identical rankings; latency equal. Vectors differ slightly (document cosine mean 0.984, min 0.936): it replaces line breaks and does not cut long chunks | Passes on development data; **needs a held-out confirmation run** (your approval) |
| R9 | Keyword search + fusion | `BM25Retriever` + `EnsembleRetriever` | R@1, R@5 identical; MRR +0.001 [0, +0.003]; latency equal; 102/119 identical rankings. `langchain-community` prints a notice that it is no longer maintained | Passes on development data; **needs a held-out confirmation run** (your approval) |
| R10 | Vector store | `SQLiteVec` | No metadata filter in the installed code, so it cannot limit search to the selected recordings | **Keep ours** (fails on paper) |
| R11 | Chunking | `RecursiveCharacterTextSplitter` | R@1 −4.4 points [−13.2, +4.4], MRR −4.0 [−9.3, +1.2], median latency +0.25 s [+0.18, +0.29]; all places in top 5 on multi-place questions 0.72 vs 0.83 (n = 18, small) | **Keep ours** (worse) |

## Notes

- **Laptop end-to-end check of the switched `Pipeline`** (`smoke_pipeline.py`, 5 development questions, reranker and answer model both on the 8 GB GPU): 5/5 same chunks as the saved Stage 4 run; 4/5 answer texts identical to the earlier laptop run. Ollama placed only 51 % of the model on the GPU because the reranker also held GPU memory, so generation was slower (median 7.3 s vs 3.3 s) and ran partly on the CPU. Control (`smoke_control.py`): under the same memory state the earlier HTTP client gives the same changed answer as LangChain, so the difference comes from the CPU offload, not from LangChain. GPU memory planning for the reranker and the answer model is an app-stage (Stage 6) item.
- G (Kaggle 2× T4, Ollama 0.40.23): the current client run twice also gave 119/119 identical answers, so the model is deterministic here and "identical" is a real match.
- Laptop generation latency: before each arm, a short different request clears Ollama's prompt cache. The arms send identical prompts, so without this the second and third arm would reuse the cached prompt.
- Integration finding: `RunnablePassthrough.assign` runs a step in a worker thread; the SQLite connection then fails. `audioqa/lc.py` runs retrieval as a plain sequence step.
- n = 91 for retrieval quality and n = 28 for unanswerable questions are small; multi-place cells (n = 18) are flagged.
