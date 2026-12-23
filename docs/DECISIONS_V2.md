# Audio Q&A — decisions (rebuild, Dec 2026)

Older docs/archive/DECISIONS.md is superseded.

| Date | Stage | Decision | Basis |
|---|---|---|---|
| 2026-12-14 | Scope | Scope fixed: docs/SCOPE.md. English only, no fine-tuning. | Aditya |
| 2026-12-14 | Speech | ASR Cohere Transcribe 2.0; diarization Nemotron-3-Diarization; Whisper + pyannote as baseline. | Aditya; resources/research/speech-stack.md |
| 2026-12-15 | Speech | Measured: Cohere+Nemotron WER 20.2 %, cpWER 25.6 %, speaker accuracy 93.3 %, DER 28.5 % (missed 26.5 %); Whisper+pyannote 27.1 / 36.8 / 88.6 / 15.8 %. ~15× faster. | eval/results/SPEECH.md |
| 2026-12-15 | Speech | Test mixed stack Cohere ASR + pyannote diarization; the test result decides the diarizer. | Aditya (D1) |
| 2026-12-15 | Speech | Diarizer stays Nemotron. Test: Cohere+Nemotron cpWER 25.6 %, speaker accuracy 93.3 %, ~7 s per 14 min; Cohere+pyannote 29.2 % / 90.5 %, DER 15.8 % (vs 28.5 %), ~28 s. Word-speaker accuracy matters more for citations. | Aditya; eval/results/SPEECH.md |
| 2026-12-15 | Retrieval | Store: SQLite (FTS5 keyword + sqlite-vec vectors; recordings, speakers, chats in one file; own RRF fusion). | Aditya (Q1 b) |
| 2026-12-15 | Retrieval | Embedder on GPU while indexing, on CPU for questions (one model on the GPU at a time). | Aditya (Q2 a) |
| 2026-12-15 | Retrieval | Test questions: public QMSum + MISeD (aligned to AMI times) + own questions (EN2002a, unanswerable, cross-meeting). Final eval set decided later. | Aditya (Q3 b) |
| 2026-12-16 | Retrieval | R1 chunks: speaker-turn windows ~250 words, 2-turn overlap, with header (best R@600w 0.94). | Aditya; eval/results/RETRIEVAL.md |
| 2026-12-16 | Retrieval | R2 search: hybrid (FTS5 BM25 + dense, RRF) + Qwen3-Reranker-0.6B on top 20 (R@1 0.60 → 0.75; refusal AUROC 0.74; +~0.36 s). | Aditya; RETRIEVAL.md §5 |
| 2026-12-16 | Retrieval | R3 embedder: harrier-oss-v1-0.6b (MIT; CPU query p50 102 ms). | Aditya; RETRIEVAL.md §4 |
| 2026-12-16 | Retrieval | R4: retrieval by default; whole-transcript mode only if the full evaluation shows a clear gain (dev: 11/16 vs 12/16, n too small). | Aditya; RETRIEVAL.md |
| 2026-12-16 | Retrieval | R7 multi-recording merge: decided in the full evaluation (7 dev questions too few). | Aditya |
| 2026-12-16 | Evaluation | Bigger corpus: ~60 AMI meetings searched as one library; the 4 dev meetings are kept out of the final scores. Own questions get larger, multi-turn / multi-place evidence. Retrieval choices are re-tested on this library. | Aditya (b) |
| 2026-12-16 | Retrieval | A1: chunks changed to speaker-turn ~500 words + header (60-meeting library: R@1 0.645 vs 0.590 scoped, all-places@10 0.925 vs 0.825; rerank +0.5 s). Replaces the 250-word choice. | Aditya; eval/results/RETRIEVAL_LIBRARY.md |
| 2026-12-16 | App | A2: recording picker; chat searches "this recording" by default, user can add recordings or pick "all". | Aditya |
| 2026-12-16 | Evaluation | The 210 AI-drafted questions are audited by independent reviewer models from other families, not by the drafting model. Free reviewers only: GPT-6.3 Astra via the Codex subscription + Gemma 4 31B (open weights, 4-bit) on Kaggle free T4 x2. Nous Portal free tier has only Solar Mini (too weak). No Kaggle Model Proxy spend. | Aditya |
| 2026-12-15 | Retrieval | Chunking, search method, embedder, long context vs search, multi-recording merge: decided by test results. | Aditya (decide by test) |


## 2026-12-16 Audit ruling (Aditya)
Gemma 4 31B agrees with almost everything (accepted 168 of 210; GPT accepted 81). Aditya rules: trust GPT-6.3 Astra over Gemma when they disagree. So the 101 disputed own items follow GPT: apply its fixes to the 94 "GPT fixable, Gemma accept" items and re-check each fix with the existing check script. Items answers were generated for under the old wording must be regenerated and re-judged in Stage 5. Gemma verdicts stay in the repo as a second opinion only.


## 2026-12-16 Answer setup (Aditya, working choice)
qwen3.5:9b via Ollama, top-5 chunks, refusal = the model's own answerable flag only (no reranker floor). Basis: eval/results/ANSWER.md (judge GPT-6.3 Astra; 119 audited dev questions). Stage 5 re-tests it on the final question set (GPT fixes applied) and flags it if the ranking changes. Judge note: Gemma never judged answers; it only filtered own-question items.


## 2026-12-16 Stage 5 set-up (Aditya)
- GPT fixes applied (`eval/audit_report.py build_v3` -> `eval/questions/test_v3.jsonl`, log `audit/decisions_v3_disputed.json`): 73 fixes pass the check script, 7 GPT-accepted items kept, 21 fixes fail the check and are removed (same rule as before). test_v3: 1,179 questions.
- Final set: held-out only. The 142 test_v3 questions that were in the Stage-4 subset are left out: 1,037 questions (public 751 answerable / 176 unanswerable; own 76 / 34).
- Configurations: qwen3.5:9b k5, qwen3.5:9b k8, ministral-3:8b k5.
- Judge: GPT-6.3 Astra on all answers; Gemma 4 31B (Kaggle T4 x2) as a second judge on the calibration subset.
- Calibration: Aditya labels 100 answers by hand (stratified: answered / refused / unanswerable).


## 2026-12-20 LangChain (Aditya)
- Rule: test LangChain in every place where it can replace project code; use it only where it is equal or better (`eval/langchain_ab/PLAN.md`, written before the runs).
- Used (identical outputs, equal latency): prompt template, Pydantic parsing / structured output, `ChatOllama`, the SQLite hybrid search as a LangChain retriever, the reranker as a document compressor, the question flow as an LCEL chain (`audioqa/lc.py`, `audioqa/pipeline.py`). Results: `eval/langchain_ab/RESULTS.md`.
- Not used: LangChain cross-encoder reranker and text splitter (worse), `SQLiteVec` (no recording filter).
- Open: `HuggingFaceEmbeddings` and `BM25Retriever` + `EnsembleRetriever` are equal on development data; a held-out run needs Aditya's approval.
- The eval scripts keep the earlier HTTP client (`audioqa/answer.py`) so that recorded runs stay reproducible.


## 2026-12-22 Application (Aditya)
- Main screen: question first (mockup B). The transcript opens beside the conversation.
- Web framework: FastAPI and React.
- Installer: a small script and uv, one command for Linux and one for Windows. This replaces "the same command on every system" in SCOPE.md: PowerShell and Unix shells cannot run the same command on a clean computer.
- Computers without a supported NVIDIA card: the installer checks first and stops with a clear message. Mac and AMD wait for pipeline work.
- First version: add files, progress with time left, transcript, rename speakers, ask, citations that play, clear refusals, installer. Second version: search in the transcript, export, suggested questions, tray icon, start with the computer, installable page.
- Licence: MIT.


## 2026-12-22 Audit of the application (Aditya)
- Long recordings with one speaker: the pipeline cuts long turns into passages. The app checks the size of the prompt.
- Incomplete or damaged files: add them with a visible warning.
- Frozen answer model: stop an answer after 120 s.
- Files with several audio tracks: mix all tracks.

## 2026-12-22 Second version of the application (Aditya)
- Layout: the meeting table on the left, the answer in the middle, notes on demand. Chosen from four rounds of clickable prototypes.
- Look: calm poster style. White or dark background, bold type, yellow only as a marker, one colour for each voice.
- A line from a phrase of the answer to the words behind it appears on hover or click, not all the time.
- Features: hear the proof, marks for words that were said, context of a quote, word trail, clips, notes, closest lines for a refusal, full transcript with search, corrections, search in all recordings, exports, suggested questions, tray icon, start with the computer (on by default, with a switch), installable page, light and dark.
- "Ask only what one person said" is added only after a test shows that answers do not get worse.
- Code of the application has no comments.

## 2026-12-23 Open points of the second version (Aditya)
- "Ask only what one person said" waits for the result of the speaker label test of the pipeline (`eval/answer_v2/PLAN.md`).
- The comments in the pipeline and evaluation files stay. The code of the application has none.
- Aditya tries the application first. The public release is prepared after that.
