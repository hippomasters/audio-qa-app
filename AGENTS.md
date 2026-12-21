# Audio Q&A — agent rules

- Scope: `docs/SCOPE.md`. Do not add anything outside it. Out of scope: Hindi, fine-tuning, live recording, summaries, accounts, cloud hosting, per-OS app builds.
- Owner: Aditya Gadwal. He makes every real decision. Give facts and options; never choose for him.
- Decisions are made at their own stage (retrieval design, embedding model, reranker, answer model, evaluation details). Do not fix them early.
- Speech models (decided): Cohere Transcribe 2.0 (ASR) and NVIDIA Nemotron-3-Diarization. Whisper + pyannote are only a baseline for comparison.
- Latency matters at every stage. Measure it; do not estimate it as fact.
- Every number must come from a real run or document. Mark it measured / documented / not found.
- Old docs in `docs/archive/` (DECISIONS.md, PROPOSAL.md, FEATURES.md, *.html) are superseded. Do not follow them.
- `audioqa/` and `eval/` contain unreviewed drafts. Do not treat them as approved code.
- Secrets (HF token in `~/.config/audio-qa/`) never go into chat, logs, argv, commits or repo files.
- User-facing docs use ASD-STE100 English.
- No git commits or pushes unless the task says so. Run `chown -R 1000:1000` on new files under `/workspace/hermes`.
- Compute rule (Aditya): this project uses the laptop GPU (RTX 4070) for its GPU work, because the app runs there. Thermal rule (balanced for speed): one GPU job at a time; CPU threads ≤ 12; pause only when the CPU package reaches 95 °C and resume at 90 °C (the CPU limit is 100 °C). Do not stop work for temperatures below 95 °C. (LLM judging later uses the free Kaggle Model Proxy API, not a GPU.)
- Rule from 2026-12-16 (Aditya; replaces the compute rule above for evaluations): big evaluation runs go to Kaggle (free T4 x2; max 2 GPU sessions at a time). The laptop runs only a subset, and only for what needs the laptop (latency of the app). Each subset gets a stated sample size and statistics: n per cell, 95 % intervals (bootstrap or Wilson); cells with n < 30 are flagged.
- GPU jobs on the laptop run under `~/.local/bin/omen-fanmax <cmd>`; one model on the GPU at a time (8 GB).
