# Audio Q&A — agent rules

- Find code: read `MAP.md` up to `<!-- files -->`, or run `python scripts/code_map.py --find NAME`. After you change code, run `python scripts/code_map.py` and correct what it reports.
- Scope: `docs/SCOPE.md`. Do not add anything outside it. Out of scope: Hindi, fine-tuning, live recording, summaries, accounts, cloud hosting, per-OS app builds.
- Owner: Aditya Gadwal. He makes every real decision. Give facts and options; never choose for him.
- Decisions are made at their own stage (retrieval design, embedding model, reranker, answer model, evaluation details). Do not fix them early.
- Speech models (decided): Cohere Transcribe 2.0 (ASR) and NVIDIA Nemotron-3-Diarization. Whisper + pyannote are only a baseline for comparison.
- Latency matters at every stage. Measure it; do not estimate it as fact.
- Every number must come from a real run or document. Mark it measured / documented / not found.
- Old docs in `docs/archive/` (DECISIONS.md, PROPOSAL.md, FEATURES.md, *.html) are superseded. Do not follow them.
- `audioqa/` and `eval/` contain unreviewed drafts. Do not treat them as approved code.
- No comments or docstrings in the code of the application (`audioqa/app`, `tests/app`, `scripts`, installers). Descriptions go into `MAP.md`.
- Secrets (HF token in `~/.config/audio-qa/`) never go into chat, logs, argv, commits or repo files.
- User-facing docs use ASD-STE100 English.
- No git commits or pushes unless the task says so. Run `chown -R 1000:1000` on new files under `/workspace/hermes`.
- Compute rule (Aditya): the app and its speed tests run on the laptop GPU (RTX 4070). Big evaluation runs go to Kaggle (free T4 x2; max 2 GPU sessions at a time). The laptop runs only small subsets of an evaluation.
- Statistics: state n per cell and 95 % intervals (bootstrap or Wilson). Flag cells with n < 30.
- Laptop heat: CPU threads ≤ 12; pause only when the CPU package reaches 95 °C and resume at 90 °C (the CPU limit is 100 °C).
- GPU jobs on the laptop run under `~/.local/bin/omen-fanmax <cmd>`; one model on the GPU at a time (8 GB).
