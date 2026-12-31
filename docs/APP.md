# Audio Q&A: the application

For people who change the code. The README is for users.

## Parts

| Part | File | Task |
|---|---|---|
| Web page | `audioqa/app/web/` (React, TypeScript, Vite) | Everything the user sees. The build goes to `audioqa/app/static/`. |
| Server | `server.py`, `service.py` | HTTP interface on `127.0.0.1:47821`. One copy runs at a time. It refuses requests from other web sites. |
| Engine | `engine.py` | One thread runs all jobs, one at a time. Questions go before waiting recordings. |
| Worker | `worker.py`, `models.py` | A separate process with all model code. To cancel a job, the engine stops this process. |
| Answer model | `ollama.py` | Uses the Ollama that already runs, or starts one on port 47822. |
| Storage | `database.py`, `index.py` | `app.sqlite`: transcripts, names, questions, answers, notes. `index.sqlite`: the search index of the pipeline. |
| Playback position | `locate.py` | Finds the line inside a cited passage that supports the answer. |
| Corrections, exports | `corrections.py`, `exports.py` | A corrected line keeps its word times. Notes, transcript, subtitles and sound clips as files. |
| Desktop | `tray.py`, `autostart.py`, `shortcut.py`, `error_page.py` | Tray icon, start with the computer, menu entry, and a page that explains a failed start. |
| First start | `downloads.py`, `gpu_check.py` | Checks the graphics card and downloads missing models. |

Files are in `~/.local/share/audio-qa` (Linux) or `%LOCALAPPDATA%\audio-qa` (Windows). `AUDIOQA_HOME` changes the folder.

## Graphics memory (8 GB)

- Speech models and the answer model take turns. Speech to text and speaker detection also take turns.
- During questions, the answer model stays completely on the graphics card. The reranker keeps its weights in main memory and sends one layer at a time to the card. With both models on the card, only half of the answer model fits, and answers become slow (`eval/langchain_ab`: 4 to 28 s generation; now about 3 s).
- Main memory: the search models load in half precision. In full precision the worker needed about 6 GB, and Linux stopped it on a 16 GB laptop with 4 GB free.
- The Ollama that the application starts has no prompt cache in main memory (`LLAMA_ARG_CACHE_RAM=0`). With the cache, it grew by about 220 MB for each question. An Ollama that the user runs keeps its own settings.
- If the card is full during speech to text, the batch becomes smaller and the job starts again.
- After 30 minutes without work, the models leave the graphics card. They also leave it when the application stops, also when the Ollama of the user runs the answer model.

## Behaviour that is easy to miss

- The marks in an answer compare words, not meaning. They help to check an answer, but they do not prove it.
- Suggested questions: the answer model writes six, and the application asks each one. A question must not claim that something happened or name a person. Only questions with an answer are shown, at most three. This runs only while the page is open and nothing else waits.
- A corrected line changes the transcript and the word search at once. The search for answers is prepared again after 20 seconds, or before the next question.
- Recordings without current passages (older version, lost index) are indexed again from the saved transcript.
- Start with the computer: Linux sessions that use `graphical-session.target` get a systemd user service. Other sessions get an entry in the autostart folder, because each kind ignores the other one.
- The code of the application has no comments. Descriptions are in `MAP.md`.

## Develop

```bash
uv sync
npm --prefix audioqa/app/web ci
npm --prefix audioqa/app/web run build
uv run audio-qa serve
```

For work on the page, run `npm --prefix audioqa/app/web run dev` at the same time.

## Tests

| Command | Checks |
|---|---|
| `python -m pytest tests/app` | Server, engine and worker process with fake models |
| `npm test`, `npm run e2e` in `audioqa/app/web` | The page, in a real browser |
| `python tests/app/check_install.py dist` | The real installer, an update and the removal (CI, Linux and Windows). It also accepts the web address of a release. |
| `python tests/app/check_models.py FILE "Question?"` | The real models. Needs the graphics card, so CI cannot run it. |

## Release

1. Change `__version__` in `audioqa/app/__init__.py`.
2. Run `check_models.py` on a computer with a graphics card.
3. Merge into `main`. GitHub Actions does the rest (`release.yml`):
   - It runs all tests on Linux and Windows.
   - It adds the tag and publishes the files as a pre-release.
   - It installs the published files on Linux and Windows.
   - Only if that installation works, the install commands in the README give the new version.

A merge that does not change the version runs the tests and publishes nothing.
