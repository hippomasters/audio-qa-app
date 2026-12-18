## Notes

What the tables show (read the numbers in the tables above):

- The decided ASR (Cohere) has a lower WER and cpWER than the baseline ASR (Whisper). Most of the Cohere errors are deletions. The "not matched" table shows that most of the unmatched reference words overlap in time with another speaker. The most frequent unmatched word is "yeah" (a short answer while another person speaks). The model gives one text stream for the mixed audio; it does not write two people who speak at the same time.
- The decided diarization (Nemotron) has a lower speaker confusion than pyannote, but a higher missed-speech value, so its DER is higher. The missed speech is spread evenly over the recording (checked in 300 s bins for EN2002a and TS3003a). It is not a cut-off at the end of the file.
- The Nemotron threshold table shows that a lower threshold reduces the missed speech only a little, and it raises false alarm and cpWER. The default 0.5 is kept. A change of the threshold is a decision for the owner.
- "DER transcript" is higher than "DER turns" for both stacks. It counts a speaker only where the ASR wrote a word, so every deleted word is also missed speech there.
- The ASR batch size changes the output a little (the number of words changes by a few words between batch sizes in the batch table). Padding in a batch changes the numeric values of the model. Batch 8 is the default in `audioqa/config.py`.
- The baseline run reached the highest GPU memory value in the latency table. Both baseline models were loaded in one process. Cohere and Nemotron together use less.

Not measured here:

- Model load from a cold disk (the OS file cache was not cleared).
- Files longer than 36 minutes. The longest file is EN2002a.
- Other audio than AMI meetings and `Test.mp3`. `Test.mp3` has no reference, so it has latency and transcript only.
- Why pyannote has less missed speech. The AMI reference marks whole utterances including short pauses. This was not tested.

Failures during this task (exact errors):

1. `PermissionError: [Errno 13] Permission denied: '/home/Master/Documents/Hermes/audio-qa-app/eval/data/audio'` when `eval/prepare_audio.py` ran on the host. The sandbox had created `eval/` as root. Fixed with `chown -R 1000:1000`.
2. `ImportError: Importing the numpy C-extensions failed ... _multiarray_umath.cpython-314-x86_64-linux-gnu.so` when the project Python started with the host `PYTHONPATH`. Fixed by `env -u PYTHONPATH` (already in `bench/run-env.sh`).
3. A first test expectation was wrong: `test_cpwer_matches_speakers_by_best_assignment` expected 4 errors and the correct value is 8 (4 insertions and 4 deletions). The test was corrected, not the code.
4. Packages added to `.venv`: `pytest`, `rapidfuzz`, `pyarrow` (listed in `eval/requirements-eval.txt`).
