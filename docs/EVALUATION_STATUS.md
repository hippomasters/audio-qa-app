# Audio Q&A evaluation checkpoint

The prototype turns a meeting recording into a searchable transcript and answers questions with timestamped citations. These benchmarks describe the prototype, not a packaged app.

| Test | Measured result | Scope |
|---|---|---|
| Transcription | Word error rate fell from 27.1% to 20.2% | Cohere + Nemotron versus Whisper + pyannote on the same four AMI meetings |
| Passage retrieval | Top-five hit rate was 95.1% with the reference recording selected and 40.0% with whole-library search | 964 answerable questions with aligned reference spans in a 60-meeting library; a hit is not an answer-quality score |
| Time to first complete answer | 26.1 seconds median | 12 recordings, about 11–31 minutes long, on an RTX 4070 Laptop GPU. One run took 71.3 seconds; model startup accounted for most of the delay. |

The three answer configurations ran on 1,037 held-out questions each. Final answer-quality scores, judge calibration, and the refusal error analysis are pending.
