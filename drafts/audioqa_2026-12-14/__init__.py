"""audioqa: local audio/video question answering with cited, timestamped answers.

Stages (one module each): ingest -> asr -> diarize -> align -> chunk -> index
-> rerank -> generate -> verify. ``audioqa.pipeline.Pipeline`` wires them up.
"""

__version__ = "2.0.0"
