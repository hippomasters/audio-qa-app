"""Audio Q&A - speech pipeline: ingest, ASR, diarization, speaker alignment, transcript export."""

from .align import Turn
from .config import Settings
from .ingest import IngestError, Recording
from .transcript import Segment, Transcript, Word
from .transcriber import Transcriber

__all__ = ["Transcriber", "Transcript", "Segment", "Word", "Turn", "Settings", "Recording", "IngestError"]
