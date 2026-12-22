"""Time that remains for a recording. The cost of each stage is learned from earlier recordings on this computer."""

from __future__ import annotations

import time

STAGES = ("ingest", "load", "asr", "diarize", "align", "index")
PER_AUDIO_SECOND = frozenset({"ingest", "asr", "diarize", "align"})
# Start values: laptop RTX 4070, eval/results/final/ttfc.json. Seconds, or seconds per second of audio.
INITIAL_COSTS = {"ingest": 0.0003, "load": 3.6, "asr": 0.0068, "diarize": 0.0021, "align": 0.00001, "index": 2.2}
LEARNING_RATE = 0.4


class Estimator:
    def __init__(self, costs: dict[str, float] | None = None, clock=time.monotonic):
        self.costs = {**INITIAL_COSTS, **(costs or {})}
        self.duration_s: float | None = None
        self._clock = clock
        self._stage: str | None = None
        self._fraction = 0.0
        self._started = 0.0
        self._measured: dict[str, float] = {}

    def update(self, stage: str, fraction: float) -> None:
        now = self._clock()
        if stage != self._stage:
            if self._stage is not None:
                self._measured[self._stage] = now - self._started
            self._stage, self._started = stage, now
        self._fraction = min(max(fraction, 0.0), 1.0)

    def _expected(self, stage: str) -> float:
        return self.costs[stage] * (self.duration_s if stage in PER_AUDIO_SECOND else 1.0)

    def remaining_s(self) -> float | None:
        """None until the length of the recording is known."""
        if self.duration_s is None or self._stage is None:
            return None
        elapsed = self._clock() - self._started
        expected = self._expected(self._stage)
        if self._fraction > 0:
            measured = elapsed / self._fraction
            expected = self._fraction * measured + (1 - self._fraction) * expected
        later = STAGES[STAGES.index(self._stage) + 1:]
        return max(expected - elapsed, 0.0) + sum(self._expected(s) for s in later)

    def overall_fraction(self) -> float:
        if self.duration_s is None or self._stage is None:
            return 0.0
        total = sum(self._expected(s) for s in STAGES)
        done = sum(self._expected(s) for s in STAGES[:STAGES.index(self._stage)])
        current = self._expected(self._stage)
        inside = self._fraction or min((self._clock() - self._started) / current, 0.95) if current else 0.0
        return min((done + current * inside) / total, 1.0)

    def learned_costs(self) -> dict[str, float]:
        """New costs after a finished recording."""
        if self._stage is not None:
            self._measured[self._stage] = self._clock() - self._started
        out = dict(self.costs)
        for stage, seconds in self._measured.items():
            if stage in PER_AUDIO_SECOND and not self.duration_s:
                continue
            cost = seconds / self.duration_s if stage in PER_AUDIO_SECOND else seconds
            out[stage] += LEARNING_RATE * (cost - out[stage])
        return out
