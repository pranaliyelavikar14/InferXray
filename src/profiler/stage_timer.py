import time
from dataclasses import dataclass


@dataclass
class StageTiming:
    stage: str
    duration_ms: float


class StageTimer:
    """Measure elapsed time for an inference stage."""

    def __init__(self, stage: str):
        self.stage = stage
        self._start_time = None

    def start(self) -> None:
        self._start_time = time.perf_counter()

    def stop(self) -> StageTiming:
        if self._start_time is None:
            raise RuntimeError("StageTimer must be started before stopping.")

        duration_ms = (time.perf_counter() - self._start_time) * 1000

        return StageTiming(
            stage=self.stage,
            duration_ms=duration_ms,
        )