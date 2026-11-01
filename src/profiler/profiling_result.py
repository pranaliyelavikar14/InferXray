from dataclasses import dataclass
from typing import List

from src.profiler.stage_timer import StageTiming


@dataclass
class ProfilingResult:
    """Store timing results for an inference request."""

    stages: List[StageTiming]

    @property
    def total_duration_ms(self) -> float:
        """Return the total duration across all measured stages."""
        return sum(stage.duration_ms for stage in self.stages)

    def get_stage_percentages(self) -> dict[str, float]:
        """Return each stage's percentage contribution to total duration."""
        total = self.total_duration_ms

        if total == 0:
            return {stage.stage: 0.0 for stage in self.stages}

        return {
            stage.stage: (stage.duration_ms / total) * 100
            for stage in self.stages
        }

    def to_dict(self) -> dict:
        """Convert profiling results into a JSON-friendly dictionary."""
        return {
            "stages": [
                {
                    "stage": stage.stage,
                    "duration_ms": stage.duration_ms,
                }
                for stage in self.stages
            ],
            "total_duration_ms": self.total_duration_ms,
        }