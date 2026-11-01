from src.profiler.profiling_result import ProfilingResult
from src.profiler.stage_timer import StageTimer, StageTiming


class InferenceProfiler:
    """Collect timing information for inference stages."""

    def __init__(self):
        self._results: list[StageTiming] = []

    def measure_stage(self, stage: str, operation) -> None:
        """Measure one inference stage and store its timing."""
        timer = StageTimer(stage)
        timer.start()

        operation()

        result = timer.stop()
        self._results.append(result)

    def get_result(self) -> ProfilingResult:
        """Return all collected stage timings."""
        return ProfilingResult(self._results.copy())