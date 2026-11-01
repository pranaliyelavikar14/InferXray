from src.profiler.profiling_result import ProfilingResult
from src.profiler.stage_timer import StageTiming


def test_profiling_result():
    stages = [
        StageTiming("tokenization", 2.0),
        StageTiming("prefill", 40.0),
        StageTiming("decode", 100.0),
    ]

    result = ProfilingResult(stages)

    assert len(result.stages) == 3
    assert result.total_duration_ms == 142.0


def test_profiling_result_to_dict():
    stages = [
        StageTiming("tokenization", 2.0),
        StageTiming("prefill", 40.0),
        StageTiming("decode", 100.0),
    ]

    result = ProfilingResult(stages)
    data = result.to_dict()

    assert data["total_duration_ms"] == 142.0
    assert data["stages"][0]["stage"] == "tokenization"
    assert data["stages"][0]["duration_ms"] == 2.0
    assert data["stages"][1]["stage"] == "prefill"
    assert data["stages"][2]["stage"] == "decode"


def test_stage_percentages():
    stages = [
        StageTiming("tokenization", 2.0),
        StageTiming("prefill", 40.0),
        StageTiming("decode", 100.0),
    ]

    result = ProfilingResult(stages)
    percentages = result.get_stage_percentages()

    assert percentages["tokenization"] == 2.0 / 142.0 * 100
    assert percentages["prefill"] == 40.0 / 142.0 * 100
    assert percentages["decode"] == 100.0 / 142.0 * 100