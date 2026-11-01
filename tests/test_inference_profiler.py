from src.profiler.inference_profiler import InferenceProfiler


def test_inference_profiler():
    profiler = InferenceProfiler()

    profiler.measure_stage(
        "tokenization",
        lambda: sum(range(100000)),
    )

    profiler.measure_stage(
        "prefill",
        lambda: sum(range(100000)),
    )

    profiler.measure_stage(
        "decode",
        lambda: sum(range(100000)),
    )

    result = profiler.get_result()

    assert len(result.stages) == 3
    assert [stage.stage for stage in result.stages] == [
        "tokenization",
        "prefill",
        "decode",
    ]

    for stage in result.stages:
        assert stage.duration_ms > 0