from src.profiler.stage_timer import StageTimer


def test_stage_timer():
    timer = StageTimer("tokenization")

    timer.start()
    total = sum(range(100000))
    result = timer.stop()

    assert result.stage == "tokenization"
    assert result.duration_ms > 0


def test_multiple_inference_stages():
    stages = ["tokenization", "prefill", "decode"]

    results = []

    for stage in stages:
        timer = StageTimer(stage)

        timer.start()
        total = sum(range(100000))
        result = timer.stop()

        results.append(result)

    assert len(results) == 3
    assert [result.stage for result in results] == stages

    for result in results:
        assert result.duration_ms > 0