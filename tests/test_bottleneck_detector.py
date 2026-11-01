
import pytest

from src.profiler.stage_timer import StageTiming
from src.profiler.profiling_result import ProfilingResult
from src.profiler.bottleneck_detector import detect_bottlenecks


def test_detects_top_three_bottlenecks():
    result = ProfilingResult([
        StageTiming("tokenization", 5.0),
        StageTiming("prefill", 40.0),
        StageTiming("decode", 80.0),
        StageTiming("queue", 15.0),
        StageTiming("detokenization", 10.0),
    ])

    findings = detect_bottlenecks(result)

    assert len(findings) == 3
    assert findings[0]["stage"] == "decode"
    assert findings[1]["stage"] == "prefill"
    assert findings[2]["stage"] == "queue"


def test_detects_all_stages_when_less_than_top_n():
    result = ProfilingResult([
        StageTiming("tokenization", 5.0),
        StageTiming("decode", 20.0),
    ])

    findings = detect_bottlenecks(result)

    assert len(findings) == 2
    assert findings[0]["stage"] == "decode"


def test_returns_empty_list_for_no_stages():
    result = ProfilingResult([])

    assert detect_bottlenecks(result) == []


def test_rejects_invalid_top_n():
    result = ProfilingResult([
        StageTiming("decode", 20.0),
    ])

    with pytest.raises(ValueError):
        detect_bottlenecks(result, top_n=0)


def test_calculates_percentage_correctly():
    result = ProfilingResult([
        StageTiming("prefill", 40.0),
        StageTiming("decode", 60.0),
    ])

    findings = detect_bottlenecks(result)

    assert findings[0]["stage"] == "decode"
    assert findings[0]["percentage"] == 60.0
