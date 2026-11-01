
import pytest

from src.profiler.metrics_exporter import (
    REQUESTS,
    GPU_UTILIZATION,
    GPU_MEMORY,
    GPU_POWER,
    record_request,
    record_stage,
    update_gpu_metrics,
)


def test_record_request_updates_metrics():
    before = REQUESTS._value.get()

    record_request(
        duration_seconds=1.5,
        input_tokens=100,
        output_tokens=50,
    )

    assert REQUESTS._value.get() == before + 1


def test_record_request_rejects_negative_duration():
    with pytest.raises(ValueError):
        record_request(-1)


def test_record_request_rejects_negative_tokens():
    with pytest.raises(ValueError):
        record_request(1, input_tokens=-5)


def test_record_stage_rejects_empty_stage():
    with pytest.raises(ValueError):
        record_stage("", 10)


def test_record_stage_rejects_negative_duration():
    with pytest.raises(ValueError):
        record_stage("decode", -10)


def test_update_gpu_metrics():
    update_gpu_metrics(75, 1200, 45)

    assert GPU_UTILIZATION._value.get() == 75
    assert GPU_MEMORY._value.get() == 1200
    assert GPU_POWER._value.get() == 45


def test_gpu_metrics_reject_invalid_utilization():
    with pytest.raises(ValueError):
        update_gpu_metrics(120, 1000)


def test_gpu_metrics_reject_negative_memory():
    with pytest.raises(ValueError):
        update_gpu_metrics(50, -100)
