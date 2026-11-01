
import pytest

from src.profiler.cost_estimator import (
    estimate_cost_per_million_tokens
)


def test_calculates_cost_per_million_tokens():
    cost = estimate_cost_per_million_tokens(
        elapsed_seconds=60,
        total_tokens=10000,
        gpu_hourly_price=1.0
    )

    assert cost == pytest.approx(1.6666667)


def test_returns_zero_when_gpu_price_is_zero():
    cost = estimate_cost_per_million_tokens(
        elapsed_seconds=60,
        total_tokens=10000,
        gpu_hourly_price=0
    )

    assert cost == 0.0


def test_rejects_negative_elapsed_time():
    with pytest.raises(ValueError):
        estimate_cost_per_million_tokens(-10, 1000, 1.0)


def test_rejects_zero_tokens():
    with pytest.raises(ValueError):
        estimate_cost_per_million_tokens(60, 0, 1.0)


def test_rejects_negative_gpu_price():
    with pytest.raises(ValueError):
        estimate_cost_per_million_tokens(60, 1000, -1.0)
