import numpy as np
import pytest

from reranker_pilot.statistics import (
    bootstrap_interval,
    holm,
    noninferiority,
    paired_randomization,
    random_effects,
    verdict,
)


@pytest.fixture
def values() -> np.ndarray:
    return np.random.default_rng(0).random(200)


def test_no_difference_is_not_significant(values):
    assert paired_randomization(values, values) == 1
    assert verdict(values, values) == 0


def test_a_constant_shift_is_significant(values):
    assert paired_randomization(values + 0.2, values) < 0.001
    assert verdict(values + 0.2, values) == 1
    assert verdict(values, values + 0.2) == -1


def test_holm_stops_at_the_first_failure():
    assert holm({"a": 0.001, "b": 0.02, "c": 0.04}) == ["a", "b", "c"]
    assert holm({"a": 0.001, "b": 0.03, "c": 0.04}) == ["a"]
    assert holm({"a": 0.03, "b": 0.03}) == []


def test_bootstrap_interval_contains_the_mean(values):
    low, high = bootstrap_interval(values)
    assert low < values.mean() < high


def test_random_effects_of_equal_effects_is_their_value():
    pooled = random_effects([0.02] * 5, [1e-4] * 5)
    assert pooled["estimate"] == pytest.approx(0.02)
    assert pooled["tau"] == 0
    assert pooled["i2"] == 0


def test_noninferiority_is_one_half_at_the_margin():
    assert noninferiority(-0.01, 0.005, 10) == pytest.approx(0.5)
    assert noninferiority(0.02, 0.005, 10) < 0.001
