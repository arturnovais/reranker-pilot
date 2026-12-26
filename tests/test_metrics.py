import numpy as np
import pytest

from reranker_pilot.metrics import (
    auroc,
    bpref,
    calibration_error,
    ndcg,
    precision_at_1,
    quadratic_kappa,
    recall,
    reciprocal_rank,
)


def test_ndcg_of_one_relevant_document():
    assert ndcg(["a", "b"], {"a": 1}) == 1
    assert ndcg(["b", "a"], {"a": 1}) == pytest.approx(1 / np.log2(3))
    assert ndcg(["b", "c"], {"a": 1}) == 0


def test_ndcg_uses_exponential_gains():
    assert ndcg(["b", "a"], {"a": 2, "b": 1}) == pytest.approx((1 + 3 / np.log2(3)) / (3 + 1 / np.log2(3)))


def test_ndcg_without_relevant_documents_is_zero():
    assert ndcg(["a"], {}) == 0


def test_metrics_ignore_what_is_below_the_cut():
    ranking = ["x"] * 10 + ["a"]
    assert ndcg(ranking, {"a": 1}) == 0
    assert reciprocal_rank(ranking, {"a": 1}) == 0
    assert recall(ranking, {"a": 1}) == 0


def test_binary_metrics_count_grade_2_as_relevant_when_grades_are_graded():
    grades = {"a": 3, "b": 1, "c": 2}
    assert reciprocal_rank(["b", "c"], grades) == 0.5
    assert recall(["a", "b"], grades) == 0.5
    assert precision_at_1(["b"], grades) == 0


def test_bpref_counts_judged_irrelevant_documents_ranked_above():
    judged = {"a": 2, "b": 0}
    assert bpref(["a", "unjudged", "b"], judged) == 1
    assert bpref(["b", "a"], judged) == 0
    assert bpref(["b"], {"b": 0}) is None


def test_calibration_error():
    certain = np.array([0.0] * 50 + [1.0] * 50)
    assert calibration_error(certain, certain) == 0
    assert calibration_error(np.full(100, 0.9), np.zeros(100)) == pytest.approx(0.9)


def test_auroc_counts_ties_as_one_half():
    assert auroc([0.9, 0.1], [1, 0]) == 1
    assert auroc([0.5, 0.5], [1, 0]) == 0.5


def test_quadratic_kappa():
    assert quadratic_kappa([0, 1, 2, 3], [0, 1, 2, 3]) == 1
    assert quadratic_kappa([0, 1], [1, 0]) == -1
