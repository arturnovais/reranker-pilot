import pytest

from reranker_pilot import pipelines
from reranker_pilot.pipelines import Candidates


@pytest.fixture
def query() -> Candidates:
    """The cross-encoder prefers d, c, b, a and the decision model a, c, b, d. The model accepts a and c."""
    p = {"a": 0.99, "b": 0.5, "c": 0.9, "d": 0.05}
    return Candidates(("a", "b", "c", "d"), {"a": 0.1, "b": 0.2, "c": 0.3, "d": 0.4}, p, p)


def test_each_ranker_alone(query):
    assert pipelines.cross_encoder(query) == ["d", "c", "b", "a"]
    assert pipelines.decision_model(query) == ["a", "c", "b", "d"]


def test_selection_lets_the_cross_encoder_order_the_accepted_only(query):
    assert pipelines.accepted(query) == {"a", "c"}
    assert pipelines.selection(query) == ["c", "a", "b", "d"]


def test_selection_without_accepted_candidates_is_the_decision_model(query):
    assert pipelines.selection(query, threshold=1.1) == pipelines.decision_model(query)


def test_selection_that_accepts_everything_is_the_cross_encoder(query):
    assert pipelines.selection(query, threshold=0) == pipelines.cross_encoder(query)


def test_other_gates(query):
    assert pipelines.not_rejected(query) == ["c", "b", "a", "d"]
    assert pipelines.uncertain_band(query) == ["a", "c", "b", "d"]
    assert pipelines.truncation(query, 2) == ["b", "a", "c", "d"]
    assert pipelines.cascade(query, 2) == ["c", "a", "b", "d"]


def test_fusion(query):
    assert pipelines.fusion_sum(query) == ["c", "a", "b", "d"]
    assert set(pipelines.fusion_rrf(query)) == set(query.docs)


def test_ties_keep_the_order_of_the_first_stage():
    same = {"b": 1.0, "a": 1.0}
    query = Candidates(("b", "a"), same, same, same)
    for pipeline in (pipelines.cross_encoder, pipelines.selection, pipelines.fusion_sum, pipelines.fusion_rrf):
        assert pipeline(query) == ["b", "a"]
