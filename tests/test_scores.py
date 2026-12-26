import pytest

from reranker_pilot.collections import COLLECTIONS
from reranker_pilot.scores import (
    ORDERERS,
    SECOND_CROSS_ENCODER,
    SELECTORS,
    is_scored,
    load_scores,
    read_scores,
    stored_ranking,
)


@pytest.mark.parametrize("system", [*ORDERERS.values(), SECOND_CROSS_ENCODER, *SELECTORS.values()])
def test_both_terms_of_the_sum_lie_in_the_unit_interval(system):
    collections = [name for name in COLLECTIONS if is_scored(name, system)]
    assert collections
    for name in collections:
        scores = [score for query in load_scores(name, system).values() for score in query.r.values()]
        assert 0 <= min(scores) <= max(scores) <= 1, name


def test_converting_logits_keeps_the_ranking():
    stored = stored_ranking("quora", SECOND_CROSS_ENCODER)
    for query, scores in load_scores("quora", SECOND_CROSS_ENCODER).items():
        assert sorted(scores.r, key=lambda doc: -scores.r[doc]) == stored[query]


def test_a_failed_call_is_dropped_instead_of_ranked_last():
    pairs = read_scores("cqadupstack-unix", "dm-point-luna-en")["pairs"]
    failed = {(query, doc) for query, docs in pairs.items() for doc, pair in docs.items() if "error" in pair}
    loaded = load_scores("cqadupstack-unix", "dm-point-luna-en")
    assert failed
    assert not any(doc in loaded[query].p for query, doc in failed)
