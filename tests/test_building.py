import pytest

from experiments.first_stage import reciprocal_rank_fusion


def test_fusion_prefers_documents_found_by_both_first_stages():
    lexical = {"q": [["a", 1.0], ["b", 0.5]]}
    dense = {"q": [["b", 1.0], ["c", 0.5]]}
    assert [doc for doc, _ in reciprocal_rank_fusion([lexical, dense])["q"]] == ["b", "a", "c"]


def test_a_chunk_is_replaced_by_the_longest_one_that_starts_with_it():
    pytest.importorskip("pandas", reason="building collections needs the extra 'experiments'")
    from reranker_pilot.triplets import longest_versions

    passages = {
        "a": "Art 1. foo",
        "b": "Art 1. foo bar",
        "c": "Art 1. foo bar baz",
        "d": "Art 2. other",
        "e": "Art 1. fox",
    }
    assert longest_versions(passages) == {"a": "c", "b": "c", "c": "c", "d": "d", "e": "e"}
