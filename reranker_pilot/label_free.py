"""Estimate which ranker is better without labels, by treating a decision model's probabilities as grades."""

import math

import numpy as np

from reranker_pilot.pipelines import order
from reranker_pilot.scores import JEV, OPENAI, load_scores

GRID = np.linspace(-0.1, 0.1, 201)


def expected_ndcg(ranking: list[str], probability: dict[str, float], k: int = 10) -> float:
    """nDCG when the gain of a document is its probability of being relevant."""

    def discounted(gains: list[float]) -> float:
        return sum(gain / math.log2(position + 2) for position, gain in enumerate(gains))

    ideal = discounted(sorted(probability.values(), reverse=True)[:k])
    return discounted([probability[doc] for doc in ranking[:k]]) / ideal if ideal > 0 else 0.0


def other_decision_model(selector: str) -> str:
    """The reference may not be the selector itself."""
    return JEV if selector == OPENAI else OPENAI


def estimated_advantage(collection: str, selector: str, orderer: str, reference: str) -> tuple[float, int]:
    """Expected nDCG@10 of the selector minus that of the orderer, and the number of queries."""
    ordering, selecting, judging = (load_scores(collection, system) for system in (orderer, selector, reference))
    gaps = []
    for query in sorted(ordering):
        docs = ordering[query].r
        complete = all(query in scores and docs.keys() <= scores[query].p.keys() for scores in (selecting, judging))
        if not complete:
            continue
        probability = {doc: judging[query].p[doc] for doc in docs}
        gaps.append(
            expected_ndcg(order(docs, selecting[query].r), probability)
            - expected_ndcg(order(docs, ordering[query].r), probability)
        )
    return float(np.mean(gaps)), len(gaps)


def regret(gate: np.ndarray, gain: np.ndarray) -> float:
    """Mean nDCG@10 lost by gating where it hurts or by not gating where it helps."""
    return float(np.mean(np.where(gate == (gain >= 0), 0, np.abs(gain))))


def best_cutoff(estimate: np.ndarray, gain: np.ndarray) -> float:
    """The smallest cut-off on the estimate with the lowest regret."""
    return float(GRID[int(np.argmin([regret(estimate > cutoff, gain) for cutoff in GRID]))])
