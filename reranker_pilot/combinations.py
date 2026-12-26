"""Every selector paired with every orderer on the study collections, and the decomposition of the gain of selection."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from reranker_pilot import pipelines
from reranker_pilot.collections import NATIVE, STUDY_NAMES, Regime
from reranker_pilot.scores import (
    DECISION_MODELS,
    DEEPSEEK,
    ORDERERS,
    QWEN_RERANKER,
    SELECTORS,
    Comparison,
    compare,
    is_scored,
)

NEW_ORDERERS = {"Qwen3-Reranker-0.6B": QWEN_RERANKER, "DeepSeek V4 Flash": DEEPSEEK, **DECISION_MODELS}


@dataclass(frozen=True)
class Combination:
    collection: str
    selector: str
    orderer: str
    comparison: Comparison

    @cached_property
    def orderer_ndcg(self) -> np.ndarray:
        return self.comparison.ndcg(pipelines.cross_encoder)

    @cached_property
    def selector_ndcg(self) -> np.ndarray:
        return self.comparison.ndcg(pipelines.decision_model)

    @cached_property
    def selection_ndcg(self) -> np.ndarray:
        return self.comparison.ndcg(pipelines.selection)

    @property
    def gain(self) -> float:
        """Selection minus the orderer alone, which is always advantage + bonus."""
        return float(self.selection_ndcg.mean() - self.orderer_ndcg.mean())

    @property
    def advantage(self) -> float:
        """The selector alone minus the orderer alone."""
        return float(self.selector_ndcg.mean() - self.orderer_ndcg.mean())

    @property
    def bonus(self) -> float:
        """Selection minus the selector alone: what the orderer adds to the accepted candidates."""
        return float(self.selection_ndcg.mean() - self.selector_ndcg.mean())

    @property
    def key(self) -> dict[str, str]:
        return {"collection": self.collection, "selector": self.selector, "orderer": self.orderer}


def pair_up(
    selectors: dict[str, str], orderers: dict[str, str], regime_of: Callable[[str], Regime] = lambda name: NATIVE
) -> list[Combination]:
    """All scored combinations, per collection, orderer and selector."""
    return [
        Combination(name, selector, orderer, compare(name, selector_file, orderer_file, regime_of(name)))
        for name in STUDY_NAMES
        for orderer, orderer_file in orderers.items()
        for selector, selector_file in selectors.items()
        if selector != orderer and is_scored(name, orderer_file) and is_scored(name, selector_file)
    ]


def main_combinations(regime_of: Callable[[str], Regime] = lambda name: NATIVE) -> list[Combination]:
    """The selectors of the paper in front of the cross-encoder and of the hosted re-ranker."""
    return pair_up(SELECTORS, ORDERERS, regime_of)


def new_orderer_combinations(regime_of: Callable[[str], Regime] = lambda name: NATIVE) -> list[Combination]:
    """The decision models in front of orderers that no margin was fitted on."""
    return pair_up(DECISION_MODELS, NEW_ORDERERS, regime_of)


def mean_bonus_elsewhere(combinations: list[Combination]) -> list[float]:
    """For each combination, the mean bonus of the same orderer on the other collections."""
    return [
        float(
            np.mean(
                [
                    other.bonus
                    for other in combinations
                    if other.collection != this.collection and other.orderer == this.orderer
                ]
            )
        )
        for this in combinations
    ]
