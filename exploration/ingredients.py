"""What makes selection work: which candidates are accepted, how many, or the order of the rest?

The rest is always ordered by the OpenAI model. The cross-encoder orders the same number of candidates taken from the
first stage or at random, or the candidates accepted by another selector.
"""

import numpy as np

from reranker_pilot import pipelines
from reranker_pilot.collections import COLLECTIONS, STUDY_NAMES, near_duplicates_on_regulation
from reranker_pilot.metrics import ndcg
from reranker_pilot.paths import EXPLORATION
from reranker_pilot.pipelines import Candidates
from reranker_pilot.reporting import save, table
from reranker_pilot.scores import SELECTORS, Comparison, compare, is_scored
from reranker_pilot.statistics import paired_randomization

RANDOM_DRAWS = 20


def first_of_the_list(query: Candidates) -> list[str]:
    return pipelines.gate(query, set(query.docs[: len(pipelines.accepted(query))]))


def random_candidates(comparison: Comparison, rng: np.random.Generator) -> np.ndarray:
    """Mean nDCG@10 per query over random sets with as many candidates as the model accepts."""

    def draw(query: Candidates) -> set[str]:
        count = len(pipelines.accepted(query))
        return set(rng.choice(query.docs, count, replace=False)) if count else set()

    draws = [
        comparison.ndcg_of({name: pipelines.gate(query, draw(query)) for name, query in comparison.candidates.items()})
        for _ in range(RANDOM_DRAWS)
    ]
    return np.mean(draws, axis=0)


def same_number_of_candidates(rng: np.random.Generator) -> dict:
    rows = {}
    for name in STUDY_NAMES:
        comparison = compare(name)
        selection = comparison.ndcg(pipelines.selection)
        others = {
            "first of the list": comparison.ndcg(first_of_the_list),
            "random": random_candidates(comparison, rng),
        }
        rows[name] = {
            "selection": float(selection.mean()),
            **{
                title: {"ndcg": float(values.mean()), "p": paired_randomization(selection, values)}
                for title, values in others.items()
            },
        }
    return rows


def accepted_by_another(name: str, selector: str) -> dict:
    """Gain over the cross-encoder when this selector accepts and the OpenAI model orders the rest."""
    regime = near_duplicates_on_regulation(name)
    ordering, selecting = compare(name, regime=regime), compare(name, selector, regime=regime)
    gated, alone = [], []
    for query in filter(ordering.candidates.__contains__, selecting.queries):
        accepted = pipelines.accepted(selecting.candidates[query])
        labels = ordering.labels[query]
        gated.append(ndcg(pipelines.gate(ordering.candidates[query], accepted), labels))
        alone.append(ndcg(pipelines.cross_encoder(ordering.candidates[query]), labels))
    return {
        "gain": float(np.mean(gated) - np.mean(alone)),
        "p": paired_randomization(np.array(gated), np.array(alone)),
        "queries": len(gated),
    }


def main() -> None:
    same_number = same_number_of_candidates(np.random.default_rng(0))
    by_selector = {
        selector: {name: accepted_by_another(name, system) for name in STUDY_NAMES if is_scored(name, system)}
        for selector, system in SELECTORS.items()
    }
    result = {
        "same_number_of_candidates": same_number,
        "selection_significantly_better": {
            title: sum(row[title]["p"] < 0.05 and row["selection"] > row[title]["ndcg"] for row in same_number.values())
            for title in ("first of the list", "random")
        },
        "accepted_by_each_selector": by_selector,
    }
    save("ingredients", result, EXPLORATION)

    table(
        "nDCG@10 when the cross-encoder orders as many candidates as the model accepts",
        ["collection", "accepted", "first of the list", "random"],
        [
            [COLLECTIONS[name].label, row["selection"], row["first of the list"]["ndcg"], row["random"]["ndcg"]]
            for name, row in same_number.items()
        ],
    )
    print("collections where the accepted ones are significantly better:", result["selection_significantly_better"])
    table(
        "Gain over the cross-encoder by who accepts, rest ordered by the OpenAI model",
        ["selector", "collections", "mean gain"],
        [
            [selector, len(rows), float(np.mean([row["gain"] for row in rows.values()]))]
            for selector, rows in by_selector.items()
        ],
    )


if __name__ == "__main__":
    main()
