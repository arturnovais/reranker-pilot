"""How many labelled queries tell whether selection beats the orderer alone?

A pilot can measure the gain of selection directly, or measure the advantage of the selector and add the bonus that
selection gave the same orderer on the other collections. Both are scored against the decision that all labels
support.
"""

import numpy as np

from reranker_pilot.collections import NATIVE, in_test, least_biased
from reranker_pilot.combinations import Combination, main_combinations, mean_bonus_elsewhere
from reranker_pilot.paths import EXPLORATION
from reranker_pilot.reporting import save, table
from reranker_pilot.scores import CROSS_ENCODER, DECISION_MODELS, compare

SIZES = (5, 10, 20, 50)
DRAWS = 500
PRIOR_QUERIES = 10
RULES = ("advantage + bonus", "gain", "both", "always select", "never select")


def pilots(queries: int, size: int, rng: np.random.Generator) -> np.ndarray:
    return np.array([rng.choice(queries, size, replace=False) for _ in range(DRAWS)])


def decisions(combination: Combination, bonus: float, pilot: np.ndarray) -> dict[str, np.ndarray]:
    """Whether each rule selects, for each pilot."""
    size = pilot.shape[1]
    gain = (combination.selection_ndcg - combination.orderer_ndcg)[pilot].mean(axis=1)
    predicted = (combination.selector_ndcg - combination.orderer_ndcg)[pilot].mean(axis=1) + bonus
    chosen = (
        predicted > 0,
        gain > 0,
        size * gain + PRIOR_QUERIES * predicted > 0,
        np.full(len(pilot), True),
        np.full(len(pilot), False),
    )
    return dict(zip(RULES, chosen))


def score(selects: np.ndarray, gain: float) -> tuple[float, float]:
    """How often the decision is right, and the mean nDCG@10 it loses."""
    right = np.mean(selects == (gain >= 0))
    return float(right), float((1 - right) * abs(gain))


def by_pilot_size(combinations: list[Combination], rng: np.random.Generator) -> dict:
    bonuses = mean_bonus_elsewhere(combinations)
    result = {}
    for size in SIZES:
        scored = {rule: [] for rule in RULES}
        for combination, bonus in zip(combinations, bonuses):
            queries = len(combination.comparison)
            if size >= queries:
                continue
            for rule, selects in decisions(combination, bonus, pilots(queries, size, rng)).items():
                scored[rule].append(score(selects, combination.gain))
        result[size] = {
            rule: dict(zip(("right", "loss"), np.mean(values, axis=0).tolist())) for rule, values in scored.items()
        }
    return result


def with_all_labels(combinations: list[Combination]) -> float:
    """How often the advantage plus the bonus of the other collections has the sign of the gain."""
    bonuses = mean_bonus_elsewhere(combinations)
    return float(np.mean([(c.advantage + bonus > 0) == (c.gain >= 0) for c, bonus in zip(combinations, bonuses)]))


def on_new_collections(rng: np.random.Generator, size: int = 20) -> list[dict]:
    """The direct rule on the collections of Test 1."""
    rows = []
    for name in in_test(1):
        for selector, system in DECISION_MODELS.items():
            combination = Combination(name, selector, "cross-encoder", compare(name, system, CROSS_ENCODER, NATIVE))
            gain = combination.selection_ndcg - combination.orderer_ndcg
            right, loss = score(gain[pilots(len(gain), size, rng)].mean(axis=1) >= 0, combination.gain)
            rows.append({**combination.key, "gain": combination.gain, "right": right, "loss": loss})
    return rows


def main() -> None:
    rng = np.random.default_rng(0)
    result = {"by_pilot_size": {}, "right_with_all_labels": {}}
    for labels, regime_of in {"least biased": least_biased, "native": lambda name: NATIVE}.items():
        combinations = main_combinations(regime_of)
        result["by_pilot_size"][labels] = by_pilot_size(combinations, rng)
        result["right_with_all_labels"][labels] = with_all_labels(combinations)
    result["new_collections"] = on_new_collections(np.random.default_rng(4))
    save("gating_pilot", result, EXPLORATION)

    table(
        "Right decisions and nDCG@10 lost, by pilot size",
        ["labels", "queries", *RULES],
        [
            [labels, size, *(f"{x['right']:.0%}, {x['loss']:.4f}" for x in rules.values())]
            for labels, sizes in result["by_pilot_size"].items()
            for size, rules in sizes.items()
        ],
    )
    print("advantage + bonus with all labels:", result["right_with_all_labels"])
    rows = result["new_collections"]
    print(f"20 queries on the collections of Test 1: right {np.mean([row['right'] for row in rows]):.0%}")


if __name__ == "__main__":
    main()
