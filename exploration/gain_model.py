"""Can one number predict what selection gains over the orderer alone?

Linear models over the 67 combinations of selector, orderer and collection. If selection only interpolated between the
two rankers, its gain would be the advantage of the selector weighted by the share of the top 10 that the selector
fills.
"""

from collections.abc import Callable

import numpy as np

from reranker_pilot import pipelines
from reranker_pilot.collections import least_biased, near_duplicates_on_regulation
from reranker_pilot.combinations import Combination, main_combinations
from reranker_pilot.metrics import ndcg
from reranker_pilot.paths import EXPLORATION
from reranker_pilot.pipelines import order
from reranker_pilot.reporting import save, table
from reranker_pilot.statistics import percentile_interval

MODELS = {
    "advantage": ["advantage"],
    "advantage in the rejected tail": ["tail_advantage"],
    "disagreement": ["disagreement"],
    "advantage + disagreement": ["advantage", "disagreement"],
    "advantage + accepted share": ["advantage", "accepted_share"],
    "weighted advantage": ["weighted_advantage"],
    "advantage + weighted advantage": ["advantage", "weighted_advantage"],
}


def least_squares(columns: list, y) -> dict:
    y = np.array(y)
    design = np.column_stack([np.ones(len(y)), *columns])
    coefficients = np.linalg.lstsq(design, y, rcond=None)[0]
    residuals = y - design @ coefficients
    return {
        "coefficients": coefficients.tolist(),
        "r2": float(1 - (residuals**2).sum() / ((y - y.mean()) ** 2).sum()),
        "n": len(y),
    }


def tail_advantage(combination: Combination) -> float:
    """Selector minus orderer on the rejected candidates alone, where a relevant one was rejected."""
    gaps = []
    for name, query in combination.comparison.candidates.items():
        labels = combination.comparison.labels[name]
        accepted = pipelines.accepted(query)
        rejected = [doc for doc in query.docs if doc not in accepted]
        if any(labels.get(doc, 0) > 0 for doc in rejected):
            gaps.append(ndcg(order(rejected, query.r), labels) - ndcg(order(rejected, query.c), labels))
    return float(np.mean(gaps))


def filled_by_selector(accepted: np.ndarray) -> np.ndarray:
    """Share of the top 10 left to the selector when this many candidates are accepted."""
    return np.maximum(0, 10 - accepted) / 10


def weighted_advantage(combination: Combination, accepted: np.ndarray) -> float:
    return float(np.mean((combination.selector_ndcg - combination.orderer_ndcg) * filled_by_selector(accepted)))


def describe(combination: Combination) -> dict:
    comparison = combination.comparison
    return {
        **combination.key,
        "gain": combination.gain,
        "advantage": combination.advantage,
        "weighted_advantage": weighted_advantage(combination, comparison.accepted()),
        "tail_advantage": tail_advantage(combination),
        "disagreement": 1 - comparison.rank_correlation(),
        "accepted_share": float(np.mean(comparison.accepted() / comparison.list_lengths())),
        "rank_fusion_gain": float(comparison.ndcg(pipelines.fusion_ranks).mean() - combination.orderer_ndcg.mean()),
    }


def split_sample(combinations: list[Combination], rng: np.random.Generator) -> dict:
    """Advantage measured on one half of the queries and gain on the other, so that they share no noise."""
    halves = []
    for combination in combinations:
        advantage = combination.selector_ndcg - combination.orderer_ndcg
        gain = combination.selection_ndcg - combination.orderer_ndcg
        shuffled = rng.permutation(len(gain))
        first, second = np.split(shuffled, [len(gain) // 2])
        halves.append((advantage[first].mean(), gain[second].mean(), advantage[second].mean(), gain[first].mean()))
    a, gain_b, b, gain_a = np.array(halves).T
    return least_squares([np.concatenate([a, b])], np.concatenate([gain_b, gain_a]))


def over_collections(rows: list[dict], statistic: Callable, rng: np.random.Generator, draws: int = 2000) -> np.ndarray:
    """Cluster bootstrap: whole collections are resampled."""
    names = sorted({row["collection"] for row in rows})
    members = {name: [row for row in rows if row["collection"] == name] for name in names}
    return np.array(
        [statistic([row for name in rng.choice(names, len(names)) for row in members[name]]) for _ in range(draws)]
    )


def leave_one_collection_out(rows: list[dict], predictor: str) -> dict:
    predicted = []
    for row in rows:
        others = [other for other in rows if other["collection"] != row["collection"]]
        intercept, slope = least_squares([[other[predictor] for other in others]], [other["gain"] for other in others])[
            "coefficients"
        ]
        predicted.append(intercept + slope * row[predictor])
    gain = np.array([row["gain"] for row in rows])
    errors = gain - np.array(predicted)
    return {
        "mean_absolute_error": float(np.abs(errors).mean()),
        "r2": float(1 - (errors**2).sum() / ((gain - gain.mean()) ** 2).sum()),
        "fit": least_squares([[row[predictor] for row in rows]], gain)["coefficients"],
    }


def surplus(combination: Combination, accepted: np.ndarray) -> float:
    """Gain beyond interpolation when the orderer sorts the selector's top, with this many documents per query."""
    rankings = {
        name: pipelines.cascade(query, count)
        for (name, query), count in zip(combination.comparison.candidates.items(), accepted)
    }
    gain = combination.comparison.ndcg_of(rankings) - combination.orderer_ndcg
    return float(gain.mean()) - weighted_advantage(combination, accepted)


def surplus_over_interpolation(combinations: list[Combination], rng: np.random.Generator) -> dict:
    """Is the surplus still there when the accepted counts are dealt to the wrong queries?"""
    rows = []
    for combination in combinations:
        counts = combination.comparison.accepted()
        shuffled = np.mean([surplus(combination, rng.permutation(counts)) for _ in range(10)])
        rows.append({**combination.key, "surplus": surplus(combination, counts), "shuffled": float(shuffled)})

    def means(chosen: list[dict]) -> tuple[float, float]:
        return np.mean([row["surplus"] for row in chosen]), np.mean([row["shuffled"] for row in chosen])

    resampled = over_collections(rows, means, rng)
    return {
        "mean": means(rows)[0],
        "interval": percentile_interval(resampled[:, 0]),
        "share_positive": float(np.mean([row["surplus"] > 0 for row in rows])),
        "mean_with_shuffled_counts": means(rows)[1],
        "interval_with_shuffled_counts": percentile_interval(resampled[:, 1]),
        "larger_than_shuffled": float(np.mean([row["surplus"] > row["shuffled"] for row in rows])),
        "combinations": rows,
    }


def per_query_fit(combinations: list[Combination]) -> dict:
    """Gain against advantage query by query, cross-encoder as orderer."""
    chosen = [combination for combination in combinations if combination.orderer == "cross-encoder"]
    advantage = np.concatenate([c.selector_ndcg - c.orderer_ndcg for c in chosen])
    gain = np.concatenate([c.selection_ndcg - c.orderer_ndcg for c in chosen])
    short = np.concatenate([c.comparison.accepted() for c in chosen]) < 10
    return {
        "fewer than 10 accepted": least_squares([advantage[short]], gain[short]),
        "10 or more accepted": least_squares([advantage[~short]], gain[~short]),
    }


def main() -> None:
    combinations = main_combinations(near_duplicates_on_regulation)
    rows = [describe(combination) for combination in combinations]
    gain = [row["gain"] for row in rows]
    rng = np.random.default_rng(0)
    split = split_sample(combinations, rng)
    coefficients = over_collections(
        rows,
        lambda chosen: least_squares([[row["advantage"] for row in chosen]], [row["gain"] for row in chosen])[
            "coefficients"
        ],
        rng,
    )
    result = {
        "combinations": rows,
        "models": {
            name: least_squares([[row[column] for row in rows] for column in columns], gain)
            for name, columns in MODELS.items()
        },
        "advantage_and_gain_on_different_halves": split,
        "advantage_model_intervals": {
            "intercept": percentile_interval(coefficients[:, 0]),
            "slope": percentile_interval(coefficients[:, 1]),
        },
        "gain_of_rank_fusion_from_advantage": least_squares(
            [[row["advantage"] for row in rows]], [row["rank_fusion_gain"] for row in rows]
        ),
        "per_query": per_query_fit(combinations),
        "leave_one_collection_out": {
            "advantage": leave_one_collection_out(rows, "advantage"),
            "weighted advantage": leave_one_collection_out(rows, "weighted_advantage"),
            "weighted advantage, least biased labels": leave_one_collection_out(
                [
                    {**c.key, "gain": c.gain, "weighted_advantage": weighted_advantage(c, c.comparison.accepted())}
                    for c in main_combinations(least_biased)
                ],
                "weighted_advantage",
            ),
        },
        "surplus": surplus_over_interpolation(combinations, np.random.default_rng(0)),
    }
    save("gain_model", result, EXPLORATION)

    table(
        "Models of the gain of selection",
        ["predictors", "R2", "intercept"],
        [[name, model["r2"], model["coefficients"][0]] for name, model in result["models"].items()],
    )
    table(
        "Predicted for an unseen collection",
        ["predictor", "mean absolute error", "R2"],
        [[name, f"{x['mean_absolute_error']:.4f}", x["r2"]] for name, x in result["leave_one_collection_out"].items()],
    )
    extra = result["surplus"]
    print(
        f"\nsurplus over interpolation: {extra['mean']:+.4f}, "
        f"with shuffled counts {extra['mean_with_shuffled_counts']:+.4f}"
    )


if __name__ == "__main__":
    main()
