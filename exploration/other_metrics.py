"""Do other metrics tell the same story? MRR@10, recall@10, precision at 1, and nDCG@10 with linear gains."""

import math

import numpy as np

from reranker_pilot import pipelines
from reranker_pilot.collections import MITIGATED, NATIVE, STUDY_NAMES
from reranker_pilot.metrics import ndcg, precision_at_1, recall, reciprocal_rank
from reranker_pilot.paths import EXPLORATION
from reranker_pilot.reporting import save, table
from reranker_pilot.scores import Comparison, compare
from reranker_pilot.statistics import verdict

PIPELINES = {
    "CE": pipelines.cross_encoder,
    "DM": pipelines.decision_model,
    "Sum": pipelines.fusion_sum,
    "Selection": pipelines.selection,
}
METRICS = {"nDCG@10": ndcg, "MRR@10": reciprocal_rank, "R@10": recall, "P@1": precision_at_1}


def linear_ndcg(ranking: list[str], grades: dict[str, int]) -> float:
    def dcg(gains: list[int]) -> float:
        return sum(gain / math.log2(position + 2) for position, gain in enumerate(gains[:10]))

    ideal = dcg(sorted(grades.values(), reverse=True))
    return dcg([grades.get(doc, 0) for doc in ranking]) / ideal if ideal > 0 else 0.0


def per_query(comparison: Comparison, pipeline, metric) -> np.ndarray:
    rankings = comparison.rankings(pipeline)
    return np.array([metric(rankings[query], comparison.labels[query]) for query in comparison.queries])


def every_metric(name: str, regime) -> dict:
    comparison = compare(name, regime=regime)
    return {
        title: {metric: float(per_query(comparison, pipeline, function).mean()) for metric, function in METRICS.items()}
        for title, pipeline in PIPELINES.items()
    }


def verdicts(name: str, metric) -> dict[str, int]:
    """Significance against the cross-encoder: 1 above, -1 below, 0 neither."""
    values = {title: per_query(compare(name), pipeline, metric) for title, pipeline in PIPELINES.items()}
    return {title: verdict(values[title], values["CE"]) for title in ("DM", "Sum", "Selection")}


def main() -> None:
    values = {
        name: {"native": every_metric(name, NATIVE)}
        | ({"least biased": every_metric(name, MITIGATED[name])} if name in MITIGATED else {})
        for name in STUDY_NAMES
    }
    gains = {name: {"exponential": verdicts(name, ndcg), "linear": verdicts(name, linear_ndcg)} for name in STUDY_NAMES}
    changed = [
        [name, title]
        for name, by_gain in gains.items()
        for title in by_gain["linear"]
        if by_gain["linear"][title] != by_gain["exponential"][title]
    ]
    result = {"metrics": values, "verdicts_by_gain": gains, "verdicts_changed_by_linear_gains": changed}
    save("other_metrics", result, EXPLORATION)

    table(
        "Native labels",
        ["collection", "pipeline", *METRICS],
        [[name, title, *row.values()] for name, regimes in values.items() for title, row in regimes["native"].items()],
    )
    print(f"verdicts against the cross-encoder that change with linear gains: {changed or 'none'}")


if __name__ == "__main__":
    main()
