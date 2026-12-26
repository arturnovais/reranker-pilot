"""Can a router trained on labelled queries choose the better ranker per query, and does it beat selection?

The router is a logistic regression on statistics of the decision model's scores, trained on the other 12 collections.
The oracle picks the better of the two rankers for every query.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression

from reranker_pilot import pipelines
from reranker_pilot.collections import STUDY_NAMES, near_duplicates_on_regulation
from reranker_pilot.paths import EXPLORATION
from reranker_pilot.reporting import save, table
from reranker_pilot.scores import OPENAI, Comparison, compare, read_scores
from reranker_pilot.statistics import paired_randomization


def features(name: str, comparison: Comparison) -> np.ndarray:
    pairs = read_scores(name, OPENAI)["pairs"]
    rows = []
    for query, candidates in comparison.candidates.items():
        p = np.array([candidates.p[doc] for doc in candidates.docs])
        mean_grade = np.mean([pairs[query][doc]["grade"] for doc in candidates.docs])
        rows.append([(p >= 0.9).sum(), p.max(), p.mean(), (p >= 0.5).mean(), mean_grade, len(p)])
    return np.array(rows)


def train(x: np.ndarray, ce: np.ndarray, dm: np.ndarray):
    """Predict where the cross-encoder wins; a query counts by how much the choice matters."""
    mean, deviation = x.mean(axis=0), x.std(axis=0) + 1e-9
    model = LogisticRegression(max_iter=1000)
    model.fit((x - mean) / deviation, (ce > dm).astype(int), sample_weight=np.abs(ce - dm) + 1e-6)
    return lambda new: model.predict((new - mean) / deviation).astype(bool)


def main() -> None:
    comparisons = {name: compare(name, regime=near_duplicates_on_regulation(name)) for name in STUDY_NAMES}
    x = {name: features(name, comparison) for name, comparison in comparisons.items()}
    ce = {name: comparison.ndcg(pipelines.cross_encoder) for name, comparison in comparisons.items()}
    dm = {name: comparison.ndcg(pipelines.decision_model) for name, comparison in comparisons.items()}
    result = {}
    for name in STUDY_NAMES:
        others = [other for other in STUDY_NAMES if other != name]
        prefers_ce = train(*(np.concatenate([values[other] for other in others]) for values in (x, ce, dm)))(x[name])
        routed = np.where(prefers_ce, ce[name], dm[name])
        selection = comparisons[name].ndcg(pipelines.selection)
        oracle = np.maximum(ce[name], dm[name]).mean()
        better = max(ce[name].mean(), dm[name].mean())
        result[name] = {
            "better_ranker": float(better),
            "selection": float(selection.mean()),
            "router": float(routed.mean()),
            "oracle": float(oracle),
            "sent_to_ce_by_router": float(prefers_ce.mean()),
            "share_of_oracle_gain": float((selection.mean() - better) / (oracle - better)),
            "p_selection_against_router": paired_randomization(selection, routed),
        }
    save("query_router", result, EXPLORATION)

    table(
        "nDCG@10",
        ["collection", "better ranker", "selection", "router", "oracle", "p, selection against router"],
        [
            [
                name,
                row["better_ranker"],
                row["selection"],
                row["router"],
                row["oracle"],
                row["p_selection_against_router"],
            ]
            for name, row in result.items()
        ],
    )
    print(
        f"median share of the oracle's gain reached by selection: "
        f"{np.median([row['share_of_oracle_gain'] for row in result.values()]):.0%}"
    )


if __name__ == "__main__":
    main()
