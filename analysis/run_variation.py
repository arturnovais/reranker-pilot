"""RQ1: Jev asked three times about the same candidates, to separate its verdicts from the noise of the service."""

from itertools import combinations

import numpy as np
from scipy.stats import spearmanr

from reranker_pilot.collections import JUDGED_ONLY, NATIVE, label
from reranker_pilot.pilot import PIPELINES
from reranker_pilot.reporting import save, table
from reranker_pilot.scores import JEV, compare, load_scores
from reranker_pilot.statistics import paired_randomization

RUNS = [JEV, f"{JEV}-rep1", f"{JEV}-rep2"]
REGIMES = {
    "normastcu": {"native": NATIVE, "judged only": JUDGED_ONLY},
    "trecdl": {"native": NATIVE},
    "trecdl-pt": {"native": NATIVE},
    "bsard": {"native": NATIVE},
    "ulysses": {"native": NATIVE, "judged only": JUDGED_ONLY},
}


def spread(name: str, regime) -> dict:
    comparisons = [compare(name, run, regime=regime) for run in RUNS]
    result = {"queries": len(comparisons[0])}
    for pipeline in ("DM", "Sum", "Selection"):
        scores = [comparison.ndcg(PIPELINES[pipeline]) for comparison in comparisons]
        means = [float(score.mean()) for score in scores]
        result[pipeline] = {
            "ndcg": means,
            "mean": float(np.mean(means)),
            "sd": float(np.std(means, ddof=1)),
            "p_against_ce": [
                paired_randomization(score, comparison.ndcg(PIPELINES["CE"]))
                for score, comparison in zip(scores, comparisons)
            ],
        }
    return result


def agreement(name: str) -> list[dict]:
    """Between two runs: pairs with exactly the same probability, and rank correlation of the probabilities."""
    queries = compare(name, JEV).queries
    runs = [np.array([p for query in queries for p in load_scores(name, run)[query].p.values()]) for run in RUNS]
    return [
        {
            "runs": [first, second],
            "identical": float(np.mean(runs[first] == runs[second])),
            "spearman": float(spearmanr(runs[first], runs[second]).statistic),
        }
        for first, second in combinations(range(len(RUNS)), 2)
    ]


def main() -> None:
    result = {
        name: {
            "regimes": {title: spread(name, regime) for title, regime in regimes.items()},
            "agreement": agreement(name),
        }
        for name, regimes in REGIMES.items()
    }
    save("run_variation", result)
    table(
        "nDCG@10 of Jev over three runs",
        ["collection", "labels", "alone", "sd", "selection", "sd"],
        [
            [
                label(name),
                title,
                row["DM"]["mean"],
                f"{row['DM']['sd']:.4f}",
                row["Selection"]["mean"],
                f"{row['Selection']['sd']:.4f}",
            ]
            for name, collection in result.items()
            for title, row in collection["regimes"].items()
        ],
    )


if __name__ == "__main__":
    main()
