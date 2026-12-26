"""How good is every stored run on its own? Includes the models and wordings that no other analysis uses.

Decision models rank by the probability alone here, or by the grade alone where the run is marked "by grade".
"""

import numpy as np

from reranker_pilot.collections import COLLECTIONS, NEAR_DUPLICATES, STUDY_NAMES
from reranker_pilot.judges import Rankings
from reranker_pilot.labels import grades
from reranker_pilot.metrics import ndcg, precision_at_1, recall, reciprocal_rank
from reranker_pilot.paths import EXPLORATION, SCORES
from reranker_pilot.reporting import save, table
from reranker_pilot.scores import CROSS_ENCODER, read_scores, stored_ranking
from reranker_pilot.statistics import bootstrap_interval, paired_randomization

METRICS = {"MRR@10": reciprocal_rank, "P@1": precision_at_1, "R@10": recall}


def stored_runs(name: str) -> dict[str, Rankings]:
    runs = {}
    for path in sorted((SCORES / name / COLLECTIONS[name].candidates).glob("*.json")):
        runs[path.stem] = stored_ranking(name, path.stem)
        if "run_grade" in read_scores(name, path.stem):
            runs[f"{path.stem}, by grade"] = stored_ranking(name, path.stem, "run_grade")
    return runs


def evaluate(ranking: Rankings, baseline: Rankings, labels: dict) -> dict:
    """Against the cross-encoder, on the queries of the run that have labels."""
    queries = sorted(ranking.keys() & baseline.keys() & labels.keys())
    values = np.array([ndcg(ranking[query], labels[query]) for query in queries])
    ce = np.array([ndcg(baseline[query], labels[query]) for query in queries])
    return {
        "queries": len(queries),
        "nDCG@10": float(values.mean()),
        "interval": bootstrap_interval(values),
        "p_against_ce": paired_randomization(values, ce),
        **{
            title: float(np.mean([metric(ranking[q], labels[q]) for q in queries])) for title, metric in METRICS.items()
        },
    }


def main() -> None:
    samples = {name: (name, grades(name)) for name in STUDY_NAMES}
    samples["regulation, near duplicates"] = ("regulation", grades("regulation", NEAR_DUPLICATES.file))
    result = {}
    for sample, (name, labels) in samples.items():
        runs = stored_runs(name)
        result[sample] = {title: evaluate(ranking, runs[CROSS_ENCODER], labels) for title, ranking in runs.items()}
    save("every_run", result, EXPLORATION)

    for sample, systems in result.items():
        table(
            sample,
            ["system", "queries", "nDCG@10", "95% interval", "p against the CE", *METRICS],
            [
                [
                    system,
                    row["queries"],
                    row["nDCG@10"],
                    "{:.3f} to {:.3f}".format(*row["interval"]),
                    row["p_against_ce"],
                    *(row[metric] for metric in METRICS),
                ]
                for system, row in sorted(systems.items(), key=lambda item: -item[1]["nDCG@10"])
            ],
        )


if __name__ == "__main__":
    main()
