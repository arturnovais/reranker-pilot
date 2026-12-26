"""Could the errors of the LLM judge explain its verdicts?

On Ulysses, where the judge graded the documents the consultants had not seen: its confusion with the consultants is
propagated into the comparison, and grades of documents that only the decision model found are lowered. On Regulation-
BR: the judge audits a sample of the original labels.
"""

import numpy as np

from analysis.completed_pools import by_query
from reranker_pilot import pipelines
from reranker_pilot.judges import (
    adjudication_sample,
    calibration_pairs,
    flat,
    judge_grades,
    probability_strata,
    unjudged_pool,
)
from reranker_pilot.labels import judged
from reranker_pilot.metrics import bpref, calibration_error, ndcg
from reranker_pilot.paths import EXPLORATION
from reranker_pilot.reporting import save, table
from reranker_pilot.scores import OPENAI, compare, load_scores
from reranker_pilot.statistics import paired_randomization, percentile_interval

PIPELINES = {"CE": pipelines.cross_encoder, "DM": pipelines.decision_model, "Selection": pipelines.selection}
DRAWS = 1000
LOWERED_SHARES = (0.06, 0.10, 1.0)
SEEDS = 20

ULYSSES = compare("ulysses")
RANKINGS = {title: ULYSSES.rankings(pipeline) for title, pipeline in PIPELINES.items()}
CONSULTANTS = flat(judged("ulysses"))
JUDGE = {pair: min(2, grade) for pair, grade in flat(judge_grades("ulysses", "regulatory")).items()}
COMPLETED = {pair: JUDGE[pair] for pair in sorted(unjudged_pool("ulysses")) if pair in JUDGE}


def scores(completed: dict) -> dict[str, np.ndarray]:
    """nDCG@10 per query of each pipeline when these grades complete those of the consultants."""
    labels = by_query(CONSULTANTS | completed, ULYSSES.queries)
    return {
        title: np.array([ndcg(ranking[query], labels[query]) for query in ULYSSES.queries])
        for title, ranking in RANKINGS.items()
    }


def confusion() -> np.ndarray:
    """Probability of each consultant grade given the judge's grade (rows), from the pairs that both graded."""
    counts = np.full((3, 3), 0.5)
    for pair in calibration_pairs("ulysses") & JUDGE.keys():
        counts[JUDGE[pair], CONSULTANTS[pair]] += 1
    return counts / counts.sum(axis=1, keepdims=True)


def propagated(rng: np.random.Generator) -> dict:
    """Replace each grade of the judge by a draw of what a consultant would have given."""
    probabilities = confusion()
    cumulative = probabilities[list(COMPLETED.values())].cumsum(axis=1)
    differences: dict[str, list[float]] = {"DM": [], "Selection": []}
    for _ in range(DRAWS):
        drawn = (cumulative <= rng.random(len(COMPLETED))[:, None]).sum(axis=1)
        means = {title: values.mean() for title, values in scores(dict(zip(COMPLETED, drawn.tolist()))).items()}
        for title, values in differences.items():
            values.append(means[title] - means["CE"])
    point = scores(COMPLETED)
    return {
        "confusion": probabilities.tolist(),
        "minus_ce": {
            title: {
                "with the judge's grades": float((point[title] - point["CE"]).mean()),
                "mean": float(np.mean(values)),
                "interval": percentile_interval(values),
                "share_positive": float(np.mean(np.array(values) > 0)),
            }
            for title, values in differences.items()
        },
    }


def with_lowered_grades() -> dict:
    """Lower by one the judge's grade of some of the documents that are in the top-10 of the DM and not of the CE."""
    only_dm = [
        (query, doc)
        for query, doc in COMPLETED
        if doc in RANKINGS["DM"][query][:10] and doc not in RANKINGS["CE"][query][:10]
    ]
    result = {}
    for share in LOWERED_SHARES:
        runs = []
        for seed in range(SEEDS if share < 1 else 1):
            lowered = np.random.default_rng(seed).random(len(only_dm)) < share
            changed = {pair: max(0, COMPLETED[pair] - 1) for pair, chosen in zip(only_dm, lowered) if chosen}
            runs.append(scores(COMPLETED | changed))
        result[share] = {
            **{title: float(np.mean([run[title].mean() for run in runs])) for title in PIPELINES},
            "largest_p_of_dm_against_ce": max(paired_randomization(run["DM"], run["CE"]) for run in runs),
        }
    return {"documents": len(only_dm), "by_share": result}


def human_labels_only(threshold: int) -> dict:
    """bpref uses the consultants' grades alone, so no judge is involved."""
    values = {
        title: np.array(
            [
                value
                for query in ULYSSES.queries
                if (value := bpref(ranking[query], judged("ulysses")[query], threshold)) is not None
            ]
        )
        for title, ranking in RANKINGS.items()
    }
    return {
        **{title: float(x.mean()) for title, x in values.items()},
        "p_of_dm_against_ce": paired_randomization(values["DM"], values["CE"]),
    }


def audit_of_regulation() -> dict:
    """How the judge grades candidates of each probability, and how calibrated that makes the decision model look."""
    grades, strata = flat(judge_grades("regulation", "regulatory")), probability_strata()
    sample = adjudication_sample()
    rows, weights = [], []
    for stratum, pairs in sample.items():
        for query, doc in pairs:
            p = load_scores("regulation", OPENAI)[query].p[doc]
            rows.append((p, grades[query, doc] >= 2, stratum == "gold"))
            weights.append(len(strata[stratum]) / len(pairs))
    copies = np.maximum(1, np.round(np.array(weights) / min(weights)).astype(int))
    p, relevant, gold = np.repeat(np.array(rows, float), copies, axis=0).T
    by_stratum = {
        stratum: {
            "candidates": len(strata[stratum]),
            "graded": len(pairs),
            "mean_grade": float(np.mean([grades[pair] for pair in pairs])),
            "relevant": float(np.mean([grades[pair] >= 2 for pair in pairs])),
        }
        for stratum, pairs in sample.items()
    }
    return {
        "by_stratum": by_stratum,
        "calibration_error_with_the_judge": calibration_error(p, relevant),
        "calibration_error_with_the_original_labels": calibration_error(p, gold),
    }


def main() -> None:
    result = {
        "judge_confusion_propagated": propagated(np.random.default_rng(0)),
        "lowered_grades": with_lowered_grades(),
        "bpref_on_human_labels": {threshold: human_labels_only(threshold) for threshold in (1, 2)},
        "audit_of_regulation": audit_of_regulation(),
    }
    save("judge_errors", result, EXPLORATION)

    table(
        "Ulysses, completed labels: difference to the cross-encoder",
        ["pipeline", "judge's grades", "grades drawn from the confusion", "95% interval"],
        [
            [title, x["with the judge's grades"], x["mean"], "{:.3f} to {:.3f}".format(*x["interval"])]
            for title, x in result["judge_confusion_propagated"]["minus_ce"].items()
        ],
    )
    table(
        "Ulysses: nDCG@10 when grades of documents found only by the DM are lowered",
        ["share lowered", *PIPELINES, "largest p"],
        [[share, *row.values()] for share, row in result["lowered_grades"]["by_share"].items()],
    )
    table(
        "Ulysses: bpref on human labels",
        ["relevant from grade", *PIPELINES, "p, DM against CE"],
        [[threshold, *row.values()] for threshold, row in result["bpref_on_human_labels"].items()],
    )
    audit = result["audit_of_regulation"]
    table(
        "Regulation-BR: candidates audited by the judge",
        ["probability", "candidates", "graded", "mean grade", "relevant"],
        [[stratum, *row.values()] for stratum, row in audit["by_stratum"].items()],
    )
    print(
        f"ECE of OpenAI: {audit['calibration_error_with_the_judge']:.3f} with the judge's grades, "
        f"{audit['calibration_error_with_the_original_labels']:.3f} with the original labels"
    )


if __name__ == "__main__":
    main()
