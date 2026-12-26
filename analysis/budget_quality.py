"""Figure 3: quality against the share of candidates the cross-encoder scores, for several ways of choosing them."""

from functools import partial

import numpy as np

from reranker_pilot import pipelines
from reranker_pilot.collections import STUDY_NAMES, label
from reranker_pilot.pipelines import REJECT, THRESHOLD, Candidates
from reranker_pilot.reporting import save, table
from reranker_pilot.scores import Comparison, compare
from reranker_pilot.statistics import paired_randomization, verdict

THRESHOLDS = (0.999, 0.99, 0.95, 0.9, 0.8, 0.7, 0.5, 0.3, 0.2)
SHARES = np.linspace(0, 1, 41)


def share_sent(comparison: Comparison, kept) -> float:
    return float(
        np.mean([len(kept(candidates)) / len(candidates.docs) for candidates in comparison.candidates.values()])
    )


def gain(comparison: Comparison, pipeline, **options) -> float:
    return float(comparison.ndcg(pipeline, **options).mean() - comparison.ndcg(pipelines.cross_encoder).mean())


def first_share(query: Candidates, share: float) -> set[str]:
    return set(query.docs[: round(share * len(query.docs))])


def truncated(query: Candidates, share: float) -> list[str]:
    """The cross-encoder orders the first stage's top candidates and the decision model orders the others."""
    return pipelines.gate(query, first_share(query, share))


def not_rejected(query: Candidates) -> set[str]:
    return {doc for doc in query.docs if query.p[doc] > REJECT}


def uncertain(query: Candidates) -> set[str]:
    return {doc for doc in query.docs if REJECT < query.p[doc] < THRESHOLD}


def curves(comparison: Comparison) -> dict:
    """Share of candidates sent to the cross-encoder and gain over scoring all of them."""
    return {
        "selection": [
            (
                share_sent(comparison, partial(pipelines.accepted, threshold=t)),
                gain(comparison, pipelines.selection, threshold=t),
            )
            for t in THRESHOLDS
        ],
        "truncation": [(float(share), gain(comparison, truncated, share=share)) for share in SHARES],
        "uncertain band": [(share_sent(comparison, uncertain), gain(comparison, pipelines.uncertain_band))],
        "all but confident rejects": [(share_sent(comparison, not_rejected), gain(comparison, pipelines.not_rejected))],
        "DM alone": [(0.0, gain(comparison, pipelines.decision_model))],
    }


def same_budget(comparison: Comparison) -> dict:
    """Selection against other ways of spending the same number of cross-encoder calls."""
    accepted = {query: len(pipelines.accepted(candidates)) for query, candidates in comparison.candidates.items()}
    selection = comparison.ndcg(pipelines.selection)
    truncation = comparison.ndcg_of(
        {
            query: pipelines.truncation(candidates, accepted[query])
            for query, candidates in comparison.candidates.items()
        }
    )
    mean_accepted = max(1, round(np.mean(list(accepted.values()))))
    cascades = {"top 10": 10, "mean accepted": mean_accepted}
    result = {
        "selection": float(selection.mean()),
        "truncation": {
            "ndcg": float(truncation.mean()),
            "p": paired_randomization(selection, truncation),
            "verdict_of_selection": verdict(selection, truncation),
        },
    }
    for name, kept in cascades.items():
        cascade = comparison.ndcg(pipelines.cascade, kept=kept)
        result[f"cascade on the DM's {name}"] = {
            "kept": kept,
            "ndcg": float(cascade.mean()),
            "p": paired_randomization(selection, cascade),
            "verdict_of_selection": verdict(selection, cascade),
        }
    return result


def main() -> None:
    comparisons = {name: compare(name) for name in STUDY_NAMES}
    per_collection = [curves(comparison) for comparison in comparisons.values()]
    average = {
        strategy: np.mean([collection[strategy] for collection in per_collection], axis=0).tolist()
        for strategy in per_collection[0]
    }
    budgets = {name: same_budget(comparison) for name, comparison in comparisons.items()}
    save("budget_quality", {"thresholds": THRESHOLDS, "curves": average, "same_budget": budgets})

    table(
        "Average over the 13 collections",
        ["strategy", "share sent to the CE", "gain over the CE"],
        [
            [f"selection, threshold {t}", share, f"{gained:+.4f}"]
            for t, (share, gained) in zip(THRESHOLDS, average["selection"])
        ]
        + [
            [name, *average[name][0][:1], f"{average[name][0][1]:+.4f}"]
            for name in ("uncertain band", "all but confident rejects", "DM alone")
        ],
    )
    alternatives = [key for key in budgets["trecdl"] if key != "selection"]
    table(
        "nDCG@10 at the budget of selection",
        ["collection", "selection", *alternatives],
        [[label(name), row["selection"], *(row[key]["ndcg"] for key in alternatives)] for name, row in budgets.items()],
    )
    for key in alternatives:
        verdicts = [row[key]["verdict_of_selection"] for row in budgets.values()]
        print(f"selection against {key}: {verdicts.count(1)} wins, {verdicts.count(-1)} losses")


if __name__ == "__main__":
    main()
