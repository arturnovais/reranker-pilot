"""Figure 2 and the calibration numbers of RQ1: how often candidates with a given probability are relevant."""

from itertools import pairwise

import numpy as np

from reranker_pilot.collections import COLLECTIONS
from reranker_pilot.labels import judged
from reranker_pilot.metrics import calibration_error
from reranker_pilot.pipelines import REJECT, THRESHOLD
from reranker_pilot.reporting import save, table
from reranker_pilot.scores import DECISION_MODELS, load_scores

JUDGED_COLLECTIONS = ["normastcu", "ulysses", "trecdl-pt", "trecdl"]
BINS = np.linspace(0, 1, 11)


def reliability(probabilities: np.ndarray, outcomes: np.ndarray) -> list[dict]:
    points = []
    for low, high in pairwise(BINS):
        inside = (probabilities >= low) & ((probabilities < high) | (high == 1))
        if inside.any():
            points.append(
                {
                    "mean_probability": float(probabilities[inside].mean()),
                    "share_relevant": float(outcomes[inside].mean()),
                    "pairs": int(inside.sum()),
                }
            )
    return points


def summary(probabilities: np.ndarray, outcomes: np.ndarray) -> dict:
    accept, reject = probabilities >= THRESHOLD, probabilities <= REJECT
    return {
        "pairs": len(probabilities),
        "share_relevant": float(outcomes.mean()),
        "calibration_error": calibration_error(probabilities, outcomes),
        "accepted": float(accept.mean()),
        "relevant_among_accepted": float(outcomes[accept].mean()),
        "relevant_among_rejected": float(outcomes[reject].mean()),
        "reliability": reliability(probabilities, outcomes),
    }


def judged_candidates(name: str, system: str) -> dict:
    labels, threshold = judged(name), COLLECTIONS[name].relevant_grade
    pairs = [
        (p, labels[query][doc] >= threshold)
        for query, scores in load_scores(name, system).items()
        for doc, p in scores.p.items()
        if doc in labels.get(query, {})
    ]
    probabilities, outcomes = map(np.array, zip(*pairs))
    return summary(probabilities, outcomes.astype(int))


def first_stage_top_10(name: str, system: str) -> dict:
    """Candidates chosen by the first stage alone, which NIST judged almost completely; unjudged ones are irrelevant."""
    labels, threshold = judged(name), COLLECTIONS[name].relevant_grade
    pairs = [
        (p, labels[query].get(doc, 0) >= threshold, doc in labels[query])
        for query, scores in load_scores(name, system).items()
        for doc, p in list(scores.p.items())[:10]
    ]
    probabilities, outcomes, known = map(np.array, zip(*pairs))
    return {"judged": float(known.mean()), **summary(probabilities, outcomes.astype(int))}


def main() -> None:
    result = {
        "judged_candidates": {
            name: {model: judged_candidates(name, system) for model, system in DECISION_MODELS.items()}
            for name in JUDGED_COLLECTIONS
        },
        "trecdl_first_stage_top_10": {
            model: first_stage_top_10("trecdl", system) for model, system in DECISION_MODELS.items()
        },
    }
    save("calibration", result)
    samples = {**result["judged_candidates"], "trecdl, first-stage top-10": result["trecdl_first_stage_top_10"]}
    table(
        "Calibration of the decision models",
        ["sample", "model", "pairs", "ECE", "relevant if p >= 0.9", "relevant if p <= 0.1"],
        [
            [
                name,
                model,
                row["pairs"],
                row["calibration_error"],
                row["relevant_among_accepted"],
                row["relevant_among_rejected"],
            ]
            for name, models in samples.items()
            for model, row in models.items()
        ],
    )


if __name__ == "__main__":
    main()
