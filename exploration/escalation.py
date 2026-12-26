"""Send a question to a more expensive ranker only when the cheap one is not confident.

The confidence of the cheap ranker (first minus second probability) is compared with the margin of the first stage, with
random escalation and with an oracle that escalates exactly where it helps.
"""

import numpy as np

from reranker_pilot.collections import COLLECTIONS
from reranker_pilot.labels import grades
from reranker_pilot.metrics import auroc, ndcg, relevant
from reranker_pilot.paths import EXPLORATION
from reranker_pilot.reporting import save, table
from reranker_pilot.scores import CROSS_ENCODER, GEMINI_LISTWISE, JEV, load_scores, stored_ranking
from reranker_pilot.statistics import paired_randomization
from reranker_pilot.texts import first_stage_run

JEV_LISTWISE = "dm-list-jev-en"
CASCADES = [
    ("regulation", JEV_LISTWISE, GEMINI_LISTWISE),
    ("regulation", JEV_LISTWISE, CROSS_ENCODER),
    ("regulation", JEV_LISTWISE, JEV),
    ("regulation", JEV, CROSS_ENCODER),
    ("aneel", JEV_LISTWISE, CROSS_ENCODER),
    ("scifact", JEV_LISTWISE, CROSS_ENCODER),
]
SHARES = (0.1, 0.2, 0.3, 0.5, 0.7)
RANDOM_DRAWS = 200


def margin(scores: list[float]) -> float:
    if len(scores) < 2:
        return sum(scores)
    first, second = sorted(scores, reverse=True)[:2]
    return first - second


def escalate(chosen: np.ndarray, cheap: np.ndarray, expensive: np.ndarray) -> np.ndarray:
    mixed = cheap.copy()
    mixed[chosen] = expensive[chosen]
    return mixed


def evaluate(collection: str, cheap: str, expensive: str) -> dict:
    labels = grades(collection)
    rankings = {system: stored_ranking(collection, system) for system in (cheap, expensive)}
    queries = sorted(rankings[cheap].keys() & rankings[expensive].keys() & labels.keys())
    a, b = (
        np.array([ndcg(rankings[system][query], labels[query]) for query in queries]) for system in (cheap, expensive)
    )
    probabilities, first_stage = (
        load_scores(collection, cheap),
        first_stage_run(collection, COLLECTIONS[collection].first_stage),
    )
    signals = {
        "confidence": np.array([margin(list(probabilities[query].p.values())) for query in queries]),
        "first-stage margin": np.array([margin([score for _, score in first_stage[query][:2]]) for query in queries]),
    }
    rng = np.random.default_rng(0)
    by_share = {}
    for share in SHARES:
        count = round(share * len(queries))
        least_sure = {title: np.argsort(signal, kind="stable")[:count] for title, signal in signals.items()}
        by_confidence = escalate(least_sure["confidence"], a, b)
        by_share[share] = {
            "confidence": float(by_confidence.mean()),
            "first-stage margin": float(escalate(least_sure["first-stage margin"], a, b).mean()),
            "random": float(
                np.mean(
                    [escalate(rng.choice(len(queries), count, replace=False), a, b).mean() for _ in range(RANDOM_DRAWS)]
                )
            ),
            "oracle": float(escalate(np.argsort(a - b, kind="stable")[:count], a, b).mean()),
            "p_against_cheap": paired_randomization(by_confidence, a),
            "p_against_expensive": paired_randomization(by_confidence, b),
        }
    right_first = [rankings[cheap][query][0] in relevant(labels[query]) for query in queries]
    return {
        "collection": collection,
        "cheap": cheap,
        "expensive": expensive,
        "cheap_ndcg": float(a.mean()),
        "expensive_ndcg": float(b.mean()),
        "by_share_escalated": by_share,
        "auroc_for_a_correct_first_passage": {title: auroc(signal, right_first) for title, signal in signals.items()},
    }


def main() -> None:
    result = [evaluate(*cascade) for cascade in CASCADES]
    save("escalation", result, EXPLORATION)

    table(
        "nDCG@10 when 30% of the questions are escalated",
        ["collection", "cheap", "expensive", "cheap alone", "by confidence", "at random", "oracle", "expensive alone"],
        [
            [
                x["collection"],
                x["cheap"],
                x["expensive"],
                x["cheap_ndcg"],
                *(x["by_share_escalated"][0.3][key] for key in ("confidence", "random", "oracle")),
                x["expensive_ndcg"],
            ]
            for x in result
        ],
    )


if __name__ == "__main__":
    main()
