"""Can a cascade stop early when a stage is confident? Jev list-wise, then fusion with the cross-encoder, then Gemini.

The probability of the cross-encoder is calibrated, and the two stopping thresholds are chosen, on half of the
questions.
"""

from itertools import product
from typing import NamedTuple

import numpy as np
from sklearn.isotonic import IsotonicRegression

from reranker_pilot.collections import COMPLETED_ALL_SYSTEMS, NATIVE
from reranker_pilot.labels import grades
from reranker_pilot.metrics import calibration_error, ndcg
from reranker_pilot.paths import EXPLORATION
from reranker_pilot.pipelines import order
from reranker_pilot.reporting import save, table
from reranker_pilot.scores import CROSS_ENCODER, GEMINI_LISTWISE, load_scores, read_scores, stored_ranking

COLLECTION = "regulation"
# US$ per question: Jev and Gemini as billed, 30 pairs on a busy H100 for the cross-encoder.
DOLLARS = (0.00089, 0.00104, 0.0134)
FIRST_STOP = (0.0, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99, 1.01)
SECOND_STOP = (0.0, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 1.01)
COST_WEIGHTS = (0.0, 2.0, 5.0, 10.0)
SPLITS = 5


class Stages(NamedTuple):
    """Per question: nDCG@10 after each stage, confidence of the first, and score of the first passage of the second."""

    ndcg: np.ndarray
    confidence: np.ndarray
    score: np.ndarray

    def of(self, chosen: np.ndarray) -> "Stages":
        return Stages(self.ndcg[chosen], self.confidence[chosen], self.score[chosen])


def stages(queries: list[str], labels: dict) -> Stages:
    ce, gemini = load_scores(COLLECTION, CROSS_ENCODER), stored_ranking(COLLECTION, GEMINI_LISTWISE)
    listwise = read_scores(COLLECTION, "dm-list-jev-en")["pairs"]
    rows, confidence, score = [], [], []
    for query in queries:
        jev = {doc: pair["p"] for doc, pair in listwise[query].items()}
        fused = order(ce[query].p, {doc: p + jev[doc] for doc, p in ce[query].p.items()})
        rows.append([ndcg(ranking, labels[query]) for ranking in (order(ce[query].p, jev), fused, gemini[query])])
        confidence.append(max(jev.values()))
        score.append(ce[query].p[fused[0]])
    return Stages(np.array(rows), np.array(confidence), np.array(score))


def run(data: Stages, calibrated: np.ndarray, first_stop: float, second_stop: float) -> tuple[float, float, np.ndarray]:
    """nDCG@10, US$ per question, and the share of the questions that reaches each stage."""
    reaches_second = data.confidence < first_stop
    reaches_third = reaches_second & (calibrated < second_stop)
    stage = reaches_second.astype(int) + reaches_third
    reached = np.array([1.0, reaches_second.mean(), reaches_third.mean()])
    return float(data.ndcg[np.arange(len(stage)), stage].mean()), float(reached @ DOLLARS), reached


def best_stops(data: Stages, scores: np.ndarray, weight: float) -> tuple[float, float]:
    def value(stops: tuple[float, float]) -> float:
        quality, dollars, _ = run(data, scores, *stops)
        return quality - weight * dollars

    return max(product(FIRST_STOP, SECOND_STOP), key=value)


def judged_scores(queries, judged: dict) -> tuple[np.ndarray, np.ndarray]:
    ce = load_scores(COLLECTION, CROSS_ENCODER)
    pairs = [
        (ce[query].p[doc], grade >= 2)
        for query in queries
        for doc, grade in judged[query].items()
        if doc in ce[query].p
    ]
    scores, is_relevant = zip(*pairs)
    return np.array(scores), np.array(is_relevant)


def orchestrate(labels: dict, judged: dict) -> dict:
    queries = sorted(labels.keys() & stored_ranking(COLLECTION, GEMINI_LISTWISE).keys())
    data = stages(queries, labels)
    rng = np.random.default_rng(0)
    outcomes = {weight: [] for weight in COST_WEIGHTS}
    errors = []
    for _ in range(SPLITS):
        halves = [np.sort(half) for half in np.split(rng.permutation(len(queries)), [len(queries) // 2])]
        for training, held_out in (halves, halves[::-1]):
            scores, is_relevant = judged_scores([queries[index] for index in training], judged)
            calibration = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(scores, is_relevant)
            scores, is_relevant = judged_scores([queries[index] for index in held_out], judged)
            errors.append(
                (calibration_error(scores, is_relevant), calibration_error(calibration.predict(scores), is_relevant))
            )
            seen, unseen = data.of(training), data.of(held_out)
            seen_scores, unseen_scores = calibration.predict(seen.score), calibration.predict(unseen.score)
            for weight in COST_WEIGHTS:
                stops = best_stops(seen, seen_scores, weight)
                outcomes[weight].append(run(unseen, unseen_scores, *stops))
    return {
        "always": dict(zip(("Jev", "Jev + cross-encoder", "Gemini"), data.ndcg.mean(axis=0).tolist())),
        "by_cost_weight": {
            weight: {
                "ndcg": float(np.mean([ndcg_ for ndcg_, _, _ in runs])),
                "dollars_per_1000": float(1000 * np.mean([dollars for _, dollars, _ in runs])),
                "reach_ce": float(np.mean([reached[1] for _, _, reached in runs])),
                "reach_gemini": float(np.mean([reached[2] for _, _, reached in runs])),
            }
            for weight, runs in outcomes.items()
        },
        "calibration_error_of_ce": dict(zip(("raw", "calibrated"), np.mean(errors, axis=0).tolist())),
    }


def main() -> None:
    judged = grades(COLLECTION, COMPLETED_ALL_SYSTEMS.file)
    result = {
        "native": orchestrate(grades(COLLECTION, NATIVE.file), judged),
        "completed": orchestrate(judged, judged),
    }
    save("three_stage_cascade", result, EXPLORATION)

    for labels, outcome in result.items():
        print(
            f"\n{labels} labels, one ranker for every question:", {k: round(v, 3) for k, v in outcome["always"].items()}
        )
        table(
            "Cascade, by weight of the cost",
            ["weight", "nDCG@10", "US$ per 1,000", "reach the CE", "reach Gemini"],
            [
                [weight, x["ndcg"], f"{x['dollars_per_1000']:.2f}", f"{x['reach_ce']:.0%}", f"{x['reach_gemini']:.0%}"]
                for weight, x in outcome["by_cost_weight"].items()
            ],
        )


if __name__ == "__main__":
    main()
