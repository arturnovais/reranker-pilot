"""Ranking metrics and calibration error."""

import math

import numpy as np

Grades = dict[str, int]


def dcg(gains: list[int]) -> float:
    return sum((2**gain - 1) / math.log2(position + 2) for position, gain in enumerate(gains))


def ndcg(ranking: list[str], grades: Grades, k: int = 10) -> float:
    ideal = dcg(sorted(grades.values(), reverse=True)[:k])
    return dcg([grades.get(doc, 0) for doc in ranking[:k]]) / ideal if ideal > 0 else 0.0


def relevant(grades: Grades) -> set[str]:
    """Documents that count as relevant for binary metrics: grade 2 or more when the grades are graded."""
    threshold = 2 if max(grades.values(), default=1) > 1 else 1
    return {doc for doc, grade in grades.items() if grade >= threshold}


def reciprocal_rank(ranking: list[str], grades: Grades, k: int = 10) -> float:
    hits = relevant(grades)
    return next((1 / position for position, doc in enumerate(ranking[:k], 1) if doc in hits), 0.0)


def recall(ranking: list[str], grades: Grades, k: int = 10) -> float:
    hits = relevant(grades)
    return len(hits & set(ranking[:k])) / len(hits) if hits else 0.0


def precision_at_1(ranking: list[str], grades: Grades) -> float:
    return float(bool(ranking) and ranking[0] in relevant(grades))


def calibration_error(probabilities, outcomes, bins: int = 10) -> float:
    """Expected calibration error over equal-width bins."""
    probabilities, outcomes = np.asarray(probabilities, float), np.asarray(outcomes, float)
    edges = np.linspace(0, 1, bins + 1)
    bin_of = np.clip(np.digitize(probabilities, edges[1:-1]), 0, bins - 1)
    error = 0.0
    for index in range(bins):
        members = bin_of == index
        if members.any():
            error += members.mean() * abs(probabilities[members].mean() - outcomes[members].mean())
    return float(error)


def auroc(scores, outcomes) -> float:
    """Probability that a relevant pair scores above an irrelevant one, ties counted as one half."""
    scores, outcomes = np.asarray(scores, float), np.asarray(outcomes, int)
    positive, negative = scores[outcomes == 1], np.sort(scores[outcomes == 0])
    below = np.searchsorted(negative, positive, side="left")
    tied = np.searchsorted(negative, positive, side="right") - below
    return float((below + 0.5 * tied).sum() / (len(positive) * len(negative)))


def bpref(ranking: list[str], judged: Grades, threshold: int = 2) -> float | None:
    """How often judged relevant documents rank above judged irrelevant ones, as in trec_eval."""
    hits = {doc for doc, grade in judged.items() if grade >= threshold}
    if not hits:
        return None
    limit = min(len(hits), len(judged) - len(hits))
    score, irrelevant_seen = 0.0, 0
    for doc in ranking:
        if doc in hits:
            score += 1 - (min(irrelevant_seen, limit) / limit if limit else 0.0)
        elif doc in judged:
            irrelevant_seen += 1
    return score / len(hits)


def quadratic_kappa(a, b) -> float:
    """Agreement between two graders beyond chance, with quadratic weights. For yes/no grades it is Cohen's kappa."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    by_chance = a.var() + b.var() + (a.mean() - b.mean()) ** 2
    return float(1 - ((a - b) ** 2).mean() / by_chance)
