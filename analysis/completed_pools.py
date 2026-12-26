"""RQ4: what happens when an LLM judge grades the unjudged documents, and how much a correction recovers."""

from collections.abc import Callable

import numpy as np

from reranker_pilot import pipelines
from reranker_pilot.judges import Pair, depletion_pool, flat, judge_grades, unjudged_pool
from reranker_pilot.labels import judged
from reranker_pilot.metrics import ndcg
from reranker_pilot.reporting import save, table
from reranker_pilot.scores import Comparison, compare
from reranker_pilot.statistics import paired_randomization

DEPTHS = (5, 10, 15)
COMPARED = {"DM": pipelines.decision_model, "Selection": pipelines.selection}
ENOUGH_PAIRS = 5

Grades = dict[Pair, float]


def by_query(grades: Grades, queries: list[str]) -> dict[str, dict[str, float]]:
    labels: dict[str, dict[str, float]] = {query: {} for query in queries}
    for (query, doc), grade in grades.items():
        if query in labels and grade > 0:
            labels[query][doc] = grade
    return labels


def against_ce(comparison: Comparison, grades: Grades) -> dict[str, dict[str, float]]:
    labels = by_query(grades, comparison.queries)

    def scores(pipeline: pipelines.Pipeline) -> np.ndarray:
        rankings = comparison.rankings(pipeline)
        return np.array([ndcg(rankings[query], labels[query]) for query in comparison.queries])

    ce = scores(pipelines.cross_encoder)
    return {
        name: {"gain": float((scores(pipeline) - ce).mean()), "p": paired_randomization(scores(pipeline), ce)}
        for name, pipeline in COMPARED.items()
    }


def found_by(comparison: Comparison) -> Callable[[Pair], str]:
    """Which of the two rankers has the document in its first ten."""
    ce = comparison.rankings(pipelines.cross_encoder)
    dm = comparison.rankings(pipelines.decision_model)

    def group(pair: Pair) -> str:
        query, doc = pair
        in_ce, in_dm = doc in ce[query][:10], doc in dm[query][:10]
        return "both" if in_ce and in_dm else "DM only" if in_dm else "CE only" if in_ce else "neither"

    return group


def correction(
    human: Grades, judge: Grades, group: Callable[[Pair], str], highest: int
) -> Callable[[Pair, int], float]:
    """Mean human grade for each judge grade, per group of documents, learned on the pairs graded by both."""
    in_group: dict[tuple[str, int], list[float]] = {}
    overall: dict[int, list[float]] = {}
    for pair in judge.keys() & human.keys():
        in_group.setdefault((group(pair), judge[pair]), []).append(human[pair])
        overall.setdefault(judge[pair], []).append(human[pair])

    def expected(pair: Pair, grade: int) -> float:
        seen = in_group.get((group(pair), grade), [])
        if len(seen) < ENOUGH_PAIRS:
            seen = overall.get(grade, [min(highest, grade)])
        return float(np.mean(seen))

    return expected


def depleted_trecdl(depth: int) -> dict:
    """Judgements for the top of the first stage only; the judge grades the rest of the pool."""
    comparison = compare("trecdl")
    nist = flat(judged("trecdl"))
    judge = {pair: grade for pair, grade in flat(judge_grades("trecdl")).items() if pair in depletion_pool()}
    first = {(query, doc) for query, candidates in comparison.candidates.items() for doc in candidates.docs[:depth]}
    native = {pair: grade for pair, grade in nist.items() if pair in first}
    missing = {pair: grade for pair, grade in judge.items() if pair not in first}
    corrected = correction(native, judge, found_by(comparison), highest=3)
    return {
        "all_labels": against_ce(comparison, nist),
        "native": against_ce(comparison, native),
        "completed": against_ce(comparison, native | missing),
        "corrected": against_ce(comparison, native | {pair: corrected(pair, grade) for pair, grade in missing.items()}),
    }


def grading_bias(name: str, human: Grades, judge: Grades, highest: int) -> dict:
    """Judge grade minus human grade, by which ranker found the document."""
    group = found_by(compare(name))
    gaps: dict[str, list[float]] = {}
    for pair in judge.keys() & human.keys():
        gaps.setdefault(group(pair), []).append(min(highest, judge[pair]) - human[pair])
    return {key: {"mean": float(np.mean(values)), "pairs": len(values)} for key, values in sorted(gaps.items())}


def completed_ulysses() -> dict:
    comparison = compare("ulysses")
    consultants = flat(judged("ulysses"))
    judge = flat(judge_grades("ulysses", "regulatory"))
    missing = {pair: judge[pair] for pair in unjudged_pool("ulysses") if pair in judge}
    corrected = correction(consultants, judge, found_by(comparison), highest=2)
    capped = {pair: min(2, grade) for pair, grade in missing.items()}
    return {
        "native": against_ce(comparison, consultants),
        "completed": against_ce(comparison, consultants | capped),
        "corrected": against_ce(
            comparison, consultants | {pair: corrected(pair, grade) for pair, grade in missing.items()}
        ),
    }


def main() -> None:
    nist = flat(judged("trecdl"))
    trecdl_judge = {pair: grade for pair, grade in flat(judge_grades("trecdl")).items() if pair in depletion_pool()}
    result = {
        "trecdl_by_depth": {f"first {depth}": depleted_trecdl(depth) for depth in DEPTHS},
        "ulysses": completed_ulysses(),
        "judge_minus_human": {
            "trecdl": grading_bias("trecdl", nist, trecdl_judge, highest=3),
            "ulysses": grading_bias(
                "ulysses", flat(judged("ulysses")), flat(judge_grades("ulysses", "regulatory")), highest=2
            ),
        },
    }
    save("completed_pools", result)
    samples = {f"TREC DL, {depth}": row for depth, row in result["trecdl_by_depth"].items()}
    table(
        "Difference to the CE under each set of labels",
        ["collection", "labels", "DM", "p", "Selection", "p"],
        [
            [name, labels, row["DM"]["gain"], row["DM"]["p"], row["Selection"]["gain"], row["Selection"]["p"]]
            for name, regimes in {**samples, "Ulysses": result["ulysses"]}.items()
            for labels, row in regimes.items()
        ],
    )
    table(
        "Judge grade minus human grade",
        ["collection", "document in the top-10 of", "mean", "pairs"],
        [
            [name, group, row["mean"], row["pairs"]]
            for name, groups in result["judge_minus_human"].items()
            for group, row in groups.items()
        ],
    )


if __name__ == "__main__":
    main()
