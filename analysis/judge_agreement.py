"""Setup: agreement of the LLM judge with human labels, and of the auditors and a second judge."""

import numpy as np
from scipy.stats import spearmanr

from reranker_pilot.collections import label
from reranker_pilot.judges import (
    GPT,
    Pair,
    calibration_pairs,
    compared_top_1,
    depletion_pool,
    flat,
    judge_grades,
    kappa_by_scale,
    second_judge_pairs,
    validated_sample,
)
from reranker_pilot.labels import grades, judged, read_jsonl
from reranker_pilot.metrics import quadratic_kappa
from reranker_pilot.paths import LABELS
from reranker_pilot.reporting import save, table


def rounded_mean(values) -> int:
    return int(np.floor(np.mean(list(values)) + 0.5))


def on_the_same_scale(judge: np.ndarray, human: np.ndarray) -> dict:
    return {
        "pairs": len(judge),
        "kappa": quadratic_kappa(human, judge),
        "kappa_relevant_or_not": quadratic_kappa(human >= 2, judge >= 2),
        "same_grade": float((judge == human).mean()),
        "same_side_of_grade_2": float(((judge >= 2) == (human >= 2)).mean()),
        "spearman": float(spearmanr(judge, human).statistic),
    }


def juristcu() -> dict:
    human, judge = flat(grades("juristcu", "validated")), flat(judge_grades("juristcu", "case_law"))
    sample = validated_sample()
    return on_the_same_scale(np.array([judge[pair] for pair in sample]), np.array([human[pair] for pair in sample]))


def trecdl() -> dict:
    human, judge = flat(judged("trecdl")), flat(judge_grades("trecdl"))
    pairs = sorted(depletion_pool() & human.keys() & judge.keys())
    return on_the_same_scale(np.array([judge[pair] for pair in pairs]), np.array([human[pair] for pair in pairs]))


def three_grades(name: str) -> dict:
    pairs = calibration_pairs(name) & flat(judge_grades(name, "regulatory")).keys()
    kappas = kappa_by_scale(name)
    best = max(kappas, key=kappas.get)
    return {"pairs": len(pairs), "scale": best, "kappa": kappas[best], "kappa_by_scale": kappas}


def auditors() -> dict:
    """NormasTCU has up to four auditors per pair: each one against the others, and the judge against all."""
    given: dict[Pair, dict[str, int]] = {}
    for row in read_jsonl(LABELS / "normastcu/auditors.jsonl"):
        given.setdefault((row["qid"], row["docid"]), {})[row["auditor"]] = row["rel"]
    judge = {pair: min(2, grade) for pair, grade in flat(judge_grades("normastcu", "regulatory")).items()}
    graded = [pair for pair in given if pair in judge]
    people = {}
    for auditor in sorted({name for marks in given.values() for name in marks}):
        shared = [marks for marks in given.values() if auditor in marks and len(marks) > 1]
        others = [rounded_mean(mark for name, mark in marks.items() if name != auditor) for marks in shared]
        own = [pair for pair in graded if auditor in given[pair]]
        people[auditor] = {
            "pairs": len(shared),
            "kappa_with_the_others": quadratic_kappa([marks[auditor] for marks in shared], others),
            "kappa_with_the_judge": quadratic_kappa([given[pair][auditor] for pair in own], [judge[p] for p in own]),
        }
    consensus = [rounded_mean(given[pair].values()) for pair in graded]
    return {
        "pairs": len(graded),
        "judge_with_all": quadratic_kappa(consensus, [judge[pair] for pair in graded]),
        "same_grade": float(np.mean([judge[pair] == grade for pair, grade in zip(graded, consensus)])),
        "judge_minus_auditors": float(np.mean([judge[pair] - np.mean(list(given[pair].values())) for pair in graded])),
        "auditors": people,
    }


def two_judges() -> dict:
    """The first passage of each system on Regulation-BR, graded by judges of two vendors."""
    gemini = flat(judge_grades("regulation", "regulatory"))
    gpt = flat(judge_grades("regulation", "regulatory", GPT))
    pairs = sorted(second_judge_pairs())
    first = np.array([gemini[pair] >= 2 for pair in pairs])
    second = np.array([gpt[pair] >= 2 for pair in pairs])
    gold = flat(grades("regulation"))
    correct = np.array([pair in gold for pair in pairs])
    systems = {}
    for name, rankings in compared_top_1().items():
        top = [(query, docs[0]) for query, docs in rankings.items()]
        systems[name] = {
            "original_labels": float(np.mean([pair in gold for pair in top])),
            "gemini": float(np.mean([gemini[pair] >= 2 for pair in top])),
            "gpt": float(np.mean([gpt[pair] >= 2 for pair in top])),
            "both": float(np.mean([gemini[pair] >= 2 and gpt[pair] >= 2 for pair in top])),
        }
    return {
        "pairs": len(pairs),
        "same_verdict": float((first == second).mean()),
        "kappa": quadratic_kappa(first, second),
        "relevant": {"gemini": float(first.mean()), "gpt": float(second.mean())},
        "original_passage_confirmed": {
            "pairs": int(correct.sum()),
            "gemini": float(first[correct].mean()),
            "gpt": float(second[correct].mean()),
        },
        "precision_at_1": systems,
    }


def main() -> None:
    result = {
        "juristcu": juristcu(),
        "trecdl": trecdl(),
        "ulysses": three_grades("ulysses"),
        "normastcu": three_grades("normastcu"),
        "normastcu_auditors": auditors(),
        "second_judge": two_judges(),
    }
    save("judge_agreement", result)
    people = result["normastcu_auditors"]["auditors"]
    table(
        "Agreement of the LLM judge",
        ["with", "kappa", "pairs"],
        [
            [f"{label('juristcu')} labels, relevant or not", result["juristcu"]["kappa_relevant_or_not"], 300],
            [f"{label('trecdl')} assessors", result["trecdl"]["kappa"], result["trecdl"]["pairs"]],
            [f"{label('ulysses')} consultants", result["ulysses"]["kappa"], result["ulysses"]["pairs"]],
            [
                f"{label('normastcu')} auditors",
                result["normastcu_auditors"]["judge_with_all"],
                result["normastcu_auditors"]["pairs"],
            ],
            ["second judge, relevant or not", result["second_judge"]["kappa"], result["second_judge"]["pairs"]],
        ],
    )
    table(
        "Each auditor of NormasTCU",
        ["auditor", "kappa with the other auditors", "kappa with the judge", "pairs"],
        [
            [name, row["kappa_with_the_others"], row["kappa_with_the_judge"], row["pairs"]]
            for name, row in people.items()
        ],
    )


if __name__ == "__main__":
    main()
