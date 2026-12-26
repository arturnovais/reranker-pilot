"""Can the decision model grade relevance and leave only the uncertain pairs to the LLM judge?

Checked against the published labels of JurisTCU, the auditors of NormasTCU, and the grades that the judge gave on
Regulation-BR, where the ranking of the systems is also compared.
"""

import numpy as np
from scipy.stats import kendalltau

from reranker_pilot.judges import Pair, Rankings, flat, judge_grades, regulation_systems, validated_sample
from reranker_pilot.labels import grades, read_jsonl
from reranker_pilot.metrics import ndcg, quadratic_kappa
from reranker_pilot.paths import DERIVED, EXPLORATION, LABELS
from reranker_pilot.reporting import save, table
from reranker_pilot.scores import DECISION_MODELS, OPENAI, load_scores

# Scores strictly between the two limits go to the judge; the decision model decides the others.
LIMITS = {
    "judge only": (-1, 2),
    "0.05 to 0.95": (0.05, 0.95),
    "0.1 to 0.9": (0.1, 0.9),
    "0.2 to 0.8": (0.2, 0.8),
    "0.3 to 0.7": (0.3, 0.7),
    "decision model only": (0.5, 0.5),
}


def sent_to_judge(score: np.ndarray, limits: tuple[float, float]) -> np.ndarray:
    low, high = limits
    return (score > low) & (score < high)


def agreement(reference: np.ndarray, score: np.ndarray, judge: np.ndarray) -> dict[str, dict]:
    result = {}
    for title, limits in LIMITS.items():
        uncertain = sent_to_judge(score, limits)
        relevant = np.where(uncertain, judge, score >= 0.5)
        result[title] = {
            "sent_to_judge": float(uncertain.mean()),
            "same_verdict": float(np.mean(relevant == reference)),
            "kappa": quadratic_kappa(reference, relevant),
        }
    return result


def on_juristcu() -> dict:
    published, judge = flat(grades("juristcu", "validated")), flat(judge_grades("juristcu", "case_law"))
    scores = load_scores("juristcu", OPENAI)
    pairs = [(query, doc) for query, doc in validated_sample() if doc in scores[query].r]
    return agreement(
        np.array([published[pair] >= 2 for pair in pairs]),
        np.array([scores[query].r[doc] for query, doc in pairs]),
        np.array([judge[pair] >= 2 for pair in pairs]),
    )


def on_normastcu() -> dict:
    given: dict[Pair, list[int]] = {}
    for row in read_jsonl(LABELS / "normastcu/auditors.jsonl"):
        given.setdefault((row["qid"], row["docid"]), []).append(row["rel"])
    judge = flat(judge_grades("normastcu", "regulatory"))
    probabilities = {
        (row["qid"], row["docid"]): row["p"] for row in read_jsonl(DERIVED / "normastcu_judged_pairs.jsonl")
    }
    return agreement(
        np.array([np.mean(given[pair]) >= 0.5 for pair in probabilities]),
        np.array(list(probabilities.values())),
        np.array([judge[pair] >= 1 for pair in probabilities]),
    )


def mean_ndcg(systems: dict[str, Rankings], labels: dict) -> list[float]:
    return [
        np.mean([ndcg(rankings[query], labels[query]) for query in sorted(rankings)]) for rankings in systems.values()
    ]


def on_regulation(system: str, systems: dict[str, Rankings]) -> dict:
    """Against the judge itself. A pair that the decision model decides gets grade 3 or 0."""
    completed, gold = grades("regulation", "qrels_adj"), grades("regulation")
    scores = {
        (query, doc): r
        for query, given in load_scores("regulation", system).items()
        for doc, r in given.r.items()
        if doc in completed[query] and doc not in gold[query]
    }
    score = np.array(list(scores.values()))
    judge = np.array([completed[query][doc] >= 2 for query, doc in scores])
    result = agreement(judge, score, judge)
    reference = mean_ndcg(systems, completed)
    for title, limits in LIMITS.items():
        labels = {query: dict(docs) for query, docs in completed.items()}
        for (query, doc), decided in zip(scores, ~sent_to_judge(score, limits)):
            if decided:
                labels[query][doc] = 3 if scores[query, doc] >= 0.5 else 0
        result[title]["kendall_tau_of_systems"] = float(kendalltau(reference, mean_ndcg(systems, labels)).statistic)
    return result


def main() -> None:
    systems = regulation_systems()
    result = {
        "JurisTCU, published labels": on_juristcu(),
        "NormasTCU, mean of the auditors": on_normastcu(),
        **{
            f"Regulation-BR, judge, {model}": on_regulation(system, systems)
            for model, system in DECISION_MODELS.items()
        },
    }
    save("decision_model_as_judge", result, EXPLORATION)

    table(
        "Same verdict as the reference (share of the pairs sent to the judge), by scores sent to the judge",
        ["reference", *LIMITS],
        [
            [title, *(f"{row['same_verdict']:.3f} ({row['sent_to_judge']:.0%})" for row in rows.values())]
            for title, rows in result.items()
        ],
    )
    table(
        f"Kendall's tau of the order of {len(systems)} systems on Regulation-BR",
        ["model", *LIMITS],
        [
            [model, *(row["kendall_tau_of_systems"] for row in result[f"Regulation-BR, judge, {model}"].values())]
            for model in DECISION_MODELS
        ],
    )


if __name__ == "__main__":
    main()
