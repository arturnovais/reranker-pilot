"""Do the rankers fail on hard negatives or on long passages?

The training triplets of the two regulatory corpora come with a synthetic negative per question: a paraphrase of the
correct passage without the answer. It is only wrong for its own question, so each question is compared with its own
negative. The cross-encoder reads at most 1,024 tokens, so quality is also grouped by the length of the correct
passage.
"""

import json

import numpy as np

from reranker_pilot.labels import grades
from reranker_pilot.metrics import ndcg
from reranker_pilot.paths import DERIVED, EXPLORATION
from reranker_pilot.reporting import save, table
from reranker_pilot.scores import CROSS_ENCODER, JEV, OPENAI, is_scored, load_scores, stored_ranking
from reranker_pilot.statistics import bootstrap_interval

SYSTEMS = {
    "OpenAI": OPENAI,
    "OpenAI, whole list in one call": "dm-list-luna-en",
    "Jev": JEV,
    "Jev, whole list in one call": "dm-list-jev-en",
}
LENGTHS = {"up to 511 tokens": (0, 512), "512 to 1,023": (512, 1024), "1,024 or more": (1024, 10**6)}


def against_own_negative(name: str, system: str) -> dict:
    """Both among the candidates of the question; ties count one half, since the APIs round their probabilities."""
    gold = grades(name)
    own_negatives = json.loads((DERIVED / f"own_negatives/{name}-hard.json").read_text())
    correct, negative = [], []
    for query, scores in load_scores(f"{name}-hard", system).items():
        gold_scores = [p for doc, p in scores.p.items() if gold[query].get(doc)]
        negative_scores = [p for doc, p in scores.p.items() if doc in own_negatives.get(query, ())]
        if gold_scores and negative_scores:
            correct.append(max(gold_scores))
            negative.append(max(negative_scores))
    correct, negative = np.array(correct), np.array(negative)
    return {
        "questions": len(correct),
        "correct_above": float(np.mean((correct > negative) + 0.5 * (correct == negative))),
        "ties": int((correct == negative).sum()),
        "mean_correct": float(correct.mean()),
        "mean_negative": float(negative.mean()),
    }


def by_length(system: str) -> dict:
    gold = grades("regulation")
    tokens = json.loads((DERIVED / "passage_tokens/regulation.json").read_text())
    rankings = stored_ranking("regulation", system)
    queries = sorted(rankings.keys() & gold.keys())
    lengths = np.array([max(tokens[doc] for doc in gold[query]) for query in queries])
    values = np.array([ndcg(rankings[query], gold[query]) for query in queries])
    result = {}
    for title, (low, high) in LENGTHS.items():
        group = values[(lengths >= low) & (lengths < high)]
        result[title] = {"questions": len(group), "ndcg": float(group.mean()), "interval": bootstrap_interval(group)}
    return result


def main() -> None:
    negatives = {
        name: {
            title: against_own_negative(name, system)
            for title, system in SYSTEMS.items()
            if is_scored(f"{name}-hard", system)
        }
        for name in ("regulation", "aneel")
    }
    lengths = {
        title: by_length(system) for title, system in {"CE": CROSS_ENCODER, "OpenAI": OPENAI, "Jev": JEV}.items()
    }
    save("hard_cases", {"own_negative": negatives, "length_of_correct_passage": lengths}, EXPLORATION)

    table(
        "How often the correct passage scores above the synthetic negative of its question",
        ["collection", "model", "questions", "correct above", "mean p, correct", "mean p, negative"],
        [
            [name, title, x["questions"], x["correct_above"], x["mean_correct"], x["mean_negative"]]
            for name, rows in negatives.items()
            for title, x in rows.items()
        ],
    )
    table(
        "nDCG@10 on Regulation-BR by length of the correct passage",
        ["system", *LENGTHS],
        [[title, *(x["ndcg"] for x in rows.values())] for title, rows in lengths.items()],
    )


if __name__ == "__main__":
    main()
