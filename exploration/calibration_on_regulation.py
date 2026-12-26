"""How calibrated do the models look on Regulation-BR, and can they tell that no candidate has the answer?

The original labels mark one correct passage per question, so every other relevant passage counts as an error. The
completed labels keep the graded candidates only. The third sample adds the synthetic hard negatives of the training
triplets.
"""

import numpy as np

from reranker_pilot.labels import grades
from reranker_pilot.metrics import auroc, calibration_error
from reranker_pilot.paths import EXPLORATION
from reranker_pilot.reporting import save, table
from reranker_pilot.scores import CROSS_ENCODER, HOSTED, JEV, OPENAI, is_scored, load_scores

MODELS = {"OpenAI": OPENAI, "Jev": JEV, "CE": CROSS_ENCODER, "hosted": HOSTED}
SAMPLES = {
    "original labels": ("regulation", grades("regulation"), 1, False),
    "completed labels": ("regulation", grades("regulation", "qrels_adj"), 2, True),
    "original labels, with hard negatives": ("regulation-hard", grades("regulation"), 1, False),
}


def quality(name: str, labels: dict, relevant_grade: int, graded_only: bool, system: str) -> dict:
    by_query = []
    for query, scores in load_scores(name, system).items():
        rows = [
            (p, labels[query].get(doc, 0) >= relevant_grade)
            for doc, p in scores.p.items()
            if doc in labels[query] or not graded_only
        ]
        if rows:
            by_query.append(np.array(rows, float))
    p, relevant = np.concatenate(by_query).T
    answerable = [rows[:, 1].any() for rows in by_query]
    return {
        "pairs": len(p),
        "calibration_error": calibration_error(p, relevant),
        "brier": float(np.mean((p - relevant) ** 2)),
        "auroc": auroc(p, relevant),
        "mean_p_relevant": float(p[relevant == 1].mean()),
        "mean_p_other": float(p[relevant == 0].mean()),
        "answerable": float(np.mean(answerable)),
        "auroc_of_highest_p_for_answerable": auroc([rows[:, 0].max() for rows in by_query], answerable),
    }


def main() -> None:
    result = {
        sample: {model: quality(name, *rest, system) for model, system in MODELS.items() if is_scored(name, system)}
        for sample, (name, *rest) in SAMPLES.items()
    }
    save("calibration_on_regulation", result, EXPLORATION)

    table(
        "Calibration on Regulation-BR",
        ["labels", "model", "pairs", "ECE", "AUROC", "AUROC, answer among the candidates"],
        [
            [sample, model, x["pairs"], x["calibration_error"], x["auroc"], x["auroc_of_highest_p_for_answerable"]]
            for sample, models in result.items()
            for model, x in models.items()
        ],
    )


if __name__ == "__main__":
    main()
