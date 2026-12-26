"""Is it worth letting a generative model reorder the first ten passages, and only for the questions in doubt?

A question is in doubt when the decision model did not accept exactly one candidate. The orders of the generative
model were stored by `experiments.cascade`.
"""

import json

import numpy as np

from reranker_pilot import pipelines
from reranker_pilot.collections import least_biased
from reranker_pilot.paths import CASCADES, EXPLORATION
from reranker_pilot.reporting import save, table
from reranker_pilot.scores import DECISION_MODELS, compare
from reranker_pilot.statistics import paired_randomization

COLLECTIONS = ("trecdl", "bsard", "regulation", "normastcu", "ulysses")
FILE_SUFFIX = {"OpenAI": "", "Jev": "-jev"}


def evaluate(name: str, model: str) -> dict:
    stored = json.loads((CASCADES / f"{name}{FILE_SUFFIX[model]}.json").read_text())
    comparison = compare(name, DECISION_MODELS[model], regime=least_biased(name))
    chosen = np.isin(comparison.queries, stored["qids"])
    in_doubt = comparison.accepted()[chosen] != 1

    def ndcg_of(orders: dict[str, list[str]]) -> np.ndarray:
        rankings = comparison.rankings(pipelines.selection) | comparison.condensed(orders)
        return comparison.ndcg_of(rankings)[chosen]

    selection = comparison.ndcg(pipelines.selection)[chosen]
    reordered = ndcg_of(stored["runs"]["sel+gemini"])
    values = {
        "CE": comparison.ndcg(pipelines.cross_encoder)[chosen],
        "selection": selection,
        "selection, then the LLM": reordered,
        "the LLM only in doubt": np.where(in_doubt, reordered, selection),
    }
    if "ce+gemini" in stored["runs"]:
        values["CE, then the LLM"] = ndcg_of(stored["runs"]["ce+gemini"])
    pairs = [
        ("selection, then the LLM", "CE"),
        ("the LLM only in doubt", "selection, then the LLM"),
        ("selection, then the LLM", "CE, then the LLM"),
    ]
    return {
        "ndcg": {title: float(x.mean()) for title, x in values.items()},
        "in_doubt": float(in_doubt.mean()),
        "p": {f"{a} - {b}": paired_randomization(values[a], values[b]) for a, b in pairs if b in values},
    }


def main() -> None:
    result = {model: {name: evaluate(name, model) for name in COLLECTIONS} for model in DECISION_MODELS}
    save("adding_an_llm", result, EXPLORATION)

    titles = list(result["OpenAI"]["trecdl"]["ndcg"])
    table(
        "nDCG@10",
        ["selector", "collection", *titles, "in doubt"],
        [
            [model, name, *(x["ndcg"].get(title, "") for title in titles), f"{x['in_doubt']:.0%}"]
            for model, rows in result.items()
            for name, x in rows.items()
        ],
    )


if __name__ == "__main__":
    main()
