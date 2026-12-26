"""How good is each first stage, and does a stronger one change the picture on Regulation-BR?"""

import numpy as np

from reranker_pilot import pipelines
from reranker_pilot.collections import NATIVE, NEAR_DUPLICATES, STUDY_NAMES
from reranker_pilot.metrics import ndcg, recall
from reranker_pilot.paths import EXPLORATION, FIRST_STAGE
from reranker_pilot.reporting import save, table
from reranker_pilot.scores import compare
from reranker_pilot.statistics import verdict
from reranker_pilot.texts import first_stage_run

FIRST_STAGES = {"BM25 + E5": "hybrid", "BM25 + Qwen3-Embedding": "hybrid-qwen3emb", "BM25 + BGE-M3": "hybrid-bgem3"}
PIPELINES = {
    "first stage": pipelines.first_stage,
    "CE": pipelines.cross_encoder,
    "DM": pipelines.decision_model,
    "Sum": pipelines.fusion_sum,
    "Selection": pipelines.selection,
}


def quality(name: str, method: str) -> dict:
    """On the queries of the collection that were re-ranked."""
    comparison, run = compare(name), first_stage_run(name, method)
    rankings = {query: [doc for doc, _ in run[query]] for query in comparison.queries}

    def mean(metric, depth: int) -> float:
        return float(np.mean([metric(docs, comparison.labels[query], depth) for query, docs in rankings.items()]))

    return {"nDCG@10": mean(ndcg, 10), "R@10": mean(recall, 10), "R@30": mean(recall, 30), "R@100": mean(recall, 100)}


def evaluate(first_stage: str, regime) -> dict:
    comparison = compare("regulation", regime=regime, candidates=f"{first_stage}@30")
    ndcg = {title: comparison.ndcg(pipeline) for title, pipeline in PIPELINES.items()}
    return {
        "ndcg": {title: float(values.mean()) for title, values in ndcg.items()},
        "against_ce": {title: verdict(ndcg[title], ndcg["CE"]) for title in ("DM", "Sum", "Selection")},
    }


def main() -> None:
    alone = {
        name: {path.stem: quality(name, path.stem) for path in sorted((FIRST_STAGE / name).glob("*.json"))}
        for name in STUDY_NAMES
    }
    reranked = {
        title: {"native": evaluate(method, NATIVE), "near duplicates": evaluate(method, NEAR_DUPLICATES)}
        for title, method in FIRST_STAGES.items()
    }
    save("first_stages", {"alone": alone, "reranked": reranked}, EXPLORATION)

    table(
        "First stages alone",
        ["collection", "first stage", "nDCG@10", "R@10", "R@30", "R@100"],
        [[name, method, *row.values()] for name, methods in alone.items() for method, row in methods.items()],
    )
    table(
        "nDCG@10 on Regulation-BR (* above the cross-encoder, p < 0.05)",
        ["first stage", "labels", *PIPELINES],
        [
            [
                title,
                labels,
                *(f"{value:.3f}{'*' if x['against_ce'].get(name) == 1 else ''}" for name, value in x["ndcg"].items()),
            ]
            for title, rows in reranked.items()
            for labels, x in rows.items()
        ],
    )


if __name__ == "__main__":
    main()
