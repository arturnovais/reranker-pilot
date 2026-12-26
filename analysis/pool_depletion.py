"""RQ4: what a shallow pool of judged documents does to the comparison, on collections whose relevance is known."""

from collections.abc import Callable

import numpy as np

from reranker_pilot import pipelines
from reranker_pilot.collections import label
from reranker_pilot.labels import judged
from reranker_pilot.metrics import bpref, ndcg
from reranker_pilot.reporting import save, table
from reranker_pilot.scores import CROSS_ENCODER, Comparison, compare, load_scores

DEPTHS = (3, 5, 10, 15)
POOL_SIZE = 10
COMPARED = {"DM": pipelines.decision_model, "Selection": pipelines.selection}

Pools = dict[str, set[str]]


def differences(comparison: Comparison, score: Callable[[list[str], str], float | None]) -> dict[str, float]:
    """Mean score minus that of the cross-encoder, over the queries that can be scored."""

    def mean(pipeline: pipelines.Pipeline) -> float:
        values = [score(ranking, query) for query, ranking in comparison.rankings(pipeline).items()]
        return float(np.mean([value for value in values if value is not None]))

    baseline = mean(pipelines.cross_encoder)
    return {name: mean(pipeline) - baseline for name, pipeline in COMPARED.items()}


def with_labels_from(comparison: Comparison, pools: Pools) -> dict:
    """The comparison when only the documents of the pools were judged."""
    kept = {
        query: {doc: grade for doc, grade in comparison.labels[query].items() if doc in pools[query]}
        for query in comparison.queries
    }

    def judged_only(ranking: list[str], query: str) -> float | None:
        return ndcg([doc for doc in ranking if doc in pools[query]], kept[query]) if kept[query] else None

    return {
        "native": differences(comparison, lambda ranking, query: ndcg(ranking, kept[query])),
        "judged_only": differences(comparison, judged_only),
    }


def with_all_labels(comparison: Comparison) -> dict[str, float]:
    return differences(comparison, lambda ranking, query: ndcg(ranking, comparison.labels[query]))


def with_bpref(comparison: Comparison, graded: dict[str, dict[str, int]]) -> dict[str, float]:
    return differences(comparison, lambda ranking, query: bpref(ranking, graded[query]))


def by_depth(name: str) -> dict:
    """Keep the judgements of the top of the first stage, as a shallow lexical pool would."""
    comparison, graded = compare(name), judged(name)
    result = {"all_labels": with_all_labels(comparison), "all_labels_bpref": with_bpref(comparison, graded)}
    top_10 = [
        (query, docs[:10])
        for pipeline in (pipelines.cross_encoder, pipelines.decision_model)
        for query, docs in comparison.rankings(pipeline).items()
    ]
    for depth in DEPTHS:
        pools = {
            query: {doc for doc in candidates.docs[:depth] if doc in graded[query]}
            for query, candidates in comparison.candidates.items()
        }
        result[f"first {depth}"] = {
            "judged_share_of_top_10": float(
                np.mean([np.mean([doc in pools[q] for doc in docs]) for q, docs in top_10])
            ),
            **with_labels_from(comparison, pools),
            "bpref": with_bpref(
                comparison, {query: {doc: graded[query][doc] for doc in pool} for query, pool in pools.items()}
            ),
        }
    return result


def interleaved(first: list[str], second: list[str], size: int) -> set[str]:
    merged = dict.fromkeys(doc for pair in zip(first, second) for doc in pair)
    return set(list(merged)[:size])


def by_source(name: str, rng: np.random.Generator) -> dict:
    """Build pools of the same size from different systems. Pooled documents without a grade count as irrelevant."""
    comparison = compare(name)
    ce = comparison.rankings(pipelines.cross_encoder)
    dm = comparison.rankings(pipelines.decision_model)
    in_file_order = [query for query in load_scores(name, CROSS_ENCODER) if query in comparison.candidates]
    docs = {query: list(candidates.docs) for query, candidates in comparison.candidates.items()}
    sources = {
        "first stage": {query: set(docs[query][:POOL_SIZE]) for query in docs},
        "CE": {query: set(ce[query][:POOL_SIZE]) for query in docs},
        "DM": {query: set(dm[query][:POOL_SIZE]) for query in docs},
        "CE and DM": {query: interleaved(ce[query], dm[query], POOL_SIZE) for query in docs},
        "random": {query: set(rng.choice(docs[query], POOL_SIZE, replace=False).tolist()) for query in in_file_order},
    }
    return {
        "all_labels": with_all_labels(comparison),
        **{source: with_labels_from(comparison, pools) for source, pools in sources.items()},
    }


def main() -> None:
    rng = np.random.default_rng(0)
    depth = by_depth("trecdl")
    source = {name: by_source(name, rng) for name in ("trecdl", "trec-covid", "nfcorpus")}
    save("pool_depletion", {"trecdl_by_depth": depth, "by_source": source})
    truth = depth["all_labels"]
    table(
        "TREC DL with the judgements of the first documents of the first stage (difference to the CE)",
        ["pool", "judged top-10", "DM, native", "DM, judged only", "Selection, native", "Selection, judged only"],
        [["all judgements", "", truth["DM"], "", truth["Selection"], ""]]
        + [
            [
                pool,
                f"{row['judged_share_of_top_10']:.0%}",
                row["native"]["DM"],
                row["judged_only"]["DM"],
                row["native"]["Selection"],
                row["judged_only"]["Selection"],
            ]
            for pool, row in depth.items()
            if pool.startswith("first")
        ],
    )
    table(
        "DM minus CE when a pool of 10 documents comes from different systems",
        ["collection", "pool from", "all judgements", "native", "judged only"],
        [
            [label(name), pool, rows["all_labels"]["DM"], row["native"]["DM"], row["judged_only"]["DM"]]
            for name, rows in source.items()
            for pool, row in rows.items()
            if pool != "all_labels"
        ],
    )


if __name__ == "__main__":
    main()
