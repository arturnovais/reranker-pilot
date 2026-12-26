"""Does a longer candidate list help, and is it enough to search deeper only when the decision model accepts nothing?

The pointwise scores do not depend on the length of the list, so the lists of 100 candidates give every shorter depth.
"""

import numpy as np

from reranker_pilot import pipelines
from reranker_pilot.collections import COLLECTIONS, NATIVE, NEAR_DUPLICATES
from reranker_pilot.metrics import recall
from reranker_pilot.paths import EXPLORATION
from reranker_pilot.pipelines import Candidates
from reranker_pilot.reporting import save, table
from reranker_pilot.scores import JEV, OPENAI, compare, load_scores
from reranker_pilot.statistics import paired_randomization

DEPTHS = (10, 20, 30, 50, 100)
SETTINGS = {"bsard": (OPENAI, NATIVE), "trecdl": (OPENAI, NATIVE), "regulation": (JEV, NEAR_DUPLICATES)}
PIPELINES = {
    "CE": pipelines.cross_encoder,
    "DM": pipelines.decision_model,
    "Sum": pipelines.fusion_sum,
    "Selection": pipelines.selection,
}
LISTWISE = "dm-list-jev-en"


def first(query: Candidates, depth: int) -> Candidates:
    return Candidates(query.docs[:depth], query.c, query.p, query.r)


def at_depth(query: Candidates, name: str, depth: int) -> list[str]:
    return PIPELINES[name](first(query, depth))


def by_depth(name: str) -> dict:
    selector, regime = SETTINGS[name]
    comparison = compare(name, selector, regime=regime, candidates=f"{COLLECTIONS[name].first_stage}@100")
    usual = COLLECTIONS[name].depth
    ndcg = {
        depth: {title: comparison.ndcg(at_depth, name=title, depth=depth) for title in PIPELINES} for depth in DEPTHS
    }
    queries = comparison.candidates.items()
    accepted = {
        depth: np.array([len(pipelines.accepted(first(query, depth))) for _, query in queries])
        for depth in (usual, 100)
    }
    nothing_accepted = accepted[usual] == 0
    adaptive = np.where(nothing_accepted, ndcg[100]["Selection"], ndcg[usual]["Selection"])
    return {
        "queries": len(comparison),
        "depths": {
            depth: {
                "recall": float(np.mean([recall(query.docs, comparison.labels[q], depth) for q, query in queries])),
                "ndcg": {title: float(values.mean()) for title, values in ndcg[depth].items()},
            }
            for depth in DEPTHS
        },
        "p_100_against_usual": {
            title: paired_randomization(ndcg[100][title], ndcg[usual][title]) for title in PIPELINES
        },
        "deeper_when_nothing_accepted": {
            "from": usual,
            "searched_deeper": float(nothing_accepted.mean()),
            "ndcg": float(adaptive.mean()),
            "p_against_usual_depth": paired_randomization(adaptive, ndcg[usual]["Selection"]),
            "p_against_100": paired_randomization(adaptive, ndcg[100]["Selection"]),
            "sent_to_ce": float(np.where(nothing_accepted, accepted[100], accepted[usual]).mean()),
        },
    }


def listwise_by_depth() -> dict:
    """Jev on Regulation-BR, all candidates in one call against one call per candidate."""
    comparison = compare("regulation", JEV, candidates="hybrid@100")
    result = {}
    for depth in (10, 20, 30):
        scores = load_scores("regulation", LISTWISE, f"hybrid@{depth}")
        listwise = {
            query: pipelines.order(candidates.docs[:depth], scores[query].p)
            for query, candidates in comparison.candidates.items()
        }
        pointwise = {
            query: pipelines.order(candidates.docs[:depth], candidates.p)
            for query, candidates in comparison.candidates.items()
        }
        result[depth] = {
            "listwise": float(comparison.ndcg_of(listwise).mean()),
            "pointwise": float(comparison.ndcg_of(pointwise).mean()),
        }
    return result


def main() -> None:
    result = {"collections": {name: by_depth(name) for name in SETTINGS}, "listwise_on_regulation": listwise_by_depth()}
    save("deeper_candidates", result, EXPLORATION)

    table(
        "nDCG@10 by number of candidates",
        ["collection", "candidates", "recall", *PIPELINES],
        [
            [COLLECTIONS[name].label, depth, x["recall"], *x["ndcg"].values()]
            for name, row in result["collections"].items()
            for depth, x in row["depths"].items()
        ],
    )
    table(
        "Selection over 100 candidates only when nothing is accepted",
        ["collection", "from", "searched deeper", "nDCG@10"],
        [
            [COLLECTIONS[name].label, x["from"], f"{x['searched_deeper']:.0%}", x["ndcg"]]
            for name, x in ((name, row["deeper_when_nothing_accepted"]) for name, row in result["collections"].items())
        ],
    )


if __name__ == "__main__":
    main()
