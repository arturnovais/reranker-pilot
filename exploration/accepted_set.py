"""What does a selector accept? Precision and size of the accepted set, and who ranks best as the set grows."""

import numpy as np

from reranker_pilot import pipelines
from reranker_pilot.collections import STUDY_NAMES
from reranker_pilot.labels import grades, judged
from reranker_pilot.paths import EXPLORATION
from reranker_pilot.pipelines import THRESHOLD
from reranker_pilot.reporting import save, table
from reranker_pilot.scores import SELECTORS, compare, is_scored, load_scores

FULLY_JUDGED = ("trecdl", "normastcu", "ulysses")
LABELS = {
    "regulation": grades("regulation", "qrels_dup"),
    "trecdl": judged("trecdl"),
    "bsard": grades("bsard"),
    "normastcu": judged("normastcu"),
    "ulysses": judged("ulysses"),
}
RELEVANT_GRADE = {"regulation": 1, "trecdl": 2, "bsard": 1, "normastcu": 1, "ulysses": 2}
SIZES = {"0": (0, 0), "1-2": (1, 2), "3-9": (3, 9), "10 or more": (10, 10**6)}
PIPELINES = {
    "CE": pipelines.cross_encoder,
    "DM": pipelines.decision_model,
    "Selection": pipelines.selection,
}


def relevance(name: str, query: str, doc: str) -> bool | None:
    """None for an unjudged pair of the collections whose assessors also published the irrelevant ones."""
    grades_of_query = LABELS[name].get(query, {})
    if name in FULLY_JUDGED and doc not in grades_of_query:
        return None
    return grades_of_query.get(doc, 0) >= RELEVANT_GRADE[name]


def accepted_by(name: str, system: str) -> dict:
    scores = load_scores(name, system)
    accepted = [(query, doc) for query, given in scores.items() for doc, p in given.p.items() if p >= THRESHOLD]
    known = [relevant for pair in accepted if (relevant := relevance(name, *pair)) is not None]
    return {
        "precision": float(np.mean(known)),
        "per_query": len(accepted) / len(scores),
        "judged": len(known) / len(accepted),
    }


def by_size() -> dict:
    """Mean nDCG@10 over the queries of the 13 collections, grouped by how many candidates OpenAI accepts."""
    comparisons = [compare(name) for name in STUDY_NAMES]
    sizes = np.concatenate([comparison.accepted() for comparison in comparisons])
    ndcg = {
        title: np.concatenate([comparison.ndcg(pipeline) for comparison in comparisons])
        for title, pipeline in PIPELINES.items()
    }
    result = {}
    for title, (low, high) in SIZES.items():
        group = (sizes >= low) & (sizes <= high)
        result[title] = {
            "queries": int(group.sum()),
            "share": float(group.mean()),
            **{pipeline: float(values[group].mean()) for pipeline, values in ndcg.items()},
        }
    return result


def main() -> None:
    accepted = {
        selector: {name: accepted_by(name, system) for name in LABELS if is_scored(name, system)}
        for selector, system in SELECTORS.items()
        if "generic" not in selector
    }
    sizes = by_size()
    save("accepted_set", {"accepted": accepted, "by_size": sizes}, EXPLORATION)

    table(
        "Precision of the accepted set, and passages accepted per query",
        ["selector", *LABELS],
        [
            [
                selector,
                *(
                    f"{rows[name]['precision']:.2f}, {rows[name]['per_query']:.1f}" if name in rows else ""
                    for name in LABELS
                ),
            ]
            for selector, rows in accepted.items()
        ],
    )
    table(
        "nDCG@10 by number of accepted candidates",
        ["accepted", "queries", "share", *PIPELINES],
        [[title, *row.values()] for title, row in sizes.items()],
    )


if __name__ == "__main__":
    main()
