"""Table 1: size, labels and candidates of the study collections."""

import json

import numpy as np

from reranker_pilot.collections import COLLECTIONS, STUDY
from reranker_pilot.labels import grades
from reranker_pilot.paths import DERIVED
from reranker_pilot.reporting import save, table
from reranker_pilot.scores import CROSS_ENCODER, load_scores


def describe(name: str, passages: int) -> dict:
    collection, labels = COLLECTIONS[name], grades(name)
    queries = load_scores(name, CROSS_ENCODER)
    lowest_relevant = 2 if name.startswith("trecdl") else 1
    # One query of Quati has no relevant document and no labels: it counts as zero.
    relevant = [sum(grade >= lowest_relevant for grade in labels.get(query, {}).values()) for query in queries]
    return {
        "language": collection.language,
        "queries": len(queries),
        "passages": passages,
        "relevant_per_query": float(np.mean(relevant)),
        "first_stage": collection.first_stage,
        "candidates_per_query": float(np.mean([len(scores.p) for scores in queries.values()])),
    }


def main() -> None:
    passages = json.loads((DERIVED / "passages_per_collection.json").read_text())
    result = {collection.name: describe(collection.name, passages[collection.name]) for collection in STUDY}
    save("collections_table", result)
    table(
        "Table 1: study collections",
        ["collection", "language", "queries", "passages", "relevant per query", "first stage", "candidates"],
        [
            [
                COLLECTIONS[name].label,
                row["language"],
                row["queries"],
                f"{row['passages']:,}",
                f"{row['relevant_per_query']:.1f}",
                row["first_stage"],
                f"{row['candidates_per_query']:.0f}",
            ]
            for name, row in result.items()
        ],
    )


if __name__ == "__main__":
    main()
