"""What the Portuguese stemmer and stop words of BM25 cost in recall on the six English collections of Tests 6 and 7."""

import numpy as np

from experiments.first_stage import bm25
from reranker_pilot.collections import COLLECTIONS, in_test
from reranker_pilot.labels import grades
from reranker_pilot.metrics import recall
from reranker_pilot.paths import DERIVED
from reranker_pilot.reporting import save, table

LANGUAGES = ("portuguese", "english")


def mean_recall(name: str, language: str) -> float:
    """Recall@30 over every labelled query, not only those that were re-ranked."""
    labels, run = grades(name), bm25(name, language)
    return float(np.mean([recall([doc for doc, _ in run[query]], labels[query], k=30) for query in labels]))


def main() -> None:
    result = {name: {language: mean_recall(name, language) for language in LANGUAGES} for name in in_test(6, 7)}
    save("bm25_language", result, DERIVED)
    table(
        "Recall@30 of BM25 by language of the stemmer and the stop words",
        ["collection", *LANGUAGES],
        [[COLLECTIONS[name].label, *row.values()] for name, row in result.items()],
    )


if __name__ == "__main__":
    main()
