"""Method: does it matter that the number of accepted candidates adapts to each query?"""

import numpy as np

from reranker_pilot.collections import NATIVE, NEAR_DUPLICATES, STUDY_NAMES, label
from reranker_pilot.pipelines import cascade
from reranker_pilot.reporting import save, table
from reranker_pilot.scores import Comparison, compare
from reranker_pilot.statistics import paired_randomization

SHUFFLES = 20


def ndcg_with_counts(comparison: Comparison, counts: np.ndarray) -> np.ndarray:
    """The cross-encoder orders the given number of candidates per query, taken from the top of the decision model."""
    pairs = zip(comparison.candidates.items(), counts)
    return comparison.ndcg_of({query: cascade(candidates, count) for (query, candidates), count in pairs})


def main() -> None:
    rng = np.random.default_rng(0)
    result = {}
    for name in STUDY_NAMES:
        comparison = compare(name, regime=NEAR_DUPLICATES if name == "regulation" else NATIVE)
        counts = comparison.accepted()
        own = ndcg_with_counts(comparison, counts)
        shuffled = np.mean([ndcg_with_counts(comparison, rng.permutation(counts)) for _ in range(SHUFFLES)], axis=0)
        result[name] = {
            "own_counts": float(own.mean()),
            "shuffled_counts": float(shuffled.mean()),
            "p": paired_randomization(own, shuffled),
        }
    lower = [name for name, row in result.items() if row["p"] < 0.05 and row["shuffled_counts"] < row["own_counts"]]
    save("accept_counts", {"per_collection": result, "significantly_lower": lower})
    table(
        "nDCG@10 with each query's own accept count and with the counts shuffled across queries",
        ["collection", "own", "shuffled", "p"],
        [[label(name), row["own_counts"], row["shuffled_counts"], row["p"]] for name, row in result.items()],
    )
    print(f"\nShuffling significantly lowers nDCG@10 on {len(lower)} of {len(result)} collections")


if __name__ == "__main__":
    main()
