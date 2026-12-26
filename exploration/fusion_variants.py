"""Do other fusions do better: reciprocal ranks, plain sum of ranks, or the cross-encoder with the hosted re-ranker?"""

import numpy as np

from reranker_pilot import pipelines
from reranker_pilot.collections import COLLECTIONS, STUDY_NAMES
from reranker_pilot.paths import EXPLORATION
from reranker_pilot.reporting import save, table
from reranker_pilot.scores import HOSTED, SELECTORS, compare, is_scored
from reranker_pilot.statistics import paired_randomization, verdict


def reciprocal_ranks(name: str) -> dict:
    comparison = compare(name)
    fused, alone, selection = (
        comparison.ndcg(pipeline) for pipeline in (pipelines.fusion_rrf, pipelines.cross_encoder, pipelines.selection)
    )
    return {
        "cross-encoder": float(alone.mean()),
        "rrf": float(fused.mean()),
        "selection": float(selection.mean()),
        "p_against_ce": paired_randomization(fused, alone),
        "p_against_selection": paired_randomization(fused, selection),
        "against_ce": verdict(fused, alone),
        "against_selection": verdict(fused, selection),
    }


def with_cross_encoder(name: str, system: str) -> dict:
    """The sum of the ranks given by the cross-encoder and by another ranker."""
    comparison = compare(name, system)
    fused, alone = comparison.ndcg(pipelines.fusion_ranks), comparison.ndcg(pipelines.cross_encoder)
    return {
        "gain": float(fused.mean() - alone.mean()),
        "p": paired_randomization(fused, alone),
        "rank_correlation": comparison.rank_correlation(),
    }


def main() -> None:
    partners = {**SELECTORS, "hosted re-ranker": HOSTED}
    rrf = {name: reciprocal_ranks(name) for name in STUDY_NAMES}
    result = {
        "reciprocal_ranks": rrf,
        "wins_and_losses": {
            key: [sum(row[key] == sign for row in rrf.values()) for sign in (1, -1)]
            for key in ("against_ce", "against_selection")
        },
        "sum_of_ranks": {
            partner: {name: with_cross_encoder(name, system) for name in STUDY_NAMES if is_scored(name, system)}
            for partner, system in partners.items()
        },
    }
    save("fusion_variants", result, EXPLORATION)

    table(
        "Reciprocal rank fusion of the cross-encoder and the OpenAI model",
        ["collection", "CE", "RRF", "selection"],
        [[COLLECTIONS[name].label, row["cross-encoder"], row["rrf"], row["selection"]] for name, row in rrf.items()],
    )
    print("significant wins and losses of RRF:", result["wins_and_losses"])
    table(
        "Sum of ranks with the cross-encoder",
        ["partner", "collections", "mean gain", "mean rank correlation"],
        [
            [
                partner,
                len(rows),
                *(float(np.mean([row[key] for row in rows.values()])) for key in ("gain", "rank_correlation")),
            ]
            for partner, rows in result["sum_of_ranks"].items()
        ],
    )


if __name__ == "__main__":
    main()
