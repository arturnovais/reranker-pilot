"""Decision model first or cross-encoder first? Every policy is simulated on the same 30 candidates.

One model re-orders the top of the other, or takes over the questions on which the other is least sure.
"""

import numpy as np

from reranker_pilot import pipelines
from reranker_pilot.collections import COLLECTIONS, COMPLETED_ALL_SYSTEMS, NATIVE, NEAR_DUPLICATES
from reranker_pilot.paths import EXPLORATION
from reranker_pilot.pipelines import Candidates, order
from reranker_pilot.reporting import save, table
from reranker_pilot.scores import JEV, OPENAI, Comparison, compare
from reranker_pilot.statistics import paired_randomization

MODELS = {"Jev": JEV, "Jev, list-wise": "dm-list-jev-en", "OpenAI": OPENAI}
LABELS = {"native": NATIVE, "near duplicates": NEAR_DUPLICATES, "completed": COMPLETED_ALL_SYSTEMS}
TOPS = (3, 5, 10)
SHARES = (0.3, 0.5)


def ce_then_dm(query: Candidates, kept: int) -> list[str]:
    ranking = pipelines.cross_encoder(query)
    return order(ranking[:kept], query.r) + ranking[kept:]


def margin(scores: dict[str, float]) -> float:
    first, second = sorted(scores.values(), reverse=True)[:2]
    return first - second


def handed_over(comparison: Comparison, scores_of: str, share: float) -> np.ndarray:
    """The questions with the smallest margin between the first two candidates of a model."""
    margins = np.array([margin(getattr(query, scores_of)) for query in comparison.candidates.values()])
    chosen = np.zeros(len(margins), bool)
    chosen[np.argsort(margins, kind="stable")[: round(share * len(margins))]] = True
    return chosen


def policies(comparison: Comparison) -> dict[str, np.ndarray]:
    ce, dm = comparison.ndcg(pipelines.cross_encoder), comparison.ndcg(pipelines.decision_model)
    result = {"CE": ce, "DM": dm, "Sum": comparison.ndcg(pipelines.fusion_sum)}
    for kept in TOPS:
        result[f"CE, then DM on its top {kept}"] = comparison.ndcg(ce_then_dm, kept=kept)
        result[f"DM, then CE on its top {kept}"] = comparison.ndcg(pipelines.cascade, kept=kept)
    for share in SHARES:
        result[f"CE, DM on the {share:.0%} least sure"] = np.where(handed_over(comparison, "c", share), dm, ce)
        result[f"DM, CE on the {share:.0%} least sure"] = np.where(handed_over(comparison, "r", share), ce, dm)
    return result


def evaluate(collection: str, system: str, regime) -> dict:
    ndcg = policies(compare(collection, system, regime=regime))
    return {
        policy: {
            "ndcg": float(values.mean()),
            "p_against_ce": paired_randomization(values, ndcg["CE"]),
            "p_against_dm": paired_randomization(values, ndcg["DM"]),
        }
        for policy, values in ndcg.items()
    }


def main() -> None:
    result = {
        collection: {
            model: {labels: evaluate(collection, system, regime) for labels, regime in LABELS.items()}
            for model, system in MODELS.items()
        }
        for collection in ("regulation", "aneel")
    }
    save("cascade_order", result, EXPLORATION)

    for collection, models in result.items():
        table(
            f"nDCG@10 on {COLLECTIONS[collection].label}, near-duplicate labels",
            ["policy", *models],
            [
                [policy, *(models[model]["near duplicates"][policy]["ndcg"] for model in models)]
                for policy in models["Jev"]["native"]
            ],
        )


if __name__ == "__main__":
    main()
