"""Are fusion and a looser gate as good a hedge as selection? Two one-sided tests at 0.01, pooled over collections."""

import numpy as np
from scipy import stats

from reranker_pilot import pipelines
from reranker_pilot.collections import POOLED, STUDY_NAMES, family, in_test
from reranker_pilot.pilot import by_family, mean_and_worst
from reranker_pilot.reporting import save, table
from reranker_pilot.scores import DECISION_MODELS, OPENAI, compare
from reranker_pilot.statistics import random_effects

FUSIONS = {"Sum": pipelines.fusion_sum, "RRF": pipelines.fusion_rrf}
PROTECTING = {"Selection": pipelines.selection, **FUSIONS}


def equivalence(names: list[str], system: str, alternative, margin: float = 0.01) -> dict:
    """Selection minus the alternative, with the p-value of the difference being within the margin."""
    groups: dict[str, list[np.ndarray]] = {}
    for name in names:
        comparison = compare(name, system)
        difference = comparison.ndcg(pipelines.selection) - comparison.ndcg(alternative)
        groups.setdefault(family(name), []).append(difference)
    pooled = random_effects(
        [np.mean([x.mean() for x in members]) for members in groups.values()],
        [np.mean([x.var(ddof=1) / len(x) for x in members]) / len(members) for members in groups.values()],
    )
    df = pooled["k"] - 1
    above = 1 - stats.t.cdf((pooled["estimate"] + margin) / pooled["se"], df)
    below = stats.t.cdf((pooled["estimate"] - margin) / pooled["se"], df)
    return {**pooled, "p_equivalent": float(max(above, below))}


def shortfalls(names: list[str], system: str, strategies: dict) -> dict:
    """How far each strategy falls below the better of the two rankers alone."""
    result = {}
    for title, pipeline in strategies.items():
        per_collection = {}
        for name in names:
            comparison = compare(name, system)
            better = max(
                comparison.ndcg(ranker).mean() for ranker in (pipelines.cross_encoder, pipelines.decision_model)
            )
            per_collection[name] = float(better - comparison.ndcg(pipeline).mean())
        result[title] = {**mean_and_worst(per_collection), "per_collection": per_collection}
    return result


def share_sent(names: list[str], kept) -> dict[str, float]:
    """Share of the candidates that reaches the cross-encoder, per collection."""
    shares = {}
    for name in names:
        comparison = compare(name)
        sent = np.mean([len(kept(candidates)) for candidates in comparison.candidates.values()])
        shares[name] = float(sent / comparison.list_lengths().mean())
    return by_family(shares)


def above_reject(query: pipelines.Candidates) -> set[str]:
    return {doc for doc in query.docs if query.p[doc] > pipelines.REJECT}


def main() -> None:
    with_test_1 = STUDY_NAMES + in_test(1)
    result = {
        "selection_minus_fusion": {
            model: {title: equivalence(with_test_1, system, fusion) for title, fusion in FUSIONS.items()}
            for model, system in DECISION_MODELS.items()
        },
        "selection_minus_all_but_rejects": {
            "study": equivalence(STUDY_NAMES, OPENAI, pipelines.not_rejected),
            "all 25": equivalence(POOLED, OPENAI, pipelines.not_rejected),
        },
        "shortfall_on_study": {
            model: shortfalls(STUDY_NAMES, system, PROTECTING) for model, system in DECISION_MODELS.items()
        },
        "share_sent_to_ce": {
            "Selection": share_sent(POOLED, pipelines.accepted),
            "All but confident rejects": share_sent(POOLED, above_reject),
        },
    }
    save("equivalence", result)

    tests = {
        f"{model}: selection - {title}": x
        for model, fusions in result["selection_minus_fusion"].items()
        for title, x in fusions.items()
    }
    tests |= {
        f"selection - all but rejects, {scope}": x for scope, x in result["selection_minus_all_but_rejects"].items()
    }
    table(
        "Equivalence within 0.01",
        ["difference", "k", "estimate", "p"],
        [[title, x["k"], f"{x['estimate']:+.4f}", f"{x['p_equivalent']:.4f}"] for title, x in tests.items()],
    )
    for strategy, shares in result["share_sent_to_ce"].items():
        study = [shares[name] for name in STUDY_NAMES]
        print(
            f"{strategy}: {np.mean(study):.0%} of the pairs on average on the study collections, "
            f"at most {max(study):.0%}; {np.mean(list(shares.values())):.0%} over all"
        )


if __name__ == "__main__":
    main()
