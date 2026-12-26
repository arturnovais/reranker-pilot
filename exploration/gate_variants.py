"""Which candidates should the cross-encoder order: accepted, uncertain, all but the rejected, or a minimum number?"""

from itertools import combinations

import numpy as np

from reranker_pilot import pipelines
from reranker_pilot.collections import STUDY_NAMES, family, in_test, near_duplicates_on_regulation
from reranker_pilot.paths import EXPLORATION
from reranker_pilot.pilot import by_family, hedge, mean_and_worst
from reranker_pilot.pipelines import Candidates
from reranker_pilot.reporting import save, table
from reranker_pilot.scores import OPENAI, compare
from reranker_pilot.statistics import paired_randomization, random_effects, verdict

VARIANTS = {
    "accepted": (pipelines.selection, lambda p: p >= pipelines.THRESHOLD),
    "uncertain": (pipelines.uncertain_band, lambda p: pipelines.REJECT < p < pipelines.THRESHOLD),
    "all but rejected": (pipelines.not_rejected, lambda p: p > pipelines.REJECT),
}
FLOORS = (0, 3, 5, 10)


def at_least(query: Candidates, floor: int) -> set[str]:
    """The accepted candidates or, when they are too few, the first ones of the decision model."""
    accepted = pipelines.accepted(query)
    return accepted if len(accepted) >= floor else set(pipelines.decision_model(query)[:floor])


def selection_with_floor(query: Candidates, floor: int) -> list[str]:
    return pipelines.gate(query, at_least(query, floor))


def variants_on(name: str) -> dict:
    comparison = compare(name, OPENAI, regime=near_duplicates_on_regulation(name))
    ce = comparison.ndcg(pipelines.cross_encoder)
    ndcg = {title: comparison.ndcg(pipeline) for title, (pipeline, _) in VARIANTS.items()}
    sent = {
        title: float(np.mean([sum(map(is_sent, query.p.values())) for query in comparison.candidates.values()]))
        for title, (_, is_sent) in VARIANTS.items()
    }
    return {
        "cross-encoder": float(ce.mean()),
        "ndcg": {title: float(values.mean()) for title, values in ndcg.items()},
        "sent_to_ce": sent,
        "p_against_ce": {title: paired_randomization(values, ce) for title, values in ndcg.items()},
        "above_ce": [title for title, values in ndcg.items() if verdict(values, ce) == 1],
        "pairwise": {f"{a} - {b}": verdict(ndcg[a], ndcg[b]) for a, b in combinations(VARIANTS, 2)},
        "pairwise_p": {f"{a} - {b}": paired_randomization(ndcg[a], ndcg[b]) for a, b in combinations(VARIANTS, 2)},
    }


def floors() -> dict:
    """Shortfall below the better ranker with a minimum number of accepted candidates."""
    names = STUDY_NAMES + in_test(1, 2, 3)
    shortfall, share = {}, {}
    for floor in FLOORS:
        per_collection, sent = {}, {}
        for name in names:
            comparison = compare(name)
            better = max(
                comparison.ndcg(ranker).mean() for ranker in (pipelines.cross_encoder, pipelines.decision_model)
            )
            per_collection[name] = float(better - comparison.ndcg(selection_with_floor, floor=floor).mean())
            kept = np.mean([len(at_least(query, floor)) for query in comparison.candidates.values()])
            sent[name] = float(kept / comparison.list_lengths().mean())
        shortfall[floor], share[floor] = by_family(per_collection), by_family(sent)

    def best(training: list[str]) -> int:
        return min(FLOORS, key=lambda floor: np.mean([shortfall[floor][name] for name in training]))

    chosen = {name: best([other for other in STUDY_NAMES if other != name]) for name in shortfall[0]}
    return {
        "by_floor": {
            floor: {**mean_and_worst(shortfall[floor]), "ce_share": float(np.mean(list(share[floor].values())))}
            for floor in FLOORS
        },
        "chosen_on_the_others": {
            **mean_and_worst({name: shortfall[floor][name] for name, floor in chosen.items()}),
            "ce_share": float(np.mean([share[floor][name] for name, floor in chosen.items()])),
            "floors": chosen,
        },
        "per_collection": shortfall,
    }


def all_but_rejected_against_better(rng: np.random.Generator) -> dict:
    """The loosest gate against the better of the two rankers, pooled over the study and Tests 1 to 5."""
    families: dict[str, list] = {}
    for name in STUDY_NAMES + in_test(1, 2, 3, 4, 5):
        comparison = compare(name)
        ndcg = {
            "CE": comparison.ndcg(pipelines.cross_encoder),
            "DM": comparison.ndcg(pipelines.decision_model),
            "Selection": comparison.ndcg(pipelines.not_rejected),
        }
        families.setdefault(family(name), []).append(hedge(ndcg, rng))
    effects = {name: float(np.mean([effect for effect, _ in members])) for name, members in families.items()}
    variances = [sum(variance for _, variance in members) / len(members) ** 2 for members in families.values()]
    return {**random_effects(list(effects.values()), variances), "per_collection": effects}


def main() -> None:
    study = {name: variants_on(name) for name in STUDY_NAMES}
    result = {
        "study": study,
        "collections_above_ce": {title: sum(title in row["above_ce"] for row in study.values()) for title in VARIANTS},
        "floors": floors(),
        "all_but_rejected_minus_better": all_but_rejected_against_better(np.random.default_rng(15)),
    }
    save("gate_variants", result, EXPLORATION)

    table(
        "nDCG@10 by what the cross-encoder orders",
        ["collection", "everything", *VARIANTS],
        [[name, row["cross-encoder"], *row["ndcg"].values()] for name, row in study.items()],
    )
    print("collections significantly above the cross-encoder:", result["collections_above_ce"])
    table(
        "Shortfall below the better ranker with a floor on the accepted candidates",
        ["floor", "mean", "worst", "CE pairs"],
        [
            [floor, f"{x['mean']:+.4f}", f"{x['worst']:.3f} ({x['worst_collection']})", f"{x['ce_share']:.0%}"]
            for floor, x in result["floors"]["by_floor"].items()
        ],
    )
    pooled = result["all_but_rejected_minus_better"]
    print(f"all but rejected, minus the better ranker: {pooled['estimate']:+.4f}, k = {pooled['k']}")


if __name__ == "__main__":
    main()
