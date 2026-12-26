"""Figure 5: the difference between the rankers when the same rankings are scored with other labels (RQ4)."""

import numpy as np

from reranker_pilot import pipelines
from reranker_pilot.collections import (
    COMPLETED,
    COMPLETED_ALL_SYSTEMS,
    JUDGED_ONLY,
    NATIVE,
    NEAR_DUPLICATES,
    STUDY_NAMES,
    label,
)
from reranker_pilot.labels import grades, judged, publishes_irrelevant
from reranker_pilot.reporting import save, table
from reranker_pilot.scores import DECISION_MODELS, compare
from reranker_pilot.statistics import bootstrap_interval

REGIMES = {
    "regulation": {"native": NATIVE, "near-duplicates": NEAR_DUPLICATES, "completed": COMPLETED_ALL_SYSTEMS},
    "juristcu": {"native": NATIVE, "completed": COMPLETED},
    "ulysses": {"native": NATIVE, "judged only": JUDGED_ONLY, "completed": COMPLETED},
    "normastcu": {"native": NATIVE, "judged only": JUDGED_ONLY, "completed": COMPLETED},
    "trecdl": {"native": NATIVE, "judged only": JUDGED_ONLY},
}


def gain_over_ce(name: str, pipeline, rng: np.random.Generator, regime=NATIVE) -> dict:
    comparison = compare(name, regime=regime)
    gain = comparison.ndcg(pipeline) - comparison.ndcg(pipelines.cross_encoder)
    return {"gain": float(gain.mean()), "interval": bootstrap_interval(gain, rng, draws=5000)}


def share_of_top_10_in(labels: dict[str, dict[str, int]], rankings: dict[str, list[str]]) -> float:
    return float(np.mean([np.mean([doc in labels.get(q, {}) for doc in docs[:10]]) for q, docs in rankings.items()]))


def judged_share_of_top_10(name: str, pipeline) -> float:
    """Share of the first ten documents that have a grade in the original labels."""
    labels = judged(name) if publishes_irrelevant(name) else grades(name)
    return share_of_top_10_in(labels, compare(name).rankings(pipeline))


def ungraded_after_completion(system: str) -> float:
    """Share of the first ten documents of JurisTCU that no one graded, and that the completed labels count as wrong."""
    rankings = compare("juristcu", system).rankings(pipelines.decision_model)
    return 1 - share_of_top_10_in(grades("juristcu", COMPLETED.file), rankings)


def main() -> None:
    rng = np.random.default_rng(0)
    gains = {
        system: {name: gain_over_ce(name, pipeline, rng) for name in STUDY_NAMES}
        for system, pipeline in (("DM", pipelines.decision_model), ("Selection", pipelines.selection))
    }
    regimes = {
        name: {title: gain_over_ce(name, pipelines.decision_model, rng, regime) for title, regime in options.items()}
        for name, options in REGIMES.items()
    }
    shares = {
        name: {
            "CE": judged_share_of_top_10(name, pipelines.cross_encoder),
            "DM": judged_share_of_top_10(name, pipelines.decision_model),
        }
        for name in STUDY_NAMES
    }
    ungraded = {model: ungraded_after_completion(system) for model, system in DECISION_MODELS.items()}
    result = {
        "native_gain_over_ce": gains,
        "dm_minus_ce": regimes,
        "judged_share_of_top_10": shares,
        "juristcu_ungraded_after_completion": ungraded,
    }
    save("label_regimes", result)
    table(
        "DM alone minus CE under each label regime",
        ["collection", "labels", "gain", "95% interval"],
        [
            [label(name), title, f"{row['gain']:+.3f}", f"[{row['interval'][0]:+.3f}, {row['interval'][1]:+.3f}]"]
            for name, options in regimes.items()
            for title, row in options.items()
        ],
    )
    table(
        "Share of the top-10 judged in the original labels",
        ["collection", "CE", "DM"],
        [[label(name), f"{share['CE']:.0%}", f"{share['DM']:.0%}"] for name, share in shares.items()],
    )
    table(
        "Share of the top-10 of JurisTCU that stays ungraded in the completed labels",
        ["decision model", "share"],
        [[model, f"{share:.1%}"] for model, share in ungraded.items()],
    )


if __name__ == "__main__":
    main()
