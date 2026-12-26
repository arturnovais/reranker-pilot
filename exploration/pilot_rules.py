"""Would another rule for reading the pilot do better than deploying the pipeline with the best mean?

Tried: other sets of options, including the pipeline that sends every candidate to the cross-encoder except the
confident rejects; a default that is only left for a clear advantage; and a price on the share of candidates sent to
the cross-encoder.
"""

import numpy as np

from reranker_pilot import pipelines
from reranker_pilot.collections import POOLED, STUDY_NAMES, in_test
from reranker_pilot.paths import EXPLORATION
from reranker_pilot.pilot import OPTIONS, PILOT_SIZE, Choice, Policy, Simulation, always, evaluate, pilot
from reranker_pilot.pipelines import REJECT
from reranker_pilot.reporting import save, table
from reranker_pilot.scores import compare

NOT_REJECTED = "All but rejected"


def simulation(name: str) -> Simulation:
    comparison = compare(name)
    result = Simulation(comparison)
    kept = np.mean([sum(p > REJECT for p in query.p.values()) for query in comparison.candidates.values()])
    result.ndcg[NOT_REJECTED] = comparison.ndcg(pipelines.not_rejected)
    result.ce_share[NOT_REJECTED] = float(kept / comparison.list_lengths().mean())
    return result


def best_of(*options: str) -> Policy:
    return lambda simulation, order: Choice(simulation.best(order[:PILOT_SIZE], options))


def default_unless(default: str, margin: float) -> Policy:
    """Keep the default unless another pipeline is ahead by more than the margin on the pilot."""

    def policy(simulation: Simulation, order: np.ndarray) -> Choice:
        labelled = order[:PILOT_SIZE]
        rival = simulation.best(labelled, [name for name in OPTIONS if name != default])
        ahead = simulation.ndcg[rival][labelled].mean() - simulation.ndcg[default][labelled].mean()
        return Choice(rival if ahead > margin else default)

    return policy


def priced(price: float) -> Policy:
    """The price is the nDCG@10 that a full pass of the cross-encoder has to bring."""

    def policy(simulation: Simulation, order: np.ndarray) -> Choice:
        penalty = {name: price * simulation.ce_share[name] for name in OPTIONS}
        return Choice(simulation.best(order[:PILOT_SIZE], OPTIONS, penalty))

    return policy


SETS_OF_OPTIONS = {
    "Selection always": always("Selection"),
    "Sum always": always("Sum"),
    f"{NOT_REJECTED} always": always(NOT_REJECTED),
    "Selection or Sum": best_of("Selection", "Sum"),
    f"Selection or {NOT_REJECTED}": best_of("Selection", NOT_REJECTED),
    "CE, Selection or Sum": pilot(),
}
DEFAULTS = {
    **{f"Selection, unless {margin} behind": default_unless("Selection", margin) for margin in (0.0, 0.01, 0.02, 0.03)},
    **{f"Sum, unless {margin} behind": default_unless("Sum", margin) for margin in (0.01, 0.02)},
}
PRICES = {f"price of a full CE pass {price}": priced(price) for price in (0.01, 0.02)}


def main() -> None:
    simulations = {name: simulation(name) for name in POOLED}

    def on(names: list[str], policies: dict[str, Policy], seed: int) -> dict:
        return evaluate({name: simulations[name] for name in names}, policies, np.random.default_rng(seed))

    result = {
        "sets_of_options": on(STUDY_NAMES + in_test(1, 2, 3), SETS_OF_OPTIONS, 9),
        "defaults": on(STUDY_NAMES + in_test(1, 2, 3, 4), DEFAULTS, 14),
        "prices": on(POOLED, PRICES, 13),
    }
    save("pilot_rules", result, EXPLORATION)

    table(
        "Shortfall below the better of CE and DM alone (negative: above it)",
        ["rule", "mean", "worst", "", "95th percentile of one pilot", "CE pairs"],
        [
            [
                rule,
                f"{x['mean']:+.4f}",
                f"{x['worst']:+.4f}",
                x["worst_collection"],
                x["p95_single_pilot"],
                f"{x['ce_share']:.0%}",
            ]
            for rules in result.values()
            for rule, x in rules.items()
        ],
    )


if __name__ == "__main__":
    main()
