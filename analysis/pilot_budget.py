"""Figure 4: how many labels the pilot needs, with fixed sizes and with three ways of dropping pipelines early."""

import numpy as np

from reranker_pilot.collections import POOLED
from reranker_pilot.pilot import FIXED_POLICIES, OPTIONS, Choice, Policy, Simulation, evaluate_policies, pilot
from reranker_pilot.reporting import save, table
from reranker_pilot.scores import compare

LARGEST_PILOT = 30
FIRST_DECISION = 5
Z = 1.64
WITHOUT_BRIGHT = [name for name in POOLED if not name.startswith("bright")]


def deficit(simulation: Simulation, leader: str, other: str, labelled: np.ndarray, z: float) -> tuple[float, float]:
    """Mean of leader - other on the labelled queries, and the half-width of its interval."""
    difference = simulation.ndcg[leader][labelled] - simulation.ndcg[other][labelled]
    return difference.mean(), z * difference.std(ddof=1) / np.sqrt(len(labelled))


def halving(simulation: Simulation, order: np.ndarray) -> Choice:
    """Ten queries for the three pipelines, then ten more for the best two."""
    first, second = order[:10], order[10:20]
    kept = sorted(OPTIONS, key=lambda name: -simulation.ndcg[name][first].mean())[:2]
    judgements = simulation.pool_sizes(OPTIONS)[first].sum() + simulation.pool_sizes(kept)[second].sum()
    return Choice(simulation.best(order[:20], kept), 20, int(judgements))


def racing(tolerance: float, z: float = Z) -> Policy:
    """Drop significantly worse pipelines, stop when one is left or all are equivalent, and deploy the cheapest."""

    def equivalent(simulation: Simulation, active: list[str], labelled: np.ndarray) -> bool:
        pairs = [(a, b) for index, a in enumerate(active) for b in active[index + 1 :]]
        return all(
            abs(mean) + half < tolerance for mean, half in (deficit(simulation, a, b, labelled, z) for a, b in pairs)
        )

    def policy(simulation: Simulation, order: np.ndarray) -> Choice:
        active, judgements = list(OPTIONS), 0
        for count in range(1, LARGEST_PILOT + 1):
            labelled = order[:count]
            judgements += int(simulation.pool_sizes(active)[labelled[-1]])
            if count < FIRST_DECISION:
                continue
            leader = simulation.best(labelled, active)
            worse = {
                name
                for name in active
                if name != leader and np.subtract(*deficit(simulation, leader, name, labelled, z)) > 0
            }
            active = [name for name in active if name not in worse]
            if len(active) == 1:
                return Choice(active[0], count, judgements)
            if equivalent(simulation, active, labelled):
                return Choice(min(active, key=simulation.ce_share.get), count, judgements)
        return Choice(simulation.best(order[:LARGEST_PILOT], active), LARGEST_PILOT, judgements)

    return policy


def good_enough(tolerance: float, z: float = Z, largest: int = LARGEST_PILOT) -> Policy:
    """Epsilon-good identification: stop as soon as no pipeline can still beat the leader by more than the tolerance."""

    def policy(simulation: Simulation, order: np.ndarray) -> Choice:
        active, judgements = list(OPTIONS), 0
        for count in range(1, largest + 1):
            labelled = order[:count]
            judgements += int(simulation.pool_sizes(active)[labelled[-1]])
            if count < FIRST_DECISION:
                continue
            leader = simulation.best(labelled, active)
            contenders = []
            for name in [name for name in active if name != leader]:
                mean, half = deficit(simulation, leader, name, labelled, z)
                if mean - half > 0:
                    active.remove(name)
                elif half - mean >= tolerance:
                    contenders.append(name)
            if not contenders:
                return Choice(leader, count, judgements)
        return Choice(simulation.best(order[:largest], active), largest, judgements)

    return policy


POLICIES = {
    **{f"Pilot, {size} queries": pilot(size) for size in (5, 10, 15, 20, 30)},
    "Sequential halving": halving,
    "Racing": racing(0.02),
    "Racing, z = 2": racing(0.02, z=2),
    "Racing, z = 2, tolerance 0.01": racing(0.01, z=2),
    "Epsilon-good": good_enough(0.02),
    "Epsilon-good, tolerance 0.03": good_enough(0.03),
    "Epsilon-good, at most 20 queries": good_enough(0.02, largest=20),
    **FIXED_POLICIES,
}


def spread_of_differences() -> dict[str, dict[str, float]]:
    """Standard deviation over queries of the difference between each pair of pipelines: sigma in Proposition 1."""
    pairs = (("Selection", "CE"), ("Sum", "CE"), ("Selection", "Sum"))
    spread = {f"{a} - {b}": {} for a, b in pairs}
    for name in WITHOUT_BRIGHT:
        ndcg = Simulation(compare(name)).ndcg
        for a, b in pairs:
            spread[f"{a} - {b}"][name] = float(np.std(ndcg[a] - ndcg[b], ddof=1))
    return spread


def regret_bound(sigma: float, queries: int) -> float:
    return float(sigma / np.sqrt(np.e * queries))


def main() -> None:
    policies = evaluate_policies(POOLED, POLICIES, np.random.default_rng(22), scored_after=LARGEST_PILOT)
    spread = spread_of_differences()
    save("pilot_budget", {"policies": policies, "spread_of_differences": spread})
    table(
        "Shortfall against labelling effort, average of the 25 collections",
        ["policy", "mean", "worst", "", "95th percentile", "queries", "judgements", "CE pairs"],
        [
            [
                name,
                *(outcome[key] for key in ("mean", "worst", "worst_collection", "p95_single_pilot")),
                f"{outcome['queries']:.1f}",
                f"{outcome['judgements']:.0f}",
                f"{outcome['ce_share']:.0%}",
            ]
            for name, outcome in policies.items()
        ],
    )
    table(
        "Spread of the per-query differences",
        ["pair", "median", "largest"],
        [[pair, float(np.median(list(values.values()))), max(values.values())] for pair, values in spread.items()],
    )
    bounds = {sigma: regret_bound(sigma, 20) for sigma in (0.14, 0.30, 1.0)}
    print("bound of Proposition 1 at 20 queries:", ", ".join(f"{bound:.3f} (sigma {s})" for s, bound in bounds.items()))


if __name__ == "__main__":
    main()
