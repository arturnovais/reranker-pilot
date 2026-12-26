"""Table 7: the pilot when quality is traded for cost, with Jev for both quality and price and the CE on an L4."""

import numpy as np

from reranker_pilot.collections import POOLED, family, in_test
from reranker_pilot.costs import JEV_PER_TOKEN, l4_cost, tokens_per_pair
from reranker_pilot.pilot import Policy, Simulation, always, mean_and_worst, pilot, simulate
from reranker_pilot.reporting import save, table
from reranker_pilot.scores import JEV, compare

OPTIONS = ("CE", "DM", "Selection", "Sum")
UTILISATIONS = (1.0, 0.2, 0.1)
PRICES_OF_QUALITY = (0, 0.005, 0.01, 0.02)
NAMES = [name for name in POOLED if name not in in_test(6)]


def cost_per_1000_queries(name: str, utilisation: float) -> dict[str, float]:
    comparison = compare(name, JEV)
    candidates, accepted = float(comparison.list_lengths().mean()), float(comparison.accepted().mean())
    decisions = 1000 * candidates * tokens_per_pair(name, JEV) * JEV_PER_TOKEN
    per_pair = 1000 * l4_cost(1, utilisation)
    return {
        "CE": candidates * per_pair,
        "DM": decisions,
        "Selection": decisions + accepted * per_pair,
        "Sum": decisions + candidates * per_pair,
    }


def policy_for(name: str, cost: dict[str, float]) -> Policy:
    if name.endswith(" always"):
        return always(name.removesuffix(" always"))
    price = float(name.split("= ")[1])
    return pilot(options=OPTIONS, penalty={option: price * cost[option] for option in OPTIONS})


def evaluate(policy: str, simulations: dict[str, Simulation], costs: dict[str, dict], rng: np.random.Generator) -> dict:
    """Mean shortfall and cost per collection, pooling the pilots of the five BRIGHT domains."""
    shortfall, cost, picks = {}, {}, []
    for name, simulation in simulations.items():
        outcome = simulate(simulation, {policy: policy_for(policy, costs[name])}, rng)[policy]
        shortfall.setdefault(family(name), []).extend(outcome.shortfall)
        cost.setdefault(family(name), []).extend(costs[name][choice.pipeline] for choice in outcome.choices)
        picks += [choice.pipeline for choice in outcome.choices]
    return {
        **mean_and_worst({name: float(np.mean(values)) for name, values in shortfall.items()}),
        "cost_per_1000_queries": float(np.mean([np.mean(values) for values in cost.values()])),
        "picks": {option: picks.count(option) / len(picks) for option in OPTIONS},
    }


def main() -> None:
    rng = np.random.default_rng(23)
    simulations = {name: Simulation(compare(name, JEV)) for name in NAMES}
    policies = [f"{option} always" for option in OPTIONS] + [f"Pilot, lambda = {price}" for price in PRICES_OF_QUALITY]
    result = {}
    for utilisation in UTILISATIONS:
        costs = {name: cost_per_1000_queries(name, utilisation) for name in NAMES}
        result[str(utilisation)] = {policy: evaluate(policy, simulations, costs, rng) for policy in policies}
    save("cost_aware_pilot", result)
    for utilisation, rows in result.items():
        table(
            f"GPU busy {float(utilisation):.0%} of the time (lambda: nDCG@10 per US$ 1 per 1,000 queries)",
            ["policy", "mean", "worst", "", "US$ per 1,000 queries", *OPTIONS],
            [
                [
                    policy,
                    *(row[key] for key in ("mean", "worst", "worst_collection")),
                    f"{row['cost_per_1000_queries']:.2f}",
                    *(f"{row['picks'][option]:.0%}" for option in OPTIONS),
                ]
                for policy, row in rows.items()
            ],
        )


if __name__ == "__main__":
    main()
