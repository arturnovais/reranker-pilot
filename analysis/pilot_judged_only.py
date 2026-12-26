"""Does condensing the rankings to judged documents change what the pilot does on the two shallow-pool collections?"""

import numpy as np

from reranker_pilot.collections import JUDGED_ONLY, NATIVE, label
from reranker_pilot.pilot import FIXED_POLICIES, OPTIONS, Simulation, pilot, simulate
from reranker_pilot.reporting import save, table
from reranker_pilot.scores import compare

POLICIES = {**FIXED_POLICIES, "Pilot": pilot()}


def main() -> None:
    rng = np.random.default_rng(13)
    result = {}
    for name in ("normastcu", "ulysses"):
        for title, regime in (("native", NATIVE), ("judged only", JUDGED_ONLY)):
            outcomes = simulate(Simulation(compare(name, regime=regime)), POLICIES, rng)
            result[f"{name}, {title}"] = {
                "shortfall": {policy: float(np.mean(outcome.shortfall)) for policy, outcome in outcomes.items()},
                "picks": outcomes["Pilot"].picks(),
            }
    save("pilot_judged_only", result)
    table(
        "Shortfall below the better ranker, and how often the pilot picks each pipeline",
        ["collection", "labels", *POLICIES, *(f"picks {option}" for option in OPTIONS)],
        [
            [
                label(key.split(", ")[0]),
                key.split(", ")[1],
                *row["shortfall"].values(),
                *(f"{share:.0%}" for share in row["picks"].values()),
            ]
            for key, row in result.items()
        ],
    )


if __name__ == "__main__":
    main()
