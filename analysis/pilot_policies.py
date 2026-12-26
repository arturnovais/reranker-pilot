"""Table 5: shortfall of the fixed pipelines and of the pilot, on collections seen before and after it was specified."""

import numpy as np

from reranker_pilot.collections import POOLED, PROSPECTIVE, family
from reranker_pilot.pilot import FIXED_POLICIES, evaluate_policies, mean_and_worst, pilot
from reranker_pilot.reporting import save, table

POLICIES = {**FIXED_POLICIES, "Pilot, 20 queries": pilot(20), "Pilot, 10 queries": pilot(10)}


def main() -> None:
    result = evaluate_policies(POOLED, POLICIES, np.random.default_rng(13))
    retrospective = list(dict.fromkeys(family(name) for name in POOLED if name not in PROSPECTIVE))
    for outcome in result.values():
        outcome["retrospective"] = mean_and_worst(outcome["per_collection"], retrospective)
        outcome["prospective"] = mean_and_worst(outcome["per_collection"], PROSPECTIVE)
    save("pilot_policies", result)
    table(
        "Shortfall below the better of CE and DM alone (negative: above it)",
        ["policy", "retrospective", "", "", "prospective", "", "", "CE pairs", "95th percentile of one pilot"],
        [
            [
                policy,
                *(
                    outcome[scope][key]
                    for scope in ("retrospective", "prospective")
                    for key in ("mean", "worst", "worst_collection")
                ),
                f"{outcome['ce_share']:.0%}",
                outcome["p95_single_pilot"],
            ]
            for policy, outcome in result.items()
        ],
    )


if __name__ == "__main__":
    main()
