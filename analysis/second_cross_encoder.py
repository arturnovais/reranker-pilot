"""Second half of Tables 3 and 5: the whole evaluation again with a weaker cross-encoder, mMiniLMv2."""

import numpy as np

from reranker_pilot.collections import POOLED, PROSPECTIVE, STUDY_NAMES, family
from reranker_pilot.pilot import FIXED_POLICIES, PIPELINES, by_family, evaluate_policies, hedge, mean_and_worst, pilot
from reranker_pilot.reporting import save, table
from reranker_pilot.scores import SECOND_CROSS_ENCODER, compare
from reranker_pilot.statistics import holm, paired_randomization, random_effects

POLICIES = {**FIXED_POLICIES, "Pilot, 20 queries": pilot(20)}


def quality(rng: np.random.Generator) -> dict[str, dict]:
    """Mean nDCG@10 and hedge per collection, the five BRIGHT domains of Test 2 averaged."""
    means = {pipeline: {} for pipeline in PIPELINES}
    variances: dict[str, list[float]] = {}
    shares = {}
    for name in POOLED:
        comparison = compare(name, orderer=SECOND_CROSS_ENCODER)
        ndcg = {pipeline: comparison.ndcg(rank) for pipeline, rank in PIPELINES.items()}
        for pipeline, values in ndcg.items():
            means[pipeline][name] = values.mean()
        variances.setdefault(family(name), []).append(hedge(ndcg, rng)[1])
        shares[name] = comparison.accepted_share()
    means = {pipeline: by_family(values) for pipeline, values in means.items()}
    shares = by_family(shares)
    return {
        name: {
            **{pipeline: means[pipeline][name] for pipeline in PIPELINES},
            "minus_better": means["Selection"][name] - max(means["CE"][name], means["DM"][name]),
            "variance": float(np.mean(members) / len(members)),
            "accepted_share": shares[name],
        }
        for name, members in variances.items()
    }


def against_cross_encoder(pipeline: str) -> dict[str, list[str]]:
    """Significant wins and losses on the study collections, and those that survive Holm's correction."""
    gains, p_values = {}, {}
    for name in STUDY_NAMES:
        comparison = compare(name, orderer=SECOND_CROSS_ENCODER)
        values, ce = comparison.ndcg(PIPELINES[pipeline]), comparison.ndcg(PIPELINES["CE"])
        gains[name] = values.mean() - ce.mean()
        p_values[name] = paired_randomization(values, ce)
    significant = [name for name, p in p_values.items() if p < 0.05]
    return {
        "wins": [name for name in significant if gains[name] > 0],
        "losses": [name for name in significant if gains[name] < 0],
        "survive_holm": holm(p_values),
    }


def pooled(rows: dict[str, dict], names) -> dict:
    return random_effects([rows[name]["minus_better"] for name in names], [rows[name]["variance"] for name in names])


def main() -> None:
    rng = np.random.default_rng(22)
    rows = quality(rng)
    policies = evaluate_policies(POOLED, POLICIES, rng, orderer=SECOND_CROSS_ENCODER)
    close = [name for name, row in rows.items() if row["DM"] - row["CE"] >= -0.03]
    result = {
        "per_collection": rows,
        "against_ce": {pipeline: against_cross_encoder(pipeline) for pipeline in ("DM", "Selection")},
        "hedge": {
            "all 13": pooled(rows, STUDY_NAMES),
            "all 25": pooled(rows, rows),
            "DM >= CE - 0.03": pooled(rows, close),
        },
        "policies": {
            policy: {
                **outcome,
                "retrospective": mean_and_worst(
                    outcome["per_collection"], [name for name in rows if name not in PROSPECTIVE]
                ),
                "prospective": mean_and_worst(outcome["per_collection"], PROSPECTIVE),
            }
            for policy, outcome in policies.items()
        },
    }
    save("second_cross_encoder", result)

    wins = result["against_ce"]["DM"]["wins"]
    print(f"the DM alone beats the second CE on {len(wins)} of {len(STUDY_NAMES)} collections")
    table(
        "Selection minus the better of the second CE and the DM alone",
        ["collections", "k", "estimate", "95% interval", "p (non-inferior at 0.01)"],
        [
            [
                scope,
                x["k"],
                f"{x['estimate']:+.3f}",
                f"[{x['interval'][0]:+.3f}, {x['interval'][1]:+.3f}]",
                f"{x['p_noninferior_0.01']:.4f}",
            ]
            for scope, x in result["hedge"].items()
        ],
    )
    table(
        "Shortfall below the better ranker (mean, worst) and share of pairs the CE scores",
        ["policy", "retrospective", "", "", "prospective", "", "", "CE pairs"],
        [
            [
                policy,
                *(
                    outcome[scope][key]
                    for scope in ("retrospective", "prospective")
                    for key in ("mean", "worst", "worst_collection")
                ),
                f"{outcome['ce_share']:.0%}",
            ]
            for policy, outcome in result["policies"].items()
        ],
    )


if __name__ == "__main__":
    main()
