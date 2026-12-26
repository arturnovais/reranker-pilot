"""When does selection help? The gain over the orderer is the selector's own advantage plus a bonus for reordering.

Regulation-BR is scored with near-duplicate labels in both sets of combinations. The rules are compared on the least
biased labels of each collection for the main combinations.
"""

import numpy as np
from scipy.stats import binomtest

from reranker_pilot import pipelines
from reranker_pilot.collections import least_biased, near_duplicates_on_regulation
from reranker_pilot.combinations import (
    Combination,
    main_combinations,
    mean_bonus_elsewhere,
    new_orderer_combinations,
)
from reranker_pilot.pipelines import Candidates
from reranker_pilot.reporting import save, table
from reranker_pilot.statistics import paired_randomization

EXPECTED_BONUS = 0.020


def accepted_set_is_top(query: Candidates) -> bool:
    accepted = pipelines.accepted(query)
    return set(pipelines.decision_model(query)[: len(accepted)]) == accepted


def decompose(combination: Combination) -> dict:
    comparison = combination.comparison
    return {
        **combination.key,
        "advantage": combination.advantage,
        "bonus": combination.bonus,
        "gain": combination.gain,
        "p_gain": paired_randomization(combination.selection_ndcg, combination.orderer_ndcg),
        "p_bonus": paired_randomization(combination.selection_ndcg, combination.selector_ndcg),
        "accepted_set_is_top": float(np.mean([accepted_set_is_top(query) for query in comparison.candidates.values()])),
        "accepted": float(comparison.accepted().mean()),
    }


def bonus_by_orderer(rows: list[dict], orderer: str) -> dict:
    chosen = [row for row in rows if row["orderer"] == orderer]
    bonus = np.array([row["bonus"] for row in chosen])
    return {
        "combinations": len(chosen),
        "mean": float(bonus.mean()),
        "median": float(np.median(bonus)),
        "share_not_negative": float(np.mean(bonus >= 0)),
        "significantly_negative": sum(row["p_bonus"] < 0.05 and row["bonus"] < 0 for row in chosen),
        "correlation_with_accepted": float(np.corrcoef(bonus, [row["accepted"] for row in chosen])[0, 1]),
    }


def outcomes(main_bonus: float, new_rows: list[dict]) -> list[dict]:
    """Advantage, expected bonus and gain of all combinations, for the comparison of rules."""
    main = main_combinations(least_biased)
    rows = [
        {"advantage": combination.advantage, "expected_bonus": bonus, "gain": combination.gain}
        for combination, bonus in zip(main, mean_bonus_elsewhere(main))
    ]
    return rows + [
        {"advantage": row["advantage"], "expected_bonus": main_bonus, "gain": row["gain"]} for row in new_rows
    ]


RULES = {
    "always select": lambda row: True,
    "advantage > 0": lambda row: row["advantage"] > 0,
    "advantage > -bonus": lambda row: row["advantage"] > -row["expected_bonus"],
}


def compare_rules(rows: list[dict]) -> dict:
    """How often each rule is right about selection helping, and what it loses when it is wrong."""
    right = {name: [rule(row) == (row["gain"] >= 0) for row in rows] for name, rule in RULES.items()}
    result = {
        name: {
            "accuracy": float(np.mean(hits)),
            "loss": float(np.mean([0 if hit else abs(row["gain"]) for hit, row in zip(hits, rows)])),
        }
        for name, hits in right.items()
    }
    disagreements = [
        (bonus, sign) for bonus, sign in zip(right["advantage > -bonus"], right["advantage > 0"]) if bonus != sign
    ]
    only_bonus = sum(bonus for bonus, _ in disagreements)
    p = binomtest(only_bonus, len(disagreements)).pvalue if disagreements else 1.0
    return {"combinations": len(rows), **result, "mcnemar_p_bonus_against_sign": float(p)}


def main() -> None:
    rows = [decompose(combination) for combination in main_combinations(near_duplicates_on_regulation)]
    with_ce, with_hosted = (bonus_by_orderer(rows, orderer) for orderer in ("cross-encoder", "hosted"))
    new_rows = [decompose(combination) for combination in new_orderer_combinations(near_duplicates_on_regulation)]
    significant = [row for row in new_rows if row["p_gain"] < 0.05]
    everything = outcomes(EXPECTED_BONUS, new_rows)
    result = {
        "combinations": rows,
        "accepted_set_is_top": float(np.mean([row["accepted_set_is_top"] for row in rows])),
        "bonus": {"cross-encoder": with_ce, "hosted": with_hosted},
        "new_orderers": {
            "combinations": new_rows,
            "mean_bonus": float(np.mean([row["bonus"] for row in new_rows])),
            "significant": len(significant),
            "significant_with_sign_predicted": sum(
                (row["gain"] > 0) == (row["advantage"] > -with_ce["mean"]) for row in significant
            ),
        },
        "rules": {
            "all": compare_rules(everything),
            "close calls": compare_rules([row for row in everything if abs(row["advantage"]) < 0.03]),
        },
    }
    save("when_selection_helps", result)

    print(
        f"{len(rows)} combinations; the accepted set is the selector's top "
        f"on {result['accepted_set_is_top']:.0%} of queries"
    )
    table(
        "Bonus of reordering the accepted set",
        ["orderer", "combinations", "mean", "median", "not negative", "significantly negative", "correlation with |S|"],
        [
            [
                orderer,
                x["combinations"],
                x["mean"],
                x["median"],
                f"{x['share_not_negative']:.0%}",
                x["significantly_negative"],
                x["correlation_with_accepted"],
            ]
            for orderer, x in result["bonus"].items()
        ],
    )
    new = result["new_orderers"]
    print(
        f"\n{len(new_rows)} combinations with new orderers: mean bonus {new['mean_bonus']:+.3f}, "
        f"sign predicted on {new['significant_with_sign_predicted']} of {new['significant']} significant ones"
    )
    table(
        "Is selection worth it? Accuracy of three rules",
        ["combinations", "n", *RULES],
        [
            [scope, x["combinations"], *(f"{x[rule]['accuracy']:.0%}" for rule in RULES)]
            for scope, x in result["rules"].items()
        ],
    )


if __name__ == "__main__":
    main()
