"""Table 3: how close selection stays to the better of the two rankers, pooled over collections."""

import numpy as np

from reranker_pilot.collections import HUMAN_LABELLED, POOLED, STUDY_NAMES, family
from reranker_pilot.pilot import PILOT_SIZE, Simulation, hedge
from reranker_pilot.reporting import save, table
from reranker_pilot.scores import DECISION_MODELS, compare
from reranker_pilot.statistics import random_effects, unweighted_mean

STUDY_SCOPES = {
    "all 13": STUDY_NAMES,
    "TREC DL (en) once": [name for name in STUDY_NAMES if name != "trecdl-pt"],
    "without the regulatory corpora": [
        name for name in STUDY_NAMES if name not in ("trecdl-pt", "regulation", "aneel")
    ],
    "human-labelled": HUMAN_LABELLED,
}
CUTOFFS = (0.02, 0.03, 0.05, 0.07, 0.10)


def gain_over_pilot_between_rankers(simulation: Simulation, rng: np.random.Generator, draws: int = 200) -> float:
    """Selection minus the choice of a pilot that picks between the two rankers alone, on the remaining queries."""
    gains = []
    for _ in range(draws):
        order = rng.permutation(simulation.size)
        choice = simulation.best(order[:PILOT_SIZE], options=("CE", "DM"))
        rest = order[PILOT_SIZE:]
        gains.append(simulation.ndcg["Selection"][rest].mean() - simulation.ndcg[choice][rest].mean())
    return float(np.mean(gains))


def study_collections(system: str, rng: np.random.Generator) -> dict[str, dict]:
    rows = {}
    for name in STUDY_NAMES:
        simulation = Simulation(compare(name, system))
        effect, variance = hedge(simulation.ndcg, rng)
        rows[name] = {
            "minus_better": effect,
            "variance": variance,
            "minus_pilot_between_rankers": gain_over_pilot_between_rankers(simulation, rng),
        }
    return rows


def all_collections(rng: np.random.Generator) -> dict[str, dict]:
    """Study collections and Tests 1 to 6, the five BRIGHT domains of Test 2 averaged."""
    groups: dict[str, list[tuple]] = {}
    for name in POOLED:
        ndcg = Simulation(compare(name)).ndcg
        groups.setdefault(family(name), []).append((*hedge(ndcg, rng), ndcg["DM"].mean() - ndcg["CE"].mean()))
    return {
        name: {
            "minus_better": float(np.mean([effect for effect, _, _ in members])),
            "variance": float(np.sum([variance for _, variance, _ in members]) / len(members) ** 2),
            "dm_minus_ce": float(np.mean([gap for _, _, gap in members])),
        }
        for name, members in groups.items()
    }


def pooled(rows: dict[str, dict], names=None) -> dict:
    chosen = [rows[name] for name in names or rows]
    effects = [row["minus_better"] for row in chosen]
    return {
        **random_effects(effects, [row["variance"] for row in chosen]),
        "unweighted": unweighted_mean(effects),
    }


def main() -> None:
    rng = np.random.default_rng(0)
    study = {model: study_collections(system, rng) for model, system in DECISION_MODELS.items()}
    everywhere = all_collections(np.random.default_rng(12))
    weaker = [name for name, row in everywhere.items() if row["dm_minus_ce"] < -0.03]
    result = {
        "study": {
            model: {
                "per_collection": rows,
                "pooled": {scope: pooled(rows, names) for scope, names in STUDY_SCOPES.items()},
            }
            for model, rows in study.items()
        },
        "all_25": {"per_collection": everywhere, "pooled": pooled(everywhere)},
        "by_cutoff": {
            str(cutoff): pooled(everywhere, [name for name, row in everywhere.items() if row["dm_minus_ce"] >= -cutoff])
            for cutoff in CUTOFFS
        },
        "dm_more_than_0.03_below_ce": weaker,
        "of_these_selection_more_than_0.01_short": [
            name for name in weaker if everywhere[name]["minus_better"] < -0.01
        ],
    }
    save("hedge", result)

    rows = [
        (f"{model}, {scope}", x) for model, scopes in result["study"].items() for scope, x in scopes["pooled"].items()
    ]
    rows += [("OpenAI, all 25", result["all_25"]["pooled"])]
    rows += [(f"OpenAI, DM >= CE - {cutoff}", x) for cutoff, x in result["by_cutoff"].items()]
    table(
        "Selection minus the better of CE and DM alone",
        ["collections", "k", "estimate", "95% interval", "p (non-inferior at 0.01)", "unweighted"],
        [
            [
                scope,
                x["k"],
                f"{x['estimate']:+.3f}",
                f"[{x['interval'][0]:+.3f}, {x['interval'][1]:+.3f}]",
                f"{x['p_noninferior_0.01']:.4f}",
                f"{x['unweighted']['mean']:+.3f}",
            ]
            for scope, x in rows
        ],
    )
    short = result["of_these_selection_more_than_0.01_short"]
    print(f"selection is more than 0.01 short on {len(short)} of the {len(weaker)} collections where DM < CE - 0.03")


if __name__ == "__main__":
    main()
