"""RQ3: a pilot whose queries are graded by the LLM judge instead of by the native labels."""

import numpy as np

from reranker_pilot.collections import label
from reranker_pilot.judges import flat, judge_grades, pilot_pool, pilot_queries
from reranker_pilot.labels import grades
from reranker_pilot.pilot import (
    FIXED_POLICIES,
    OPTIONS,
    PILOT_SIZE,
    Choice,
    Policy,
    Simulation,
    mean_and_worst,
    pilot,
    simulate,
)
from reranker_pilot.reporting import save, table
from reranker_pilot.scores import CROSS_ENCODER, OPENAI, Comparison, load_scores

HUMAN, JUDGE = "Pilot, native labels", "Pilot, LLM judge"


def grades_of_the_pilot(name: str) -> dict[str, dict[str, int]]:
    """TREC DL also has grades requested by `completed_pools`, which this pilot would not have."""
    available = flat(judge_grades(name))
    labels: dict[str, dict[str, int]] = {}
    for query, doc in pilot_pool(name) & available.keys():
        labels.setdefault(query, {})[doc] = available[query, doc]
    return labels


def simulation(name: str, labels: dict[str, dict[str, int]]) -> Simulation:
    """Only the queries whose documents the judge graded."""
    sampled = {query: labels.get(query, {}) for query in pilot_queries()[name]}
    return Simulation(Comparison(load_scores(name, CROSS_ENCODER), load_scores(name, OPENAI), sampled))


def judged_pilot(judged: Simulation) -> Policy:
    """Choose on the judge's grades; `simulate` scores the choice with the native labels."""
    return lambda _, order: Choice(judged.best(order[:PILOT_SIZE]), PILOT_SIZE)


def main() -> None:
    rng = np.random.default_rng(9)
    per_collection, same_choice = {}, []
    for name in pilot_queries():
        native, judged = simulation(name, grades(name)), simulation(name, grades_of_the_pilot(name))
        outcomes = simulate(native, {HUMAN: pilot(), JUDGE: judged_pilot(judged), **FIXED_POLICIES}, rng)
        same_choice += [
            human.pipeline == machine.pipeline
            for human, machine in zip(outcomes[HUMAN].choices, outcomes[JUDGE].choices)
        ]
        everything = np.arange(native.size)
        per_collection[name] = {
            "shortfall": {policy: float(np.mean(outcome.shortfall)) for policy, outcome in outcomes.items()},
            "best_pipeline": {"native": native.best(everything), "judge": judged.best(everything)},
        }
    policies = [HUMAN, JUDGE, *FIXED_POLICIES]
    summary = {
        policy: mean_and_worst({name: row["shortfall"][policy] for name, row in per_collection.items()})
        for policy in policies
    }
    save(
        "pilot_judge",
        {"policies": summary, "same_choice": float(np.mean(same_choice)), "per_collection": per_collection},
    )
    table(
        f"Shortfall over {len(per_collection)} collections, up to 100 queries each",
        ["policy", "mean", "worst", "worst collection"],
        [[policy, row["mean"], row["worst"], label(row["worst_collection"])] for policy, row in summary.items()],
    )
    print(f"\nBoth pilots choose the same of the {len(OPTIONS)} pipelines in {np.mean(same_choice):.0%} of the draws")
    failures = {name: row["shortfall"][JUDGE] for name, row in per_collection.items() if row["shortfall"][JUDGE] > 0.05}
    print("The judge's pilot loses more than 0.05 on:", ", ".join(f"{label(n)} ({v:.2f})" for n, v in failures.items()))


if __name__ == "__main__":
    main()
