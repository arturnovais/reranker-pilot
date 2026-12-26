"""Does an acceptance threshold chosen on other collections work on a new one? Each collection is left out in turn."""

import numpy as np

from reranker_pilot import pipelines
from reranker_pilot.collections import STUDY_NAMES, in_test
from reranker_pilot.pilot import hedge
from reranker_pilot.reporting import save, table
from reranker_pilot.scores import JEV, OPENAI, compare
from reranker_pilot.statistics import paired_randomization, random_effects

THRESHOLDS = [percent / 100 for percent in range(30, 100)]
HELD_OUT = in_test(1, 2)


def best_threshold(names: list[str], system: str) -> float:
    """The threshold with the highest mean nDCG@10 of selection over the collections."""
    return max(
        THRESHOLDS,
        key=lambda t: np.mean([compare(name, system).ndcg(pipelines.selection, threshold=t).mean() for name in names]),
    )


def at_threshold(name: str, system: str, threshold: float, rng: np.random.Generator) -> dict:
    comparison = compare(name, system)
    arms = {
        "CE": comparison.ndcg(pipelines.cross_encoder),
        "DM": comparison.ndcg(pipelines.decision_model),
        "Selection": comparison.ndcg(pipelines.selection, threshold=threshold),
    }
    effect, variance = hedge(arms, rng)
    return {
        "threshold": threshold,
        "ce": float(arms["CE"].mean()),
        "selection": float(arms["Selection"].mean()),
        "p": paired_randomization(arms["Selection"], arms["CE"]),
        "minus_better": effect,
        "variance": variance,
    }


def pooled(rows: dict[str, dict]) -> dict:
    return random_effects([row["minus_better"] for row in rows.values()], [row["variance"] for row in rows.values()])


def leave_one_out(system: str, rng: np.random.Generator) -> dict:
    study = {}
    for name in STUDY_NAMES:
        others = [other for other in STUDY_NAMES if other != name]
        study[name] = at_threshold(name, system, best_threshold(others, system), rng)
    overall = best_threshold(STUDY_NAMES, system)
    held_out = {name: at_threshold(name, system, overall, rng) for name in HELD_OUT}
    significant = {name: row for name, row in study.items() if row["p"] < 0.05}
    return {
        "study": study,
        "wins": [name for name, row in significant.items() if row["selection"] > row["ce"]],
        "losses": [name for name, row in significant.items() if row["selection"] < row["ce"]],
        "minus_better_pooled": pooled(study),
        "threshold_on_all_13": overall,
        "held_out": held_out,
        "held_out_minus_better_pooled": pooled(held_out),
    }


def main() -> None:
    rng = np.random.default_rng(6)
    result = {"Jev": leave_one_out(JEV, rng), "OpenAI": leave_one_out(OPENAI, rng)}
    save("thresholds", result)
    for model, outcome in result.items():
        thresholds = sorted({row["threshold"] for row in outcome["study"].values()})
        wins, losses = len(outcome["wins"]), len(outcome["losses"])
        table(
            f"{model}: thresholds {thresholds}; {wins} wins and {losses} losses against the CE",
            ["collection", "threshold", "CE", "selection", "p"],
            [
                [name, f"{row['threshold']:.2f}", row["ce"], row["selection"], row["p"]]
                for name, row in outcome["study"].items()
            ],
        )


if __name__ == "__main__":
    main()
