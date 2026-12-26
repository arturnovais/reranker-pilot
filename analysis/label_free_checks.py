"""RQ3: two attempts to decide on selection without labels, and what the first one recommended for Test 1."""

import json

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from reranker_pilot.collections import in_test, label, least_biased
from reranker_pilot.combinations import Combination, main_combinations, mean_bonus_elsewhere
from reranker_pilot.label_free import best_cutoff, estimated_advantage, other_decision_model, regret
from reranker_pilot.paths import ROOT
from reranker_pilot.reporting import save, table
from reranker_pilot.scores import (
    CROSS_ENCODER,
    DECISION_MODELS,
    DEEPSEEK,
    ORDERERS,
    SELECTORS,
    compare,
    is_scored,
)
from reranker_pilot.statistics import percentile_interval

FEATURES = ["shared top-10", "accepted", "queries with none accepted", "rank correlation", "hosted orderer"]
RECORDED = ROOT / "preregistration/previsoes_heldout.json"


def quality(gate: np.ndarray, gain: np.ndarray) -> dict:
    return {"accuracy": float(np.mean(gate == (gain >= 0))), "regret": regret(gate, gain)}


def leave_one_collection_out(estimate: np.ndarray, gain: np.ndarray, collection: np.ndarray) -> np.ndarray:
    gate = np.zeros(len(gain), bool)
    for name in set(collection):
        held_out = collection == name
        gate[held_out] = estimate[held_out] > best_cutoff(estimate[~held_out], gain[~held_out])
    return gate


def resampled_regret(policies: dict[str, np.ndarray], gain: np.ndarray, collection: np.ndarray) -> dict:
    """95% intervals of the regret when whole collections are resampled."""
    rng = np.random.default_rng(0)
    rows_of = {name: np.flatnonzero(collection == name) for name in sorted(set(collection))}
    samples: dict[str, list[float]] = {name: [] for name in policies}
    for _ in range(2000):
        rows = np.concatenate([rows_of[name] for name in rng.choice(list(rows_of), len(rows_of))])
        for name, gate in policies.items():
            samples[name].append(regret(gate[rows], gain[rows]))
    return {name: percentile_interval(values) for name, values in samples.items()}


def reference_for(combination: Combination, only: str | None) -> str | None:
    """The model whose probabilities serve as labels, when it scored the collection and is not the selector."""
    selector = SELECTORS[combination.selector]
    if only and selector not in DECISION_MODELS.values():
        return None
    reference = only or other_decision_model(selector)
    return reference if is_scored(combination.collection, reference) else None


def probabilities_as_labels(combinations: list[Combination], only_reference: str | None = None) -> dict:
    usable = [(item, reference_for(item, only_reference)) for item in combinations]
    usable = [(item, reference) for item, reference in usable if reference]
    chosen = [item for item, _ in usable]
    estimate = np.array(
        [
            estimated_advantage(item.collection, SELECTORS[item.selector], ORDERERS[item.orderer], reference)[0]
            for item, reference in usable
        ]
    )
    gain = np.array([item.gain for item in chosen])
    advantage = np.array([item.advantage for item in chosen])
    margin = np.array(mean_bonus_elsewhere(chosen))
    collection = np.array([item.collection for item in chosen])
    policies = {
        "always select": np.ones(len(gain), bool),
        "estimate >= 0": estimate >= 0,
        "estimate above a cut-off fitted elsewhere": leave_one_collection_out(estimate, gain, collection),
    }
    return {
        "combinations": len(gain),
        "correlation_with_true_advantage": float(np.corrcoef(estimate, advantage)[0, 1]),
        "policies": {name: quality(gate, gain) for name, gate in policies.items()}
        | {
            "estimate above minus the usual bonus": quality(estimate > -margin, gain),
            "true advantage above minus the usual bonus": quality(advantage > -margin, gain),
        },
        "regret_intervals": resampled_regret(policies, gain, collection),
        "cutoff_on_all": best_cutoff(estimate, gain),
        "rows": [
            {**item.key, "estimate": float(value), "advantage": item.advantage, "gain": item.gain}
            for item, value in zip(chosen, estimate)
        ],
    }


def score_statistics(combination: Combination) -> list[float]:
    shared, accepted, correlation = [], [], []
    comparison = compare(combination.collection, SELECTORS[combination.selector], ORDERERS[combination.orderer])
    for candidates in comparison.candidates.values():
        p, c = [candidates.p[doc] for doc in candidates.docs], list(candidates.c.values())
        by_c = sorted(candidates.docs, key=candidates.c.get, reverse=True)[:10]
        by_r = sorted(candidates.docs, key=candidates.r.get, reverse=True)[:10]
        shared.append(len(set(by_c) & set(by_r)) / 10)
        accepted.append(sum(value >= 0.9 for value in p))
        constant = len(set(p)) == 1 or len(set(c)) == 1
        correlation.append(0.0 if constant else spearmanr(p, c).statistic)
    none_accepted = np.mean([count == 0 for count in accepted])
    hosted = float(combination.orderer == "hosted")
    return [float(np.mean(shared)), float(np.mean(accepted)), float(none_accepted), float(np.mean(correlation)), hosted]


def classifier(combinations: list[Combination]) -> dict:
    """Logistic regression on statistics of the scores, tested on collections it was not fitted on."""
    features = np.array([score_statistics(item) for item in combinations])
    gain = np.array([item.gain for item in combinations])
    collection = np.array([item.collection for item in combinations])
    gate = np.zeros(len(gain), bool)
    for name in sorted(set(collection)):
        held_out = collection == name
        model = make_pipeline(StandardScaler(), LogisticRegression()).fit(features[~held_out], gain[~held_out] >= 0)
        gate[held_out] = model.predict(features[held_out])
    return {
        "combinations": len(gain),
        "classifier": quality(gate, gain),
        "always select": quality(np.ones(len(gain), bool), gain),
        "never select": quality(np.zeros(len(gain), bool), gain),
        "correlation_with_gain": {
            name: float(np.corrcoef(features[:, column], gain)[0, 1]) for column, name in enumerate(FEATURES)
        },
    }


def recommendations_for_test_1(cutoff: float) -> list[dict]:
    rows = []
    for name in in_test(1):
        for model, selector in DECISION_MODELS.items():
            estimate, queries = estimated_advantage(name, selector, CROSS_ENCODER, other_decision_model(selector))
            rows.append(
                {
                    "collection": name,
                    "selector": model,
                    "queries": queries,
                    "estimate": estimate,
                    "accepted": float(compare(name, selector).accepted().mean()),
                    "select": estimate > cutoff,
                }
            )
    return rows


def same_as_recorded(cutoff: float, rows: list[dict]) -> bool:
    """Compare with the file that was hashed before any label of Test 1 was read."""
    recorded = json.loads(RECORDED.read_text())
    return np.isclose(cutoff, recorded["theta"]) and all(
        np.isclose(row["estimate"], old["a_hat"]) and row["select"] == old["P1_gate"]
        for row, old in zip(rows, recorded["pipelines"], strict=True)
    )


def main() -> None:
    combinations = main_combinations(least_biased)
    by_estimate = probabilities_as_labels(combinations)
    test_1 = recommendations_for_test_1(by_estimate["cutoff_on_all"])
    result = {
        "probabilities_as_labels": {
            "least biased labels": by_estimate,
            "native labels": probabilities_as_labels(main_combinations()),
            "least biased labels, DeepSeek as reference": probabilities_as_labels(combinations, DEEPSEEK),
        },
        "score_statistics": classifier(combinations),
        "test_1": test_1,
        "test_1_same_as_recorded": bool(same_as_recorded(by_estimate["cutoff_on_all"], test_1)),
    }
    save("label_free_checks", result)
    statistics = result["score_statistics"]
    table(
        "Deciding without labels whether to use selection",
        ["check", "accuracy", "regret"],
        [
            [f"probabilities as labels, {name}", row["accuracy"], f"{row['regret']:.4f}"]
            for name, row in by_estimate["policies"].items()
        ]
        + [
            [f"score statistics, {name}", statistics[name]["accuracy"], f"{statistics[name]['regret']:.4f}"]
            for name in ("classifier", "always select", "never select")
        ],
    )
    table(
        f"Recommendation for Test 1 (cut-off {by_estimate['cutoff_on_all']:.3f})",
        ["collection", "selector", "estimate", "recommendation"],
        [
            [label(row["collection"]), row["selector"], row["estimate"], "select" if row["select"] else "do not select"]
            for row in test_1
        ],
    )
    print(f"\nSame as the predictions recorded before the test: {result['test_1_same_as_recorded']}")


if __name__ == "__main__":
    main()
