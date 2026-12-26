"""Outcome of every prediction registered in preregistration/ for Tests 1 to 7."""

import json

import numpy as np

from reranker_pilot.collections import in_test
from reranker_pilot.paths import ROOT
from reranker_pilot.pilot import FIXED_POLICIES, PIPELINES, Outcomes, Simulation, hedge, pilot, simulate
from reranker_pilot.reporting import save
from reranker_pilot.scores import DECISION_MODELS, Comparison, compare
from reranker_pilot.statistics import noninferiority, random_effects, resamples

REGISTERED_PREDICTIONS = ROOT / "preregistration/previsoes_heldout.json"
PILOT_POLICIES = {**FIXED_POLICIES, "Pilot": pilot()}


def ndcg_of_pipelines(comparison: Comparison) -> dict[str, np.ndarray]:
    return {name: comparison.ndcg(pipeline) for name, pipeline in PIPELINES.items()}


def mean_and_error(x: np.ndarray) -> tuple[float, float]:
    return x.mean(), x.var(ddof=1) / len(x)


def test_1() -> dict:
    """P1: a label-free choice loses less than always selecting. P2: selection is a hedge. P3: it stays near the DM."""
    registered = json.loads(REGISTERED_PREDICTIONS.read_text())["pipelines"]
    rows = []
    for prediction in registered:
        model = "Jev" if prediction["selector"] == "Jev" else "OpenAI"
        ndcg = ndcg_of_pipelines(compare(prediction["collection"], DECISION_MODELS[model]))
        means = {name: values.mean() for name, values in ndcg.items()}
        gain = means["Selection"] - means["CE"]
        minus_better = means["Selection"] - max(means["CE"], means["DM"])
        rows.append(
            {
                "collection": prediction["collection"],
                "selector": model,
                "gain_over_ce": float(gain),
                "minus_better": float(minus_better),
                "P1_recommends_selection": prediction["P1_gate"],
                "P1_loss": 0.0 if prediction["P1_gate"] == bool(gain >= 0) else abs(float(gain)),
                "always_select_loss": max(0.0, -float(gain)),
                "P2": bool(minus_better >= -0.022),
                "P3": bool(means["Selection"] - means["DM"] >= -0.005),
            }
        )
    return {
        "pipelines": rows,
        "P1": sum(row["P1_loss"] for row in rows) < sum(row["always_select_loss"] for row in rows),
        "P2": {model: all(row["P2"] for row in rows if row["selector"] == model) for model in DECISION_MODELS},
        "P3": all(row["P3"] for row in rows),
    }


def pilot_on_selection(gain: np.ndarray, rng: np.random.Generator, draws: int = 500) -> dict:
    """How often 20 labelled queries give the right sign of the gain of selection."""
    helps = gain.mean() >= 0
    decisions = [gain[rng.choice(len(gain), 20, replace=False)].mean() >= 0 for _ in range(draws)]
    right = float(np.mean([decision == helps for decision in decisions]))
    return {"right": right, "loss": (1 - right) * abs(float(gain.mean()))}


def test_2() -> dict:
    """H1: non-inferior to the better ranker. H2: non-inferior to the sum. H3: better than the cross-encoder."""
    rng = np.random.default_rng(5)
    result = {}
    for model, system in DECISION_MODELS.items():
        differences = {"H1": [], "H2": [], "H3": []}
        shares, pilots = {}, {}
        for name in in_test(2):
            comparison = compare(name, system)
            ndcg = ndcg_of_pipelines(comparison)
            differences["H1"].append(hedge(ndcg, rng))
            differences["H2"].append(mean_and_error(ndcg["Selection"] - ndcg["Sum"]))
            differences["H3"].append(mean_and_error(ndcg["Selection"] - ndcg["CE"]))
            shares[name] = comparison.accepted_share()
            pilots[name] = pilot_on_selection(ndcg["Selection"] - ndcg["CE"], rng)
        pooled = {key: random_effects(*zip(*values)) for key, values in differences.items()}
        above_ce = noninferiority(pooled["H3"]["estimate"], pooled["H3"]["se"], pooled["H3"]["k"] - 1, margin=0)
        result[model] = {
            "H1": {**pooled["H1"], "pass": pooled["H1"]["p_noninferior_0.01"] < 0.05},
            "H2": {
                **pooled["H2"],
                "pass": bool(pooled["H2"]["p_noninferior_0.01"] < 0.05 and np.mean(list(shares.values())) <= 0.3),
            },
            "H3": {**pooled["H3"], "p_above_ce": above_ce, "pass": above_ce < 0.05},
            "accepted_share": shares,
            "pilot_on_selection": pilots,
        }
    return result


def test_3() -> dict:
    """N1: non-inferior to the better ranker. N2: non-inferior to the sum. Both on one collection, by bootstrap."""
    rng = np.random.default_rng(7)
    result = {}
    for model, system in DECISION_MODELS.items():
        ndcg = ndcg_of_pipelines(compare("nq", system))
        index = resamples(len(ndcg["CE"]), rng, draws=5000)
        selection, ce, dm = (ndcg[name][index].mean(axis=1) for name in ("Selection", "CE", "DM"))
        better = max(ndcg["CE"].mean(), ndcg["DM"].mean())
        differences = {
            "N1": (ndcg["Selection"].mean() - better, selection - np.maximum(ce, dm)),
            "N2": (
                (ndcg["Selection"] - ndcg["Sum"]).mean(),
                (ndcg["Selection"] - ndcg["Sum"])[index].mean(axis=1),
            ),
        }
        result[model] = {
            key: {
                "difference": float(observed),
                "lower_bound": float(np.percentile(resampled, 5)),
                "p_noninferior": float(np.mean(resampled <= -0.01)),
                "pass": bool(np.percentile(resampled, 5) > -0.01),
            }
            for key, (observed, resampled) in differences.items()
        }
    return result


def pilot_outcome(simulation: Simulation, outcomes: dict[str, Outcomes]) -> dict:
    chosen = outcomes["Pilot"]
    return {
        **{name: float(np.mean(outcome.shortfall)) for name, outcome in outcomes.items()},
        "p95_single_pilot": float(np.percentile(chosen.shortfall, 95)),
        "single_pilot_more_than_0.02_short": float(np.mean(np.array(chosen.shortfall) > 0.02)),
        "ce_share": float(np.mean([simulation.ce_share[choice.pipeline] for choice in chosen.choices])),
    }


def pilot_test(test: int) -> dict:
    """Tests 4 and 5: the mean shortfall of a 20-query pilot is at most 0.01 on each collection."""
    rng = np.random.default_rng(10)
    result = {}
    for model, system in DECISION_MODELS.items():
        rows = {}
        for name in in_test(test):
            simulation = Simulation(compare(name, system))
            rows[name] = pilot_outcome(simulation, simulate(simulation, PILOT_POLICIES, rng))
        result[model] = {"collections": rows, "pass": all(row["Pilot"] <= 0.01 for row in rows.values())}
    return result


def test_6() -> dict:
    """H1: the cross-encoder alone falls short. H2, H3: pilots of 20 and 10 queries do not. H4: selection is a hedge."""
    rng = np.random.default_rng(22)
    policies = {**FIXED_POLICIES, "Pilot, 20 queries": pilot(20), "Pilot, 10 queries": pilot(10)}
    rows = {}
    for name in in_test(6):
        simulation = Simulation(compare(name))
        outcomes = simulate(simulation, policies, rng, scored_after=30)
        means = {pipeline: values.mean() for pipeline, values in simulation.ndcg.items()}
        shortfall = {policy: float(np.mean(outcome.shortfall)) for policy, outcome in outcomes.items()}
        minus_better = float(means["Selection"] - max(means["CE"], means["DM"]))
        rows[name] = {
            "shortfall": shortfall,
            "selection_minus_better": minus_better,
            "H1": shortfall["CE always"] > 0.01,
            "H2": shortfall["Pilot, 20 queries"] <= 0.01,
            "H3": shortfall["Pilot, 10 queries"] <= 0.015,
            "H4": minus_better >= -0.01,
        }
    return {"collections": rows, **{key: all(row[key] for row in rows.values()) for key in ("H1", "H2", "H3", "H4")}}


def test_7() -> dict:
    """H1: a hedge where the DM is at most 0.03 weaker. H2: not where it is weaker. H3: the pilot is safe everywhere."""
    rng = np.random.default_rng(7)
    rows = {}
    for name in in_test(7):
        simulation = Simulation(compare(name))
        effect, variance = hedge(simulation.ndcg, rng)
        outcomes = simulate(simulation, PILOT_POLICIES, rng)
        rows[name] = {
            "dm_minus_ce": float(simulation.ndcg["DM"].mean() - simulation.ndcg["CE"].mean()),
            "selection_minus_better": effect,
            "variance": variance,
            "shortfall": {policy: float(np.mean(outcome.shortfall)) for policy, outcome in outcomes.items()},
        }
    close = [name for name, row in rows.items() if row["dm_minus_ce"] >= -0.03]
    weaker = [name for name in rows if name not in close]
    pooled = random_effects(
        [rows[name]["selection_minus_better"] for name in close], [rows[name]["variance"] for name in close]
    )
    return {
        "collections": rows,
        "H1": {"collections": close, **pooled, "pass": pooled["p_noninferior_0.01"] < 0.05},
        "H2": {
            "collections": weaker,
            "pass": all(rows[name]["selection_minus_better"] < -0.01 for name in weaker),
        },
        "H3": {"pass": all(row["shortfall"]["Pilot"] <= 0.01 for row in rows.values())},
    }


def outcome_lines(result: dict) -> list[str]:
    word = {True: "passed", False: "failed"}
    one, two, three, six, seven = (result[f"test {n}"] for n in (1, 2, 3, 6, 7))
    lines = [f"Test 1: P1 {word[one['P1']]}, P3 {word[one['P3']]}"]
    lines += [f"Test 1, {model}: P2 {word[passed]}" for model, passed in one["P2"].items()]
    lines += [
        f"Test 2, {model}: " + ", ".join(f"{key} {word[x[key]['pass']]}" for key in ("H1", "H2", "H3"))
        for model, x in two.items()
    ]
    lines += [
        f"Test 3, {model}: " + ", ".join(f"{key} {word[x[key]['pass']]}" for key in ("N1", "N2"))
        for model, x in three.items()
    ]
    for number in (4, 5):
        for model, x in result[f"test {number}"].items():
            shortfall = ", ".join(f"{name} {row['Pilot']:+.4f}" for name, row in x["collections"].items())
            lines.append(f"Test {number}, {model}: pilot {word[x['pass']]} ({shortfall})")
    for name, row in six["collections"].items():
        verdicts = ", ".join(f"{key} {word[row[key]]}" for key in ("H1", "H2", "H3", "H4"))
        lines.append(f"Test 6, {name}: {verdicts} (CE always {row['shortfall']['CE always']:+.4f})")
    verdicts = ", ".join(f"{key} {word[seven[key]['pass']]}" for key in ("H1", "H2", "H3"))
    lines.append(f"Test 7: {verdicts} (H1 p = {seven['H1']['p_noninferior_0.01']:.3f})")
    return lines + [
        f"Test 7, {name}: pilot {row['shortfall']['Pilot']:+.4f}, CE always {row['shortfall']['CE always']:+.4f}"
        for name, row in seven["collections"].items()
    ]


def main() -> None:
    result = {
        "test 1": test_1(),
        "test 2": test_2(),
        "test 3": test_3(),
        "test 4": pilot_test(4),
        "test 5": pilot_test(5),
        "test 6": test_6(),
        "test 7": test_7(),
    }
    save("preregistered_tests", result)
    print("\n".join(outcome_lines(result)))


if __name__ == "__main__":
    main()
