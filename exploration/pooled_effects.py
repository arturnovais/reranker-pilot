"""How much of the pooled result depends on what is compared, on the labels, and on which collections are pooled?

Human-labelled collections only. The regime called "judged only" scores the two collections with shallow pools,
NormasTCU and Ulysses, on their judged documents. The label-free policy uses selection where the check of
`analysis.label_free_checks` recommends it and the cross-encoder elsewhere.
"""

import numpy as np

from analysis.label_free_checks import leave_one_collection_out
from reranker_pilot import pipelines
from reranker_pilot.collections import HUMAN_LABELLED, JUDGED_ONLY, NATIVE, in_test
from reranker_pilot.paths import EXPLORATION
from reranker_pilot.reporting import load, save, table
from reranker_pilot.scores import DECISION_MODELS, Comparison, compare
from reranker_pilot.statistics import noninferiority, percentile_interval, random_effects, resamples

SHALLOW = ("normastcu", "ulysses")
REGIMES = {
    "native": lambda name: NATIVE,
    "judged only": lambda name: JUDGED_ONLY if name in SHALLOW else NATIVE,
}
MARGIN = 0.01
MARGINS = (0.005, 0.01, 0.02)
PIPELINES = {
    "CE": pipelines.cross_encoder,
    "DM": pipelines.decision_model,
    "Selection": pipelines.selection,
    "Sum": pipelines.fusion_sum,
    "RRF": pipelines.fusion_rrf,
}


def variance(x: np.ndarray) -> float:
    """Of the mean. The floor keeps a collection where two pipelines almost coincide from taking all the weight."""
    return max(float(x.var(ddof=1) / len(x)), 1e-7)


def pooled(effects: dict[str, tuple[float, float]]) -> dict:
    result = random_effects(*zip(*effects.values()))
    margins = {margin: noninferiority(result["estimate"], result["se"], result["k"] - 1, margin) for margin in MARGINS}
    return {**result, "p_noninferior": margins}


def label_free_choices() -> dict[tuple[str, str], bool]:
    """Whether the label-free check recommends selection, per collection and decision model, with native labels."""
    rows = load("label_free_checks")["probabilities_as_labels"]["native labels"]["rows"]
    estimate, gain, collection = (np.array([row[key] for row in rows]) for key in ("estimate", "gain", "collection"))
    gate = leave_one_collection_out(estimate, gain, collection)
    return {
        (row["collection"], row["selector"]): bool(select)
        for row, select in zip(rows, gate)
        if row["orderer"] == "cross-encoder"
    }


def one_sided_bound(difference: np.ndarray, rng: np.random.Generator) -> float:
    """95% lower bound of the mean."""
    return percentile_interval(difference[resamples(len(difference), rng, 5000)].mean(axis=1), 0.90)[0]


def by_comparison(system: str, regime_of, recommended: dict[str, bool], rng: np.random.Generator) -> dict:
    """Selection against the cross-encoder, the decision model, and the better of the two."""
    differences: dict[str, dict[str, np.ndarray]] = {"CE": {}, "better": {}, "DM": {}}
    for name in HUMAN_LABELLED:
        comparison = compare(name, system, regime=regime_of(name))
        ce, dm, selection = (comparison.ndcg(PIPELINES[title]) for title in ("CE", "DM", "Selection"))
        better = ce if ce.mean() >= dm.mean() else dm
        for against, baseline in (("CE", ce), ("better", better), ("DM", dm)):
            differences[against][name] = selection - baseline
    lower = {
        name: {against: one_sided_bound(differences[against][name], rng) for against in differences}
        for name in HUMAN_LABELLED
    }
    against_ce = differences["CE"]
    return {
        **{
            f"minus {against}": {
                "pooled": pooled({name: (float(x.mean()), variance(x)) for name, x in by_name.items()}),
                "noninferior_on": [name for name in by_name if lower[name][against] > -MARGIN],
            }
            for against, by_name in differences.items()
        },
        "label-free policy minus CE": pooled(
            {name: (float(x.mean()) if recommended[name] else 0.0, variance(x)) for name, x in against_ce.items()}
        ),
        "minus CE, leaving one out": {
            left_out: pooled(
                {name: (float(x.mean()), variance(x)) for name, x in against_ce.items() if name != left_out}
            )
            for left_out in HUMAN_LABELLED
        },
    }


def minus_better(comparison: Comparison, rng: np.random.Generator) -> dict[str, tuple[float, float]]:
    """Every pipeline minus the better of the two rankers, which each resample picks again."""
    ndcg = {title: comparison.ndcg(pipeline) for title, pipeline in PIPELINES.items()}
    index = resamples(len(comparison), rng)
    better = np.maximum(ndcg["CE"][index].mean(axis=1), ndcg["DM"][index].mean(axis=1))
    observed = max(ndcg["CE"].mean(), ndcg["DM"].mean())
    return {
        title: (float(values.mean() - observed), float((values[index].mean(axis=1) - better).var(ddof=1)))
        for title, values in ndcg.items()
    }


def with_new_collections(system: str, tests: tuple[int, ...], rng: np.random.Generator) -> dict:
    """The 8 human-labelled collections of the study and those of the first tests."""
    names = HUMAN_LABELLED + in_test(*tests)
    better, ce = {}, {}
    for name in names:
        comparison = compare(name, system)
        better[name] = minus_better(comparison, rng)["Selection"]
        gain = comparison.ndcg(pipelines.selection) - comparison.ndcg(pipelines.cross_encoder)
        ce[name] = (float(gain.mean()), variance(gain))
    return {"minus better": pooled(better), "minus CE": pooled(ce)}


def severity(system: str, rng: np.random.Generator) -> dict:
    """Test 1 asked for selection within 0.022 of the better ranker: would other pipelines have passed?"""
    rows = {name: minus_better(compare(name, system), rng) for name in in_test(1)}
    return {
        "per_collection": {name: {title: effect for title, (effect, _) in row.items()} for name, row in rows.items()},
        "pooled": {
            title: pooled({name: row[title] for name, row in rows.items()}) for title in ("Selection", "Sum", "RRF")
        },
    }


def main() -> None:
    choices = label_free_choices()
    rng = np.random.default_rng(0)
    study = {
        labels: {
            model: by_comparison(system, regime_of, {name: choices[name, model] for name in HUMAN_LABELLED}, rng)
            for model, system in DECISION_MODELS.items()
        }
        for labels, regime_of in REGIMES.items()
    }
    extended = {}
    for title, tests in {"with Test 1": (1,), "with Tests 1 and 3": (1, 3)}.items():
        rng = np.random.default_rng(1)
        extended[title] = {model: with_new_collections(system, tests, rng) for model, system in DECISION_MODELS.items()}
    rng = np.random.default_rng(2)
    test_1 = {model: severity(system, rng) for model, system in DECISION_MODELS.items()}
    save(
        "pooled_effects", {"study": study, "with_new_collections": extended, "severity_of_test_1": test_1}, EXPLORATION
    )

    rows = [
        (f"{labels}, {model}", title, x.get("pooled", x))
        for labels, models in study.items()
        for model, scopes in models.items()
        for title, x in scopes.items()
        if "leaving" not in title
    ]
    rows += [
        (f"native, {model}, {title}", scope, x)
        for title, models in extended.items()
        for model, scopes in models.items()
        for scope, x in scopes.items()
    ]
    table(
        "Selection, pooled over the human-labelled collections",
        ["labels, model", "comparison", "k", "estimate", "95% interval", "p"],
        [
            [
                setting,
                title,
                x["k"],
                x["estimate"],
                "{:+.3f} to {:+.3f}".format(*x["interval"]),
                x["p_noninferior_0.01"],
            ]
            for setting, title, x in rows
        ],
    )
    table(
        "Test 1: difference to the better ranker",
        ["model", "collection", *PIPELINES],
        [[model, name, *row.values()] for model, x in test_1.items() for name, row in x["per_collection"].items()],
    )


if __name__ == "__main__":
    main()
