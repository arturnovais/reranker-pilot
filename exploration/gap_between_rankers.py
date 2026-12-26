"""Does selection fall short when the decision model is much worse than the cross-encoder?

Meta-regression over 18 collections: the study and Tests 1 to 3, with the BRIGHT domains averaged into one.
"""

from typing import NamedTuple

import numpy as np
from scipy import stats

from reranker_pilot.collections import STUDY_NAMES, family, in_test
from reranker_pilot.paths import EXPLORATION
from reranker_pilot.pilot import Simulation
from reranker_pilot.reporting import save, table
from reranker_pilot.scores import compare
from reranker_pilot.statistics import percentile_interval

SMALLEST_VARIANCE = 1e-6


class Regression(NamedTuple):
    intercept: float
    slope: float
    intercept_se: float
    slope_se: float
    tau: float


def solve(design: np.ndarray, y: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Weighted least squares: coefficients and their unscaled covariance."""
    covariance = np.linalg.inv(design.T @ (design * weights[:, None]))
    return covariance @ design.T @ (weights * y), covariance


def regress(gap: np.ndarray, y: np.ndarray, variance: np.ndarray) -> Regression:
    """Random-effects regression on the gap, with the method of moments and the Hartung-Knapp standard error."""
    design = np.column_stack([np.ones(len(gap)), gap])
    freedom = len(y) - 2
    weights = 1 / variance
    coefficients, covariance = solve(design, y, weights)
    q = (weights * (y - design @ coefficients) ** 2).sum()
    trace = weights.sum() - np.trace(covariance @ design.T @ (design * weights[:, None] ** 2))
    between = max(0.0, (q - freedom) / trace)
    weights = 1 / (variance + between)
    coefficients, covariance = solve(design, y, weights)
    scale = max(1.0, (weights * (y - design @ coefficients) ** 2).sum() / freedom)
    errors = np.sqrt(scale * np.diag(covariance))
    return Regression(*map(float, (*coefficients, *errors, np.sqrt(between))))


def summary(gap: np.ndarray, y: np.ndarray, variance: np.ndarray) -> dict:
    fit = regress(gap, y, variance)
    quantile = stats.t.ppf(0.975, len(y) - 2)
    return {
        "intercept": fit.intercept,
        "intercept_interval": [
            fit.intercept - quantile * fit.intercept_se,
            fit.intercept + quantile * fit.intercept_se,
        ],
        "slope": fit.slope,
        "slope_interval": [fit.slope - quantile * fit.slope_se, fit.slope + quantile * fit.slope_se],
        "slope_p": float(2 * (1 - stats.t.cdf(abs(fit.slope / fit.slope_se), len(y) - 2))),
        "tau": fit.tau,
    }


def crossing_interval(gap, y, variance, rng: np.random.Generator, draws: int = 2000) -> tuple[float, float]:
    """Where the regression line crosses zero, over resamples of the collections with a positive slope."""
    crossings = []
    for _ in range(draws):
        sample = rng.integers(0, len(y), len(y))
        if len(set(sample)) < 4:
            continue
        fit = regress(gap[sample], y[sample], variance[sample])
        if fit.slope > 0:
            crossings.append(-fit.intercept / fit.slope)
    return percentile_interval(crossings)


def study_and_tests() -> dict[str, list[dict[str, np.ndarray]]]:
    """nDCG@10 per query and pipeline, for the collections of each family."""
    families: dict[str, list] = {}
    for name in STUDY_NAMES + in_test(1, 2, 3):
        families.setdefault(family(name), []).append(Simulation(compare(name)).ndcg)
    return families


def averaged(members: list[dict[str, np.ndarray]]) -> dict[str, float]:
    gaps = [ndcg["DM"].mean() - ndcg["CE"].mean() for ndcg in members]
    against = {
        "better": [ndcg["Selection"] - max(ndcg["CE"], ndcg["DM"], key=np.mean) for ndcg in members],
        "sum": [ndcg["Selection"] - ndcg["Sum"] for ndcg in members],
    }
    row = {"dm_minus_ce": float(np.mean(gaps))}
    for name, differences in against.items():
        row[f"minus_{name}"] = float(np.mean([x.mean() for x in differences]))
        row[f"minus_{name}_variance"] = float(sum(x.var(ddof=1) / len(x) for x in differences) / len(members) ** 2)
    return row


def slopes_on_different_halves(families: dict[str, list], rng: np.random.Generator, splits: int = 200) -> dict:
    """The gap from half of the queries and selection minus fusion from the other half, so that they share no noise."""
    slopes, statistics = [], []
    for _ in range(splits):
        rows = []
        for members in families.values():
            halves = []
            for ndcg in members:
                shuffled = rng.permutation(len(ndcg["CE"]))
                first, second = np.split(shuffled, [len(shuffled) // 2])
                difference = (ndcg["Selection"] - ndcg["Sum"])[second]
                gap = ndcg["DM"][first].mean() - ndcg["CE"][first].mean()
                halves.append((gap, difference.mean(), difference.var(ddof=1) / len(difference)))
            gaps, differences, variances = zip(*halves)
            rows.append((np.mean(gaps), np.mean(differences), sum(variances) / len(members) ** 2))
        gap, y, variance = np.array(rows).T
        weights = 1 / np.maximum(variance, SMALLEST_VARIANCE)
        design = np.column_stack([np.ones(len(gap)), gap])
        coefficients, covariance = solve(design, y, weights)
        scale = (weights * (y - design @ coefficients) ** 2).sum() / (len(y) - 2)
        slopes.append(coefficients[1])
        statistics.append(coefficients[1] / np.sqrt(scale * covariance[1, 1]))
    return {
        "mean_slope": float(np.mean(slopes)),
        "share_positive": float(np.mean(np.array(slopes) > 0)),
        "mean_t": float(np.mean(statistics)),
    }


def main() -> None:
    families = study_and_tests()
    rows = {name: averaged(members) for name, members in families.items()}
    gap, better, fusion = (
        np.array([row[key] for row in rows.values()]) for key in ("dm_minus_ce", "minus_better", "minus_sum")
    )
    better_variance, fusion_variance = (
        np.maximum([row[key] for row in rows.values()], SMALLEST_VARIANCE)
        for key in ("minus_better_variance", "minus_sum_variance")
    )
    against_fusion = summary(gap, fusion, fusion_variance)
    result = {
        "per_collection": rows,
        "selection_minus_better": summary(gap, better, better_variance),
        "selection_minus_sum": {
            **against_fusion,
            "crossing": -against_fusion["intercept"] / against_fusion["slope"],
            "crossing_interval": crossing_interval(gap, fusion, fusion_variance, np.random.default_rng(8)),
            "different_halves": slopes_on_different_halves(families, np.random.default_rng(11)),
        },
    }
    save("gap_between_rankers", result, EXPLORATION)

    table(
        "Effect of DM - CE on",
        ["difference", "slope", "95% interval", "p"],
        [
            [name, x["slope"], f"[{x['slope_interval'][0]:+.3f}, {x['slope_interval'][1]:+.3f}]", x["slope_p"]]
            for name, x in (
                ("selection - better ranker", result["selection_minus_better"]),
                ("selection - sum", result["selection_minus_sum"]),
            )
        ],
    )
    slope = result["selection_minus_sum"]["different_halves"]["mean_slope"]
    print(f"slope on different halves of the queries: {slope:.3f}")


if __name__ == "__main__":
    main()
