"""Paired tests, bootstrap intervals, multiple-testing correction and pooling over collections."""

import numpy as np
from scipy import stats


def paired_randomization(a: np.ndarray, b: np.ndarray, draws: int = 10000, seed: int = 0) -> float:
    """Two-sided p-value of the sign-flip test for the mean of a - b."""
    rng = np.random.default_rng(seed)
    differences = a - b
    observed = abs(differences.mean())
    signs = rng.choice([-1.0, 1.0], size=(draws, len(differences)))
    null = np.abs((signs * differences).mean(axis=1))
    return float((np.sum(null >= observed - 1e-12) + 1) / (draws + 1))


def verdict(a: np.ndarray, b: np.ndarray, alpha: float = 0.05) -> int:
    """1 when a is significantly above b, -1 when it is significantly below, 0 otherwise."""
    if paired_randomization(a, b) >= alpha:
        return 0
    return 1 if a.mean() > b.mean() else -1


def resamples(n: int, rng: np.random.Generator, draws: int = 2000) -> np.ndarray:
    return rng.integers(0, n, (draws, n))


def percentile_interval(values, level: float = 0.95) -> tuple[float, float]:
    tail = 100 * (1 - level) / 2
    low, high = np.percentile(values, [tail, 100 - tail])
    return float(low), float(high)


def bootstrap_interval(x: np.ndarray, rng: np.random.Generator | None = None, draws: int = 2000) -> tuple[float, float]:
    """95% percentile interval of the mean over queries."""
    rng = rng or np.random.default_rng(0)
    return percentile_interval(x[resamples(len(x), rng, draws)].mean(axis=1))


def holm(p_values: dict[str, float], alpha: float = 0.05) -> list[str]:
    """Names of the comparisons that survive Holm's correction, most significant first."""
    survivors = []
    for rank, name in enumerate(sorted(p_values, key=p_values.get)):
        if p_values[name] > alpha / (len(p_values) - rank):
            break
        survivors.append(name)
    return survivors


def random_effects(effects, variances) -> dict:
    """DerSimonian-Laird pooling with the Hartung-Knapp-Sidik-Jonkman standard error, never below the usual one."""
    y, v = np.array(effects), np.maximum(np.array(variances), 1e-8)
    k = len(y)
    weights = 1 / v
    fixed = (weights * y).sum() / weights.sum()
    q = (weights * (y - fixed) ** 2).sum()
    between = max(0.0, (q - (k - 1)) / (weights.sum() - (weights**2).sum() / weights.sum()))
    weights = 1 / (v + between)
    mean = (weights * y).sum() / weights.sum()
    se_usual = np.sqrt(1 / weights.sum())
    se = np.sqrt(max((weights * (y - mean) ** 2).sum() / (k - 1), 1.0) / weights.sum())
    half = stats.t.ppf(0.975, k - 1) * se
    half_prediction = stats.t.ppf(0.975, k - 2) * np.sqrt(between + se_usual**2)
    return {
        "k": k,
        "estimate": float(mean),
        "se": float(se),
        "interval": [float(mean - half), float(mean + half)],
        "prediction_interval": [float(mean - half_prediction), float(mean + half_prediction)],
        "tau": float(np.sqrt(between)),
        "i2": float(max(0, (q - (k - 1)) / q)) if q > 0 else 0.0,
        "p_noninferior_0.01": noninferiority(mean, se, k - 1),
    }


def noninferiority(mean: float, se: float, df: int, margin: float = 0.01) -> float:
    """One-sided p-value for the mean being above -margin."""
    return float(1 - stats.t.cdf((mean + margin) / se, df))


def unweighted_mean(effects) -> dict:
    y = np.array(effects)
    se = y.std(ddof=1) / np.sqrt(len(y))
    half = stats.t.ppf(0.975, len(y) - 1) * se
    return {"mean": float(y.mean()), "interval": [float(y.mean() - half), float(y.mean() + half)]}
