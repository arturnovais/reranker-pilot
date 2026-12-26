"""Draw the five figures of the paper from the results in results/analysis."""

import matplotlib.pyplot as plt
import numpy as np

from reranker_pilot.collections import COLLECTIONS, label
from reranker_pilot.paths import FIGURES
from reranker_pilot.reporting import load

COLUMN_WIDTH = 2.95
GREY, BLUE, ORANGE, GREEN = "#9a9a9a", "#1f5fa8", "#d95f02", "#2a9d5c"
STYLE = {
    "backend": "pdf",
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "legend.fontsize": 7,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
}


def write(figure: plt.Figure, name: str) -> None:
    FIGURES.mkdir(exist_ok=True)
    figure.savefig(FIGURES / f"{name}.pdf", metadata={"CreationDate": None})
    plt.close(figure)
    print(f"wrote figures/{name}.pdf")


def label_with_test(name: str) -> str:
    test = 2 if name == "bright" else COLLECTIONS[name].test
    return f"{label(name)} (T{test})" if test else label(name)


def draw_advantage(axis: plt.Axes, rows: np.ndarray, advantage: list[float]) -> None:
    axis.barh(rows, advantage, color=[ORANGE if value > 0 else "0.25" for value in advantage], height=0.62)
    axis.axvline(0, color="0.5", lw=0.6)
    axis.set_xlim(-0.27, 0.16)
    axis.set_xticks([-0.2, -0.1, 0, 0.1], ["\u22120.2", "", "0", "0.1"])
    axis.set_xlabel("(a) DM $-$ CE")


def draw_shortfall(axis: plt.Axes, rows: np.ndarray, names: list[str]) -> None:
    policies = load("pilot_policies")
    fixed = {"ms": 3.4, "mew": 0.8, "alpha": 0.8, "zorder": 3, "ls": "none"}
    styles = {
        "CE always": {"label": "CE always", "marker": "o", "color": "black", "mfc": "white", **fixed},
        "Selection always": {"label": "selection always", "marker": "D", "color": BLUE, **fixed},
        "Sum always": {"label": "sum always", "marker": "s", "color": GREY, **fixed},
        "Pilot, 20 queries": {
            "label": "20-query pilot",
            "marker": "*",
            "color": GREEN,
            **fixed,
            "ms": 6.0,
            "alpha": 1,
            "zorder": 5,
        },
    }
    for policy, style in styles.items():
        axis.plot([max(policies[policy]["per_collection"][name], 0) for name in names], rows, **style)
    axis.axvline(0, color="0.5", lw=0.6)
    axis.axvspan(0, 0.01, color=BLUE, alpha=0.15, lw=0)
    axis.set_xlim(-0.012, 0.272)
    axis.set_xticks([0, 0.1, 0.2])
    axis.set_xlabel("(b) shortfall")


def teaser() -> None:
    """Figure 1: no ranker wins everywhere, every fixed pipeline fails somewhere, the pilot does not."""
    advantage = {name: row["dm_minus_ce"] for name, row in load("hedge")["all_25"]["per_collection"].items()}
    names = sorted(advantage, key=advantage.get, reverse=True)
    rows = np.arange(len(names))[::-1]
    figure, (left, right) = plt.subplots(
        1,
        2,
        figsize=(COLUMN_WIDTH, 0.128 * len(names) + 0.95),
        sharey=True,
        layout="constrained",
        gridspec_kw={"width_ratios": [1, 1.25]},
    )
    draw_advantage(left, rows, [advantage[name] for name in names])
    left.set_yticks(rows, [label_with_test(name) for name in names], fontsize=7.2)
    draw_shortfall(right, rows, names)
    figure.legend(
        *right.get_legend_handles_labels(),
        frameon=False,
        loc="outside upper center",
        ncol=2,
        fontsize=7.4,
        handletextpad=0.2,
        columnspacing=0.9,
    )
    write(figure, "teaser")


def calibration() -> None:
    """Figure 2: share of relevant pairs against the probability given by each decision model."""
    judged = load("calibration")["judged_candidates"]
    styles = {
        "trecdl": {"label": "TREC DL", "ls": "-", "marker": "o", "color": "black"},
        "ulysses": {"label": "Ulysses-RF", "ls": "--", "marker": "^", "color": ORANGE},
        "normastcu": {"label": "NormasTCU", "ls": ":", "marker": "s", "color": BLUE},
    }
    figure, axes = plt.subplots(1, 2, figsize=(COLUMN_WIDTH, 2.0), sharey=True, layout="constrained")
    for axis, (model, title) in zip(axes, {"OpenAI": "OpenAI model", "Jev": "Jev"}.items()):
        axis.plot([0, 1], [0, 1], color="0.6", lw=0.6)
        axis.axvspan(0.9, 1.0, color=BLUE, alpha=0.18, lw=0)
        for name, style in styles.items():
            bins = [entry for entry in judged[name][model]["reliability"] if entry["pairs"] >= 10]
            probability = [entry["mean_probability"] for entry in bins]
            axis.plot(probability, [entry["share_relevant"] for entry in bins], lw=1.1, ms=2.8, clip_on=False, **style)
        axis.set_title(title, pad=2)
        axis.set(xlim=(0, 1), ylim=(0, 1), xticks=[0, 0.5, 0.9], xlabel="$p$ (bin mean)")
    axes[0].set_ylabel("share relevant")
    figure.legend(
        *axes[0].get_legend_handles_labels(),
        frameon=False,
        loc="outside lower center",
        ncol=3,
        handlelength=2.0,
        columnspacing=1.0,
    )
    write(figure, "calibration")


def budget() -> None:
    """Figure 3: gain over the cross-encoder against the share of candidates it scores."""
    result = load("budget_quality")
    curves = {name: np.array(points) * [100, 1] for name, points in result["curves"].items()}
    # Without any accepted candidate selection is the decision model alone, the left end of its curve.
    selection = np.vstack([curves["DM alone"], curves["selection"]])
    default = curves["selection"][result["thresholds"].index(0.9)]
    figure, axis = plt.subplots(figsize=(COLUMN_WIDTH, 2.6), layout="constrained")
    axis.axhline(0, color="0.5", lw=0.6)
    axis.plot(*selection.T, color=BLUE, lw=1.4, marker="o", ms=2.2, label="selection ($\\tau$ from 0.999 to 0.2)")
    axis.plot([selection[-1, 0], 100], [selection[-1, 1], 0], color=BLUE, lw=0.9, ls=":")
    axis.plot(*default, "D", color=BLUE, ms=4.4, ls="none", label="selection, $\\tau=0.9$")
    axis.plot(*curves["truncation"].T, color=GREY, lw=1.1, ls="--", label="truncation")
    axis.plot(*curves["uncertain band"].T, "v", color="0.3", ms=4.2, label="uncertain band")
    axis.plot(*curves["all but confident rejects"].T, "s", color="0.3", ms=4.2, label="all but confident rejects")
    axis.plot(*curves["DM alone"].T, "^", color=ORANGE, ms=4.5, label="DM alone")
    axis.plot(100, 0, "o", mfc="white", mec="black", mew=0.9, ms=4.2, label="CE alone")
    axis.set(xlim=(-3, 103), xlabel="candidates sent to the cross-encoder (%)")
    axis.set(ylim=(-0.07, 0.04), ylabel="gain over the CE (nDCG@10)")
    figure.legend(
        frameon=False, loc="outside lower center", ncol=2, handlelength=1.4, columnspacing=0.8, handletextpad=0.3
    )
    write(figure, "budget")


def pilot_budget() -> None:
    """Figure 4: labelling effort of the pilots against their shortfall."""
    policies = load("pilot_budget")["policies"]
    sizes = [5, 10, 15, 20, 30]
    fixed = [policies[f"Pilot, {size} queries"] for size in sizes]
    judgements = [policy["judgements"] for policy in fixed]
    worst = [policy["worst"] for policy in fixed]
    percentile = [policy["p95_single_pilot"] for policy in fixed]
    bound = [0.14 / np.sqrt(np.e * size) for size in sizes]
    figure, axis = plt.subplots(figsize=(COLUMN_WIDTH, 2.45), layout="constrained")
    line = {"color": GREEN, "ms": 3.5}
    axis.plot(judgements, worst, "o-", lw=1.2, label="fixed pilot, worst collection", **line)
    axis.plot(judgements, percentile, "o--", mfc="white", lw=1.0, label="fixed pilot, 95th percentile", **line)
    axis.plot(judgements, bound, ":", color="0.35", lw=1.2, label="Prop. 1 bound, per pair")
    for size, x, y in zip(sizes, judgements, worst):
        below = {"textcoords": "offset points", "xytext": (0, -9), "ha": "center"}
        axis.annotate(f"{size}q", (x, y), fontsize=7.2, color="0.3", **below)
    adaptive = {
        "Sequential halving": ("s", "sequential halving (worst)"),
        "Racing": ("^", "racing (worst)"),
        "Epsilon-good": ("v", "$\\varepsilon$-good (worst)"),
    }
    for name, (marker, text) in adaptive.items():
        axis.plot(policies[name]["judgements"], policies[name]["worst"], marker, color="0.25", ms=4, label=text)
    axis.set(xlim=(40, 440), xlabel="judgements per pilot (pooled top-10)")
    axis.set(ylim=(0, 0.07), ylabel="shortfall (nDCG@10)")
    figure.legend(
        frameon=False,
        loc="outside lower center",
        ncol=2,
        handlelength=1.6,
        columnspacing=0.6,
        handletextpad=0.4,
        labelspacing=0.25,
    )
    write(figure, "pilot_budget")


def regime_label(collection: str, regime: str) -> str:
    native = {"regulation": "native (single gold)", "juristcu": "native (15 judged/q)"}
    text = native.get(collection, "native (unjudged = 0)") if regime == "native" else regime
    return f"{'TREC DL' if collection == 'trecdl' else label(collection)}: {text}"


def regimes() -> None:
    """Figure 5: the decision model against the cross-encoder under different labels of the same collection."""
    figure, axis = plt.subplots(figsize=(COLUMN_WIDTH, 2.55), layout="constrained")
    ticks: dict[str, float] = {}
    y = 0.0
    for collection, by_regime in load("label_regimes")["dm_minus_ce"].items():
        for regime, row in by_regime.items():
            low, high = row["interval"]
            significant = low > 0 or high < 0
            color = "black" if significant else GREY
            axis.plot([low, high], [y, y], color=color, lw=1.1)
            axis.plot(row["gain"], y, "o", color=color, mfc=color if significant else "white", ms=3.8, mew=0.9)
            ticks[regime_label(collection, regime)] = y
            y -= 1
        y -= 0.6
    axis.axvline(0, color="0.5", lw=0.6)
    axis.set_yticks(list(ticks.values()), list(ticks))
    axis.set_xticks([-0.1, 0, 0.1])
    axis.set_xlabel("DM alone $-$ CE (nDCG@10)", x=0.40)
    axis.plot([], [], "o", color="black", ms=3.8, label="significant")
    axis.plot([], [], "o", color=GREY, mfc="white", ms=3.8, label="not significant")
    figure.legend(
        *axis.get_legend_handles_labels(),
        frameon=False,
        loc="outside lower center",
        ncol=2,
        handletextpad=0.2,
        columnspacing=1.2,
    )
    write(figure, "regimes")


def main() -> None:
    plt.rcParams.update(STYLE)
    for draw in (teaser, calibration, budget, pilot_budget, regimes):
        draw()


if __name__ == "__main__":
    main()
