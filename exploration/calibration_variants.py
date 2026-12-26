"""How well calibrated is every scored model against human labels, and can its scores be repaired?

Two repairs are tried: logistic scaling learned on the labels of the other three collections, and, without labels, a
monotone map from the cross-encoder's score to the decision model's probability.
"""

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from exploration.accepted_set import relevance
from reranker_pilot.metrics import auroc, calibration_error
from reranker_pilot.paths import EXPLORATION
from reranker_pilot.pipelines import THRESHOLD
from reranker_pilot.reporting import save, table
from reranker_pilot.scores import (
    CROSS_ENCODER,
    DEEPSEEK,
    HOSTED,
    JEV,
    OPENAI,
    QWEN_LLM,
    QWEN_RERANKER,
    is_scored,
    load_scores,
)
from reranker_pilot.statistics import percentile_interval

HUMAN_LABELLED = ("trecdl", "ulysses", "normastcu", "bsard")
MODELS = {
    "OpenAI": OPENAI,
    "Jev": JEV,
    "CE": CROSS_ENCODER,
    "hosted": HOSTED,
    "Qwen3-Reranker-0.6B": QWEN_RERANKER,
    "Qwen3.5-4B": QWEN_LLM,
    "DeepSeek V4 Flash": DEEPSEEK,
}
REPEATED_RUNS = {"Jev, second run": f"{JEV}-rep1", "Jev, third run": f"{JEV}-rep2"}
WITH_INTERVALS = ("OpenAI", "CE", "hosted")
REPAIRED = ("OpenAI", "Jev", "CE", "hosted")
DRAWS = 1000

Pairs = dict[str, list[tuple[str, bool]]]


def labelled_pairs(name: str) -> Pairs:
    """Candidates with a known relevance, per query."""
    pairs = {
        query: [(doc, relevant) for doc in scores.p if (relevant := relevance(name, query, doc)) is not None]
        for query, scores in load_scores(name, CROSS_ENCODER).items()
    }
    return {query: docs for query, docs in pairs.items() if docs}


def scored_by(name: str, system: str, pairs: Pairs) -> Pairs:
    scores = load_scores(name, system)
    covered = {
        query: [(doc, relevant) for doc, relevant in docs if doc in scores[query].p]
        for query, docs in pairs.items()
        if query in scores
    }
    return {query: docs for query, docs in covered.items() if docs}


def by_query(name: str, system: str, pairs: Pairs) -> list[np.ndarray]:
    """One array of (probability, relevant) rows per query."""
    scores = load_scores(name, system)
    return [np.array([(scores[query].p[doc], relevant) for doc, relevant in docs]) for query, docs in pairs.items()]


def quality(rows: np.ndarray) -> dict:
    p, relevant = rows.T
    return {
        "pairs": len(rows),
        "calibration_error": calibration_error(p, relevant),
        "brier": float(np.mean((p - relevant) ** 2)),
        "auroc": auroc(p, relevant),
        "irrelevant_accepted": float(np.mean(p[relevant == 0] >= THRESHOLD)),
    }


def intervals(queries: list[np.ndarray], rng: np.random.Generator) -> dict:
    """95% intervals over resamples of the queries."""
    errors, areas = [], []
    for _ in range(DRAWS):
        rows = np.concatenate([queries[i] for i in rng.choice(len(queries), len(queries))])
        errors.append(calibration_error(*rows.T))
        areas.append(auroc(*rows.T))
    return {"calibration_error": percentile_interval(errors), "auroc": percentile_interval(areas)}


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p)).reshape(-1, 1)


def scaled_on_the_others(rows: dict[str, np.ndarray]) -> dict[str, float]:
    """Calibration error of each collection after logistic scaling learned on the other three."""
    errors = {}
    for name, (p, relevant) in ((name, own.T) for name, own in rows.items()):
        others = np.concatenate([rows[other] for other in rows if other != name])
        model = LogisticRegression().fit(logit(others[:, 0]), others[:, 1])
        errors[name] = calibration_error(model.predict_proba(logit(p))[:, 1], relevant)
    return errors


def mapped_without_labels(name: str, rng: np.random.Generator) -> dict:
    """The map is learned on half of the queries and applied to the other half."""
    ce, dm = load_scores(name, CROSS_ENCODER), load_scores(name, OPENAI)
    queries = sorted(ce.keys() & dm.keys())
    rng.shuffle(queries)
    learn, test = queries[: len(queries) // 2], queries[len(queries) // 2 :]
    learned = np.array(
        [(ce[query].p[doc], dm[query].p[doc]) for query in learn for doc in ce[query].p if doc in dm[query].p]
    )
    mapping = IsotonicRegression(out_of_bounds="clip").fit(*learned.T)
    pairs = [
        (ce[query].p[doc], dm[query].p[doc], relevant)
        for query in test
        for doc in ce[query].p
        if doc in dm[query].p and (relevant := relevance(name, query, doc)) is not None
    ]
    c, p, relevant = np.array(pairs).T
    return {
        "pairs": len(pairs),
        "CE": calibration_error(c, relevant),
        "CE, mapped": calibration_error(mapping.predict(c), relevant),
        "OpenAI": calibration_error(p, relevant),
    }


def main() -> None:
    interval_rng = np.random.default_rng(0)
    every_pair, same_pairs, with_intervals = {}, {}, {}
    common_rows = {title: {} for title in REPAIRED}
    for name in HUMAN_LABELLED:
        pairs = labelled_pairs(name)
        available = {title: system for title, system in (MODELS | REPEATED_RUNS).items() if is_scored(name, system)}
        covered = {title: scored_by(name, system, pairs) for title, system in available.items()}
        rows = {title: by_query(name, system, covered[title]) for title, system in available.items()}
        every_pair[name] = {title: quality(np.concatenate(queries)) for title, queries in rows.items()}
        with_intervals[name] = {title: intervals(rows[title], interval_rng) for title in WITH_INTERVALS}

        common = pairs
        for title in (title for title in MODELS if title in available):
            common = scored_by(name, available[title], common)
        shared = {
            title: np.concatenate(by_query(name, available[title], common)) for title in MODELS if title in available
        }
        same_pairs[name] = {title: quality(values) for title, values in shared.items()}
        for title in REPAIRED:
            common_rows[title][name] = shared[title]

    map_rng = np.random.default_rng(0)
    result = {
        "pairs_of_each_model": every_pair,
        "intervals": with_intervals,
        "same_pairs": same_pairs,
        "scaled_on_the_other_collections": {title: scaled_on_the_others(rows) for title, rows in common_rows.items()},
        "mapped_without_labels": {name: mapped_without_labels(name, map_rng) for name in HUMAN_LABELLED},
    }
    save("calibration_variants", result, EXPLORATION)

    table(
        "ECE and AUROC on the pairs that every model scored",
        ["collection", "pairs", *MODELS],
        [
            [
                name,
                row["CE"]["pairs"],
                *(
                    f"{row[title]['calibration_error']:.3f}, {row[title]['auroc']:.3f}" if title in row else ""
                    for title in MODELS
                ),
            ]
            for name, row in same_pairs.items()
        ],
    )
    table(
        "ECE before and after scaling learned on the other collections",
        ["model", *HUMAN_LABELLED],
        [
            [
                title,
                *(
                    f"{same_pairs[name][title]['calibration_error']:.3f} -> {errors[name]:.3f}"
                    for name in HUMAN_LABELLED
                ),
            ]
            for title, errors in result["scaled_on_the_other_collections"].items()
        ],
    )
    table(
        "ECE of the cross-encoder mapped to the decision model without labels",
        ["collection", "CE", "CE, mapped", "OpenAI"],
        [[name, row["CE"], row["CE, mapped"], row["OpenAI"]] for name, row in result["mapped_without_labels"].items()],
    )


if __name__ == "__main__":
    main()
