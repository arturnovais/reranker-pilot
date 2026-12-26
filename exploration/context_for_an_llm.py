"""Which passages should go to the LLM that writes the answer: always the first five, or those above a cut-off?

A second part asks whether a cut-off chosen on four collections works on the fifth, for each model whose score could
be cut. Tokens are estimated as characters divided by four.
"""

import json
from collections.abc import Callable
from functools import cache

import numpy as np

from reranker_pilot import pipelines
from reranker_pilot.collections import COMPLETED_ALL_SYSTEMS, NATIVE, NEAR_DUPLICATES
from reranker_pilot.labels import grades, judged
from reranker_pilot.paths import DERIVED, EXPLORATION
from reranker_pilot.pipelines import Candidates
from reranker_pilot.reporting import save, table
from reranker_pilot.scores import CROSS_ENCODER, HOSTED, JEV, OPENAI, QWEN_RERANKER, compare
from reranker_pilot.statistics import percentile_interval

SAMPLES = {
    "regulation": ("regulation", NEAR_DUPLICATES),
    "trecdl": ("trecdl", NATIVE),
    "bsard": ("bsard", NATIVE),
    "ulysses": ("ulysses", NATIVE),
    "normastcu": ("normastcu", NATIVE),
    "regulation, completed labels": ("regulation", COMPLETED_ALL_SYSTEMS),
}
PARTLY_JUDGED = ("ulysses", "normastcu")
MODELS = {
    "OpenAI": OPENAI,
    "Jev": JEV,
    "hosted": HOSTED,
    "Qwen3-Reranker-0.6B": QWEN_RERANKER,
    "CE": CROSS_ENCODER,
}
CUTOFFS = [percent / 100 for percent in range(50, 100)]
MOST = 5
USD_PER_MILLION_TOKENS = (0.30, 1.25, 3.0, 10.0)

Rule = Callable[[Candidates], list[str]]


def above(cutoff: float, most: int | None = None) -> Rule:
    """The passages with a probability at or above the cut-off, and at least one."""

    def rule(query: Candidates) -> list[str]:
        ranking = pipelines.decision_model(query)
        return [doc for doc in ranking if query.p[doc] >= cutoff][:most] or ranking[:1]

    return rule


RULES: dict[str, Rule] = {
    **{f"CE, first {k}": lambda query, k=k: pipelines.cross_encoder(query)[:k] for k in (3, 5, 10)},
    **{f"model, first {k}": lambda query, k=k: pipelines.decision_model(query)[:k] for k in (3, 5)},
    **{f"p >= {cutoff}": above(cutoff) for cutoff in (0.95, 0.9, 0.8, 0.5)},
    "p >= 0.9, at most 5": above(0.9, MOST),
}


@cache
def characters(name: str) -> dict[str, int]:
    return json.loads((DERIVED / f"passage_characters/{name}.json").read_text())


def sent_per_query(sample: str, system: str, rule: Rule) -> np.ndarray:
    """Passages, tokens, recall and precision per query. Precision skips unjudged passages if judgements are partial."""
    name, regime = SAMPLES[sample]
    labels = grades(name, regime.file)
    relevant_grade = min(2, max(grade for docs in labels.values() for grade in docs.values()))
    rows = []
    for query, candidates in compare(name, system).candidates.items():
        sent = rule(candidates)
        hits = {doc for doc in candidates.docs if labels[query].get(doc, 0) >= relevant_grade}
        known = [doc for doc in sent if name not in PARTLY_JUDGED or doc in judged(name).get(query, {})]
        rows.append(
            (
                len(sent),
                sum(characters(name)[doc] for doc in sent) / 4,
                len(hits & set(sent)) / len(hits) if hits else np.nan,
                np.mean([doc in hits for doc in known]) if known else np.nan,
            )
        )
    return np.array(rows)


def f1(rows: np.ndarray) -> float:
    recall, precision = np.nanmean(rows[:, 2]), np.nanmean(rows[:, 3])
    return float(2 * recall * precision / (recall + precision))


def summary(rows: np.ndarray) -> dict:
    return {
        **dict(zip(("passages", "tokens", "recall", "precision"), np.nanmean(rows, axis=0).tolist())),
        "f1": f1(rows),
    }


def rules_on(sample: str, system: str) -> dict:
    result = {}
    for title, rule in RULES.items():
        row = summary(sent_per_query(sample, system, rule))
        row["usd_per_1000_questions"] = {price: row["tokens"] * price / 1000 for price in USD_PER_MILLION_TOKENS}
        result[title] = row
    return result


def cutoff_from_the_others(system: str) -> dict:
    """The cut-off with the best mean F1 on the other collections, next to the best one for the collection itself."""
    names = [sample for sample in SAMPLES if "completed" not in sample]
    by_cutoff = {
        name: {cutoff: summary(sent_per_query(name, system, above(cutoff, MOST))) for cutoff in CUTOFFS}
        for name in names
    }
    result = {}
    for name in names:
        others = [by_cutoff[other] for other in names if other != name]
        transferred = max(CUTOFFS, key=lambda cutoff: np.mean([rows[cutoff]["f1"] for rows in others]))
        best = max(CUTOFFS, key=lambda cutoff: by_cutoff[name][cutoff]["f1"])
        result[name] = {
            "transferred": {"cutoff": transferred, **by_cutoff[name][transferred]},
            "best": {"cutoff": best, **by_cutoff[name][best]},
            "fixed at 0.9": by_cutoff[name][0.9],
        }
    return result


def against_ce(transfer: dict, rng: np.random.Generator, draws: int = 2000) -> dict:
    """F1 of OpenAI minus F1 of the cross-encoder, each with its transferred cut-off."""
    result = {}
    for name in transfer["OpenAI"]:
        openai, ce = (
            sent_per_query(name, MODELS[model], above(transfer[model][name]["transferred"]["cutoff"], MOST))
            for model in ("OpenAI", "CE")
        )
        picks = (rng.integers(0, len(ce), len(ce)) for _ in range(draws))
        result[name] = {
            "difference": f1(openai) - f1(ce),
            "interval": percentile_interval([f1(openai[pick]) - f1(ce[pick]) for pick in picks]),
        }
    return result


def main() -> None:
    rules = {
        model: {sample: rules_on(sample, MODELS[model]) for sample in SAMPLES} for model in ("OpenAI", "Jev", "hosted")
    }
    transfer = {model: cutoff_from_the_others(system) for model, system in MODELS.items()}
    difference = against_ce(transfer, np.random.default_rng(0))
    save(
        "context_for_an_llm",
        {"rules": rules, "cutoff_from_the_others": transfer, "openai_minus_ce": difference},
        EXPLORATION,
    )

    shown = ("CE, first 5", "p >= 0.9", "p >= 0.9, at most 5")
    table(
        "Tokens sent, share of the relevant passages sent, share of what is sent that is relevant (OpenAI)",
        ["collection", *shown],
        [
            [
                sample,
                *(
                    f"{rows[rule]['tokens']:,.0f}, {rows[rule]['recall']:.0%}, {rows[rule]['precision']:.0%}"
                    for rule in shown
                ),
            ]
            for sample, rows in rules["OpenAI"].items()
        ],
    )
    table(
        "Cut-off from the other collections: F1 (cut-off), and F1 with the best cut-off for the collection",
        ["model", *transfer["OpenAI"]],
        [
            [
                model,
                *(
                    f"{x['transferred']['f1']:.3f} ({x['transferred']['cutoff']:.2f}), {x['best']['f1']:.3f}"
                    for x in rows.values()
                ),
            ]
            for model, rows in transfer.items()
        ],
    )
    table(
        "F1 of OpenAI minus F1 of the cross-encoder",
        ["collection", "difference", "95% interval"],
        [[name, x["difference"], "{:+.3f} to {:+.3f}".format(*x["interval"])] for name, x in difference.items()],
    )


if __name__ == "__main__":
    main()
