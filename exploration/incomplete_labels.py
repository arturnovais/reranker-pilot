"""How much can missing judgements change a comparison? Bounds, and a shallow pool on more collections and pipelines."""

import math

import numpy as np

from reranker_pilot import pipelines
from reranker_pilot.labels import grades, judged, publishes_irrelevant
from reranker_pilot.metrics import ndcg
from reranker_pilot.paths import EXPLORATION
from reranker_pilot.reporting import save, table
from reranker_pilot.scores import ORDERERS, SELECTORS, Comparison, compare
from reranker_pilot.statistics import paired_randomization

PARTLY_JUDGED = ("ulysses", "normastcu", "juristcu", "regulation", "trecdl")
DEPTHS = (5, 10, 15)
COMPARED = {"DM": pipelines.decision_model, "Selection": pipelines.selection}


def discount(ranking: list[str], doc: str) -> float:
    return 1 / math.log2(ranking.index(doc) + 2) if doc in ranking[:10] else 0.0


def bounds(name: str) -> dict:
    """DM minus CE when every unjudged document of a top-10 gets the grade that favours one of the two."""
    comparison = compare(name)
    known = judged(name) if publishes_irrelevant(name) else grades(name)
    highest = max(grade for docs in grades(name).values() for grade in docs.values())
    ce, dm = comparison.rankings(pipelines.cross_encoder), comparison.rankings(pipelines.decision_model)
    differences = {"native": [], "lowest": [], "highest": []}
    for query in comparison.queries:
        labels = comparison.labels[query]
        unjudged = [doc for doc in {*ce[query][:10], *dm[query][:10]} if doc not in known.get(query, {})]
        helps_dm = {doc: discount(dm[query], doc) - discount(ce[query], doc) for doc in unjudged}
        cases = {
            "native": labels,
            "lowest": labels | {doc: highest for doc, help in helps_dm.items() if help < 0},
            "highest": labels | {doc: highest for doc, help in helps_dm.items() if help > 0},
        }
        for case, completed in cases.items():
            differences[case].append(ndcg(dm[query], completed) - ndcg(ce[query], completed))
    return {case: float(np.mean(values)) for case, values in differences.items()}


def against_orderer(comparison: Comparison, labels: dict, known: dict | None = None) -> dict:
    """Gain of each pipeline over the orderer. With `known`, the other documents leave the rankings."""

    def scores(pipeline) -> np.ndarray:
        rankings = comparison.rankings(pipeline)
        if known is not None:
            rankings = {query: [doc for doc in docs if doc in known[query]] for query, docs in rankings.items()}
        return np.array([ndcg(rankings[query], labels[query]) for query in comparison.queries])

    baseline = scores(pipelines.cross_encoder)
    return {
        title: {
            "gain": float((scores(pipeline) - baseline).mean()),
            "p": paired_randomization(scores(pipeline), baseline),
        }
        for title, pipeline in COMPARED.items()
    }


def first_documents(comparison: Comparison, depth: int) -> dict[str, set[str]]:
    return {query: set(candidates.docs[:depth]) for query, candidates in comparison.candidates.items()}


def within(labels: dict, kept: dict[str, set[str]]) -> dict:
    return {query: {doc: grade for doc, grade in labels[query].items() if doc in docs} for query, docs in kept.items()}


def shallow_pool(name: str) -> dict:
    """These collections publish only relevant documents, so a pooled one without a grade counts as irrelevant."""
    comparison = compare(name)
    result = {"all labels": against_orderer(comparison, comparison.labels)}
    for depth in DEPTHS:
        pooled = first_documents(comparison, depth)
        labels = within(comparison.labels, pooled)
        result[f"first {depth}"] = {
            "native": against_orderer(comparison, labels),
            "judged only": against_orderer(comparison, labels, pooled),
        }
    return result


def judged_shares() -> dict:
    """Share of each top-10 that a shallow pool of TREC DL judges."""
    comparison = compare("trecdl")
    shares = {}
    for depth in DEPTHS:
        pooled = within(judged("trecdl"), first_documents(comparison, depth))
        shares[f"first {depth}"] = {
            title: float(
                np.mean(
                    [
                        np.mean([doc in pooled[query] for doc in docs[:10]])
                        for query, docs in comparison.rankings(pipeline).items()
                    ]
                )
            )
            for title, pipeline in (("CE", pipelines.cross_encoder), ("DM", pipelines.decision_model))
        }
    return shares


def decisions_on_a_shallow_pool() -> dict:
    """Does the pool change the decision to select, for each selector and orderer on TREC DL?"""
    gains = {}
    for orderer, orderer_system in ORDERERS.items():
        for selector, selector_system in SELECTORS.items():
            if "generic" in selector:
                continue
            comparison = compare("trecdl", selector_system, orderer_system)
            row = {"all labels": against_orderer(comparison, comparison.labels)["Selection"]["gain"]}
            for depth in DEPTHS:
                pooled = within(judged("trecdl"), first_documents(compare("trecdl"), depth))
                pooled = {query: pooled[query] for query in comparison.queries}
                row[f"first {depth}, native"] = against_orderer(comparison, pooled)["Selection"]["gain"]
                row[f"first {depth}, judged only"] = against_orderer(comparison, pooled, pooled)["Selection"]["gain"]
            gains[f"{selector} -> {orderer}"] = row
    changed = {}
    for labels in next(iter(gains.values())):
        wrong = [row["all labels"] for row in gains.values() if (row["all labels"] >= 0) != (row[labels] >= 0)]
        changed[labels] = {"changed": len(wrong), "lost": float(np.abs(wrong).sum() / len(gains))}
    return {"gain_of_selection": gains, "changed_decisions": changed}


def main() -> None:
    result = {
        "bounds": {name: bounds(name) for name in PARTLY_JUDGED},
        "shallow_pool": {name: shallow_pool(name) for name in ("trec-covid", "nfcorpus")},
        "judged_share_of_top_10": judged_shares(),
        "decisions": decisions_on_a_shallow_pool(),
    }
    save("incomplete_labels", result, EXPLORATION)

    table(
        "DM minus CE, whatever the grades of the unjudged documents",
        ["collection", "lowest", "native labels", "highest"],
        [[name, row["lowest"], row["native"], row["highest"]] for name, row in result["bounds"].items()],
    )
    table(
        "DM minus CE with the labels of the first documents of the first stage",
        ["collection", "pool", "native", "p", "judged only", "p"],
        [
            [
                name,
                pool,
                row["native"]["DM"]["gain"],
                row["native"]["DM"]["p"],
                row["judged only"]["DM"]["gain"],
                row["judged only"]["DM"]["p"],
            ]
            for name, rows in result["shallow_pool"].items()
            for pool, row in rows.items()
            if pool != "all labels"
        ],
    )
    table(
        "Decisions to select that change on TREC DL, of 10",
        ["labels", "changed", "mean nDCG@10 lost"],
        [
            [labels, row["changed"], f"{row['lost']:.4f}"]
            for labels, row in result["decisions"]["changed_decisions"].items()
        ],
    )


if __name__ == "__main__":
    main()
