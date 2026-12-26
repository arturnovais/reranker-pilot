"""Do the conclusions hold with a hosted re-ranker, a second cross-encoder, and open models as selectors?"""

import numpy as np

from reranker_pilot import pipelines
from reranker_pilot.collections import JUDGED_ONLY, NATIVE, NEAR_DUPLICATES, near_duplicates_on_regulation
from reranker_pilot.costs import HOSTED_PER_SEARCH_UNIT
from reranker_pilot.paths import EXPLORATION
from reranker_pilot.reporting import save, table
from reranker_pilot.scores import (
    CROSS_ENCODER,
    DECISION_MODELS,
    HOSTED,
    JEV,
    OPENAI,
    QWEN_RERANKER,
    compare,
    load_scores,
    read_scores,
)
from reranker_pilot.statistics import paired_randomization

SCORED_BY_HOSTED = {
    "regulation": {"native": NATIVE, "near duplicates": NEAR_DUPLICATES},
    "normastcu": {"native": NATIVE, "judged only": JUDGED_ONLY},
    "ulysses": {"native": NATIVE, "judged only": JUDGED_ONLY},
    "trecdl": {"native": NATIVE},
    "bsard": {"native": NATIVE},
}
SECOND_ORDERER = {"trecdl": NATIVE, "bsard": NATIVE, "normastcu": JUDGED_ONLY, "ulysses": JUDGED_ONLY}
OPEN_SELECTOR = ("regulation", "aneel", "trecdl", "bsard", "normastcu", "ulysses")


def hosted_alone(name: str, regime) -> dict:
    """The hosted re-ranker against the other rankers, on the queries that all of them scored."""
    main, hosted, jev = (
        compare(name, selector, orderer, regime)
        for selector, orderer in ((OPENAI, CROSS_ENCODER), (OPENAI, HOSTED), (JEV, CROSS_ENCODER))
    )
    ndcg = {
        "hosted": dict(zip(hosted.queries, hosted.ndcg(pipelines.cross_encoder))),
        "CE": dict(zip(main.queries, main.ndcg(pipelines.cross_encoder))),
        "OpenAI": dict(zip(main.queries, main.ndcg(pipelines.decision_model))),
        "Selection": dict(zip(main.queries, main.ndcg(pipelines.selection))),
        "Jev": dict(zip(jev.queries, jev.ndcg(pipelines.decision_model))),
    }
    queries = sorted(set.intersection(*(set(values) for values in ndcg.values())))
    values = {title: np.array([by_query[query] for query in queries]) for title, by_query in ndcg.items()}
    return {
        "queries": len(queries),
        "ndcg": {title: float(x.mean()) for title, x in values.items()},
        "p_of_hosted_against": {
            title: paired_randomization(values["hosted"], values[title]) for title in ("CE", "OpenAI", "Selection")
        },
    }


def hosted_cost(name: str) -> dict:
    stored = read_scores(name, HOSTED)
    searches = stored["cost"]["search_units"] / stored["cost"]["n_queries"]
    latency = [next(iter(stored["pairs"][query].values()))["latency"] for query in load_scores(name, HOSTED)]
    return {
        "searches_per_query": searches,
        "usd_per_1000_queries": 1000 * searches * HOSTED_PER_SEARCH_UNIT,
        "median_seconds": float(np.median(latency)),
    }


def with_orderer(name: str, selector: str, orderer: str, regime) -> dict:
    comparison = compare(name, selector, orderer, regime)
    alone = comparison.ndcg(pipelines.cross_encoder)
    selection, fusion = comparison.ndcg(pipelines.selection), comparison.ndcg(pipelines.fusion_sum)
    return {
        "orderer": float(alone.mean()),
        "selector": float(comparison.ndcg(pipelines.decision_model).mean()),
        "selection": float(selection.mean()),
        "p_selection": paired_randomization(selection, alone),
        "sum": float(fusion.mean()),
        "p_sum": paired_randomization(fusion, alone),
    }


def open_selector(name: str) -> dict:
    """An open 0.6B re-ranker accepts in place of the decision model; the same cross-encoder orders."""
    regime = near_duplicates_on_regulation(name)
    small, decision = compare(name, QWEN_RERANKER, regime=regime), compare(name, OPENAI, regime=regime)
    selected, reference = small.ndcg(pipelines.selection), decision.ndcg(pipelines.selection)
    return {
        "CE": float(small.ndcg(pipelines.cross_encoder).mean()),
        "open model": float(small.ndcg(pipelines.decision_model).mean()),
        "selection by the open model": float(selected.mean()),
        "accepted by the open model": float(small.accepted().mean()),
        "selection by OpenAI": float(reference.mean()),
        "accepted by OpenAI": float(decision.accepted().mean()),
        "p_against_ce": paired_randomization(selected, small.ndcg(pipelines.cross_encoder)),
        "p_against_selection_by_openai": paired_randomization(selected, reference),
    }


def main() -> None:
    hosted = {
        name: {
            **hosted_cost(name),
            "by_labels": {labels: hosted_alone(name, regime) for labels, regime in regimes.items()},
        }
        for name, regimes in SCORED_BY_HOSTED.items()
    }
    result = {
        "hosted_alone": hosted,
        "hosted_as_orderer": {
            name: {
                model: with_orderer(name, system, HOSTED, near_duplicates_on_regulation(name))
                for model, system in DECISION_MODELS.items()
            }
            for name in SCORED_BY_HOSTED
        },
        "qwen_as_orderer": {
            name: with_orderer(name, OPENAI, QWEN_RERANKER, regime) for name, regime in SECOND_ORDERER.items()
        },
        "qwen_as_selector": {name: open_selector(name) for name in OPEN_SELECTOR},
    }
    save("other_rankers", result, EXPLORATION)

    table(
        "The hosted re-ranker alone, nDCG@10",
        ["collection", "labels", "hosted", "CE", "p", "OpenAI", "Jev", "selection", "US$ per 1,000 queries"],
        [
            [
                name,
                labels,
                x["ndcg"]["hosted"],
                x["ndcg"]["CE"],
                x["p_of_hosted_against"]["CE"],
                x["ndcg"]["OpenAI"],
                x["ndcg"]["Jev"],
                x["ndcg"]["Selection"],
                row["usd_per_1000_queries"],
            ]
            for name, row in hosted.items()
            for labels, x in row["by_labels"].items()
        ],
    )
    table(
        "The hosted re-ranker orders what a decision model accepts",
        ["collection", "selector", "hosted alone", "selection", "p", "sum", "p"],
        [
            [name, model, x["orderer"], x["selection"], x["p_selection"], x["sum"], x["p_sum"]]
            for name, rows in result["hosted_as_orderer"].items()
            for model, x in rows.items()
        ],
    )
    table(
        "Qwen3-Reranker-0.6B orders what OpenAI accepts",
        ["collection", "Qwen3 alone", "selection", "p", "sum", "p"],
        [
            [name, x["orderer"], x["selection"], x["p_selection"], x["sum"], x["p_sum"]]
            for name, x in result["qwen_as_orderer"].items()
        ],
    )
    table(
        "Qwen3-Reranker-0.6B accepts, the cross-encoder orders",
        [
            "collection",
            "CE",
            "Qwen3 alone",
            "selection",
            "accepted",
            "selection by OpenAI",
            "accepted",
            "p against the CE",
        ],
        [
            [
                name,
                x["CE"],
                x["open model"],
                x["selection by the open model"],
                x["accepted by the open model"],
                x["selection by OpenAI"],
                x["accepted by OpenAI"],
                x["p_against_ce"],
            ]
            for name, x in result["qwen_as_selector"].items()
        ],
    )


if __name__ == "__main__":
    main()
