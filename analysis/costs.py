"""Table 6 and the cost paragraph: money and time per query, break-even use of the GPU, and end-to-end pipelines."""

import json

import numpy as np

from reranker_pilot import pipelines
from reranker_pilot.collections import NATIVE, Regime, label, least_biased
from reranker_pilot.costs import (
    H100_SECONDS_PER_PAIR,
    HOSTED_PER_SEARCH_UNIT,
    JEV_PER_TOKEN,
    L4_SECONDS_PER_PAIR,
    OPENAI_PER_TOKEN,
    gemini_cost,
    h100_cost,
    l4_cost,
)
from reranker_pilot.paths import CASCADES
from reranker_pilot.reporting import save, table
from reranker_pilot.scores import GEMINI_LISTWISE, HOSTED, JEV, OPENAI, compare, read_scores

UTILISATIONS = (1.0, 0.5, 0.2, 0.1)
END_TO_END = ["trecdl", "bsard", "regulation", "normastcu", "ulysses"]
PRICE = {JEV: JEV_PER_TOKEN, OPENAI: OPENAI_PER_TOKEN}
SETTINGS = {
    "Jev": (JEV, least_biased),
    "Jev, native labels": (JEV, lambda name: NATIVE),
    "OpenAI": (OPENAI, least_biased),
}
SELECTION = "selection"
GENERATIVE = "selection, then a generative LLM on the top-10"
ADAPTIVE = "selection, and the generative LLM only when nothing is accepted"


def decision_tokens(collection: str, system: str, queries: list[str]) -> float:
    """Input tokens per query of scoring every candidate."""
    pairs = read_scores(collection, system)["pairs"]
    return float(
        np.mean([sum(pair.get("tokens", 0) for pair in pairs[query].values()) for query in queries if query in pairs])
    )


def decision_latency(collection: str, system: str, queries: list[str]) -> float:
    """Median over queries of the slowest of the parallel calls."""
    pairs = read_scores(collection, system)["pairs"]
    return float(np.median([max(pair.get("latency") or 0 for pair in pairs[query].values()) for query in queries]))


def hosted_latency(stored: dict, queries: list[str]) -> float:
    calls = (next(iter(stored["pairs"][query].values())) for query in queries if query in stored["pairs"])
    return float(np.median([call["latency"] for call in calls]))


def hosted_cost(stored: dict) -> float:
    return stored["cost"]["search_units"] / stored["cost"]["n_queries"] * HOSTED_PER_SEARCH_UNIT


def per_1000_queries(fixed: float, pairs: float = 0, gpu_cost=l4_cost) -> dict[str, float]:
    return {str(u): 1000 * (fixed + gpu_cost(pairs, u)) for u in UTILISATIONS}


def regulation_table() -> dict[str, dict]:
    """Table 6: 30 candidates per query on Regulation-BR."""
    comparison = compare("regulation", JEV)
    queries, pairs = comparison.queries, float(comparison.list_lengths().mean())
    accepted = float(comparison.accepted().mean())
    jev = decision_tokens("regulation", JEV, queries) * JEV_PER_TOKEN
    openai = decision_tokens("regulation", OPENAI, queries) * OPENAI_PER_TOKEN
    hosted = read_scores("regulation", HOSTED)
    listwise = read_scores("regulation", GEMINI_LISTWISE)["cost"]
    generative = gemini_cost(listwise["prompt_tokens"], listwise["output_tokens"]) / listwise["n_queries"]
    jev_latency = decision_latency("regulation", JEV, queries)
    rows = {
        "CE, H100": (per_1000_queries(0, pairs, h100_cost), pairs * H100_SECONDS_PER_PAIR),
        "CE, L4": (per_1000_queries(0, pairs), pairs * L4_SECONDS_PER_PAIR),
        "Jev, pointwise": (per_1000_queries(jev), jev_latency),
        "OpenAI, pointwise": (per_1000_queries(openai), decision_latency("regulation", OPENAI, queries)),
        "Cohere Rerank 4 Pro": (per_1000_queries(hosted_cost(hosted)), hosted_latency(hosted, queries)),
        "Gemini, listwise": (per_1000_queries(generative), listwise["latency_p50"]),
        "Jev selection, CE on L4": (per_1000_queries(jev, accepted), jev_latency + accepted * L4_SECONDS_PER_PAIR),
        "Jev selection, CE on H100": (
            per_1000_queries(jev, accepted, h100_cost),
            jev_latency + accepted * H100_SECONDS_PER_PAIR,
        ),
    }
    return {
        system: {"usd_per_1000_queries": cost, "seconds": float(seconds)} for system, (cost, seconds) in rows.items()
    }


def break_even(system: str, gpu_cost) -> float:
    """GPU utilisation below which selection is cheaper than the cross-encoder on every candidate, on Regulation-BR."""
    comparison = compare("regulation", system)
    avoided_pairs = float((comparison.list_lengths() - comparison.accepted()).mean())
    return gpu_cost(avoided_pairs) / (decision_tokens("regulation", system, comparison.queries) * PRICE[system])


def average_break_even(rows: dict[str, dict]) -> float:
    """The same on the average of several collections, from their costs on a fully busy GPU."""
    ce, decisions, selection = (rows[system]["usd_per_1000_queries"]["1.0"] for system in ("CE", "DM", SELECTION))
    return (ce - (selection - decisions)) / decisions


def end_to_end(name: str, system: str, regime: Regime) -> dict[str, dict]:
    """Quality, cost on an L4 and latency of whole pipelines. Decisions are priced as those of Jev."""
    stored = json.loads((CASCADES / f"{name}{'-jev' if system == JEV else ''}.json").read_text())
    queries, reordered, calls = stored["qids"], stored["runs"]["sel+gemini"], stored["gemini"]["sel+gemini"]
    comparison = compare(name, system, regime=regime)
    chosen = np.isin(comparison.queries, queries)
    selection = comparison.rankings(pipelines.selection)
    generative = {**selection, **comparison.condensed(reordered)}
    nothing_accepted = {query for query in queries if stored["n_sel"][query] == 0}
    adaptive = {query: (generative if query in nothing_accepted else selection)[query] for query in selection}

    pairs = float(comparison.list_lengths()[chosen].mean())
    accepted = float(comparison.accepted()[chosen].mean())
    decision = decision_tokens(name, JEV, queries) * JEV_PER_TOKEN
    decision_seconds = decision_latency(name, system, queries)
    generation = float(np.mean([gemini_cost(call["in"], call["out"]) for call in calls.values()]))
    generation_seconds = float(np.median([call["latency"] for call in calls.values() if call["latency"]]))
    share = len(nothing_accepted) / len(queries)
    hosted = read_scores(name, HOSTED)
    hosted_rankings = compare(name, HOSTED, regime=regime)
    hosted_ndcg = hosted_rankings.ndcg(pipelines.decision_model)[np.isin(hosted_rankings.queries, queries)]

    def row(ndcg: np.ndarray, fixed: float, gpu_pairs: float, seconds: float) -> dict:
        return {
            "ndcg": float(ndcg.mean()),
            "usd_per_1000_queries": per_1000_queries(fixed, gpu_pairs),
            "seconds": float(seconds + gpu_pairs * L4_SECONDS_PER_PAIR),
        }

    def ndcg(pipeline) -> np.ndarray:
        return comparison.ndcg(pipeline)[chosen]

    selection_ndcg = ndcg(pipelines.selection)
    return {
        "first stage": row(ndcg(pipelines.first_stage), 0, 0, 0),
        "CE": row(ndcg(pipelines.cross_encoder), 0, pairs, 0),
        "DM": row(ndcg(pipelines.decision_model), decision, 0, decision_seconds),
        "sum": row(ndcg(pipelines.fusion_sum), decision, pairs, decision_seconds),
        SELECTION: row(selection_ndcg, decision, accepted, decision_seconds),
        "hosted re-ranker": row(hosted_ndcg, hosted_cost(hosted), 0, hosted_latency(hosted, queries)),
        ADAPTIVE: row(
            comparison.ndcg_of(adaptive)[chosen],
            decision + share * generation,
            accepted,
            decision_seconds + share * generation_seconds,
        ),
        GENERATIVE: row(
            comparison.ndcg_of(generative)[chosen],
            decision + generation,
            accepted,
            decision_seconds + generation_seconds,
        ),
    }


def average(collections: dict[str, dict]) -> dict[str, dict]:
    """Mean over collections of the gain over the cross-encoder, the cost and the latency."""
    systems = next(iter(collections.values()))
    return {
        system: {
            "gain_over_ce": float(
                np.mean([rows[system]["ndcg"] - rows["CE"]["ndcg"] for rows in collections.values()])
            ),
            "usd_per_1000_queries": {
                u: float(np.mean([rows[system]["usd_per_1000_queries"][u] for rows in collections.values()]))
                for u in map(str, UTILISATIONS)
            },
            "seconds": float(np.mean([rows[system]["seconds"] for rows in collections.values()])),
        }
        for system in systems
    }


def main() -> None:
    settings = {
        title: {name: end_to_end(name, system, regime_of(name)) for name in END_TO_END}
        for title, (system, regime_of) in SETTINGS.items()
    }
    averages = {title: average(collections) for title, collections in settings.items()}
    result = {
        "regulation": regulation_table(),
        "break_even_utilisation": {
            "Jev, L4": break_even(JEV, l4_cost),
            "Jev, H100": break_even(JEV, h100_cost),
            "OpenAI, L4": break_even(OPENAI, l4_cost),
            "Jev, L4, average of five collections": average_break_even(averages["Jev"]),
        },
        "end_to_end": settings,
        "end_to_end_average": averages,
    }
    save("costs", result)
    table(
        "Regulation-BR: US$ per 1,000 queries and seconds per query",
        ["system", "busy 100%", "20%", "10%", "seconds"],
        [
            [system, *(f"{row['usd_per_1000_queries'][u]:.2f}" for u in ("1.0", "0.2", "0.1")), f"{row['seconds']:.2f}"]
            for system, row in result["regulation"].items()
        ],
    )
    print("\nselection is cheaper than the CE on every candidate below this GPU utilisation:")
    for setting, utilisation in result["break_even_utilisation"].items():
        print(f"  {setting}: {utilisation:.0%}")
    for setting, rows in averages.items():
        table(
            f"Average of {', '.join(label(name) for name in END_TO_END)} ({setting}; L4 busy 20%)",
            ["pipeline", "gain over the CE", "US$ per 1,000 queries", "seconds"],
            [
                [
                    system,
                    f"{row['gain_over_ce']:+.3f}",
                    f"{row['usd_per_1000_queries']['0.2']:.2f}",
                    f"{row['seconds']:.2f}",
                ]
                for system, row in rows.items()
            ],
        )


if __name__ == "__main__":
    main()
