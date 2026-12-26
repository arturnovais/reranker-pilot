"""Let a generative model reorder the first ten passages of selection, for the pipelines of the cost analysis."""

import json

from experiments.score import complete_ranking
from reranker_pilot import pipelines
from reranker_pilot.clients.generative import GeminiListwise
from reranker_pilot.collections import COLLECTIONS
from reranker_pilot.paths import CASCADES
from reranker_pilot.pipelines import Candidates, accepted
from reranker_pilot.scores import CROSS_ENCODER, JEV, OPENAI, load_scores
from reranker_pilot.texts import passage_texts, query_texts, sample_queries

TOP = 10
SAMPLED = {"ulysses": 300}
WITH_CROSS_ENCODER_BASELINE = ("trecdl", "normastcu", "bsard")
COLLECTION_NAMES = (*WITH_CROSS_ENCODER_BASELINE, "regulation", "ulysses")


def candidates_per_query(name: str, selector: str) -> dict[str, Candidates]:
    orderer, decisions = load_scores(name, CROSS_ENCODER), load_scores(name, selector)
    queries = sorted(orderer.keys() & decisions.keys())
    if name in SAMPLED:
        queries = sample_queries(queries, SAMPLED[name])
    return {
        query: Candidates(tuple(orderer[query].r), orderer[query].r, decisions[query].p, decisions[query].r)
        for query in queries
    }


def usage(result: dict) -> dict:
    answer = result.get("answer", {})
    tokens = answer.get("usage", {})
    return {
        "in": tokens.get("promptTokenCount", 0),
        "out": tokens.get("candidatesTokenCount", 0) + tokens.get("thoughtsTokenCount", 0),
        "latency": answer.get("latency"),
        "error": "error" in result,
    }


def reorder(rankings: dict[str, list[str]], queries: dict[str, str], passages: dict[str, str]) -> tuple[dict, dict]:
    client = GeminiListwise()
    tops = {query: docs[:TOP] for query, docs in rankings.items()}
    results = client.ask_all(
        [client.request(queries[query], [passages[doc] for doc in docs]) for query, docs in tops.items()]
    )
    reordered = {
        query: complete_ranking(tops[query], result) + rankings[query][TOP:] for query, result in zip(tops, results)
    }
    return reordered, dict(zip(tops, map(usage, results)))


def main() -> None:
    CASCADES.mkdir(parents=True, exist_ok=True)
    for selector, suffix in ((OPENAI, ""), (JEV, "-jev")):
        for name in COLLECTION_NAMES:
            candidates = candidates_per_query(name, selector)
            queries = query_texts(name)
            passages = passage_texts(name, {doc for entry in candidates.values() for doc in entry.docs})
            orders = {"sel+gemini": pipelines.selection}
            if name in WITH_CROSS_ENCODER_BASELINE and selector == OPENAI:
                orders["ce+gemini"] = pipelines.cross_encoder
            stored = {
                "cfg": COLLECTIONS[name].candidates,
                "qids": list(candidates),
                "n_sel": {query: len(accepted(entry)) for query, entry in candidates.items()},
                "runs": {},
                "gemini": {},
            }
            for order, pipeline in orders.items():
                rankings = {query: pipeline(entry) for query, entry in candidates.items()}
                stored["runs"][order], stored["gemini"][order] = reorder(rankings, queries, passages)
            (CASCADES / f"{name}{suffix}.json").write_text(json.dumps(stored))
            failed = sum(call["error"] for calls in stored["gemini"].values() for call in calls.values())
            print(f"wrote results/pipeline/{name}{suffix}.json, {len(candidates)} queries, {failed} failed calls")


if __name__ == "__main__":
    main()
