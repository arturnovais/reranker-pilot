"""Score the first-stage candidates of a collection with one system, and store the scores under results/rerank.

python -m experiments.score openai nq quora
python -m experiments.score openai --wording pt normastcu
"""

import argparse
import json
import statistics
import time
from collections.abc import Callable
from typing import NamedTuple

from reranker_pilot.clients import local
from reranker_pilot.clients.decisions import JevDecisions, OpenAIDecisions
from reranker_pilot.clients.generative import DeepSeekYesNo, GeminiListwise
from reranker_pilot.clients.hosted import CohereRerank
from reranker_pilot.collections import COLLECTIONS
from reranker_pilot.paths import SCORES
from reranker_pilot.prompts import ENGLISH, QWEN_GENERIC, QWEN_REGULATORY, WORDINGS, Wording
from reranker_pilot.scores import (
    CROSS_ENCODER,
    DEEPSEEK,
    GEMINI_LISTWISE,
    HOSTED,
    LAYA,
    QWEN_LLM,
    QWEN_RERANKER,
    QWEN_RERANKER_GENERIC,
    SECOND_CROSS_ENCODER,
)
from reranker_pilot.texts import candidate_lists, passage_texts, query_texts, sample_queries

COHERE_DOLLARS_PER_SEARCH = 2.0 / 1000
TOLERATED_FAILURES = 0.05

Pairs = dict[str, dict[str, dict]]


class Task(NamedTuple):
    """The candidates to score, with their texts."""

    queries: dict[str, str]
    passages: dict[str, str]
    candidates: dict[str, list[str]]

    def keys(self) -> list[tuple[str, str]]:
        return [(query, doc) for query, docs in self.candidates.items() for doc in docs]

    def texts(self) -> list[tuple[str, str]]:
        return [(self.queries[query], self.passages[doc]) for query, doc in self.keys()]

    def by_query(self, values: list) -> Pairs:
        pairs: Pairs = {}
        for (query, doc), value in zip(self.keys(), values):
            pairs.setdefault(query, {})[doc] = value
        return pairs


def pointwise(client: OpenAIDecisions | JevDecisions, wording: Wording, task: Task) -> tuple[Pairs, dict]:
    """One call per passage. `load_scores` drops the pairs with an error, which leaves their queries out."""

    def score(result: dict) -> dict:
        if "error" in result:
            return {"p": -1.0, "grade": -1.0, "tokens": 0, "error": result["error"]}
        answer = result["answer"]
        return {
            "p": answer["answers"]["answers"]["p"],
            "grade": answer["answers"]["grade"]["score"],
            "grade_probs": answer["answers"]["grade"]["probs"],
            "tokens": answer["input_tokens"],
            "latency": answer["latency"],
            "cached": result["cached"],
        }

    results = client.ask_all([client.about_passage(wording, *texts) for texts in task.texts()])
    return task.by_query([score(result) for result in results]), {}


def listwise(
    client: OpenAIDecisions | JevDecisions, wording: Wording, backwards: bool, task: Task
) -> tuple[Pairs, dict]:
    """One call per query: a choice among the labels P1, P2, ... of the passages."""
    labelled, requests = {}, []
    for query, docs in task.candidates.items():
        shown = docs[::-1] if backwards else docs
        labelled[query] = {f"P{position}": doc for position, doc in enumerate(shown, 1)}
        passages = {label: task.passages[doc] for label, doc in labelled[query].items()}
        requests.append(client.about_list(wording, task.queries[query], passages))
    pairs: Pairs = {}
    for (query, docs), result in zip(labelled.items(), client.ask_all(requests)):
        for position, (label, doc) in enumerate(docs.items(), 1):
            if "error" in result:
                score = {"p": 0.0, "tokens": 0, "pos": position, "error": result["error"]}
            else:
                answer = result["answer"]
                score = {
                    "p": answer["answers"]["best"]["probs"].get(label, 0.0),
                    "tokens": answer["input_tokens"] / len(docs),
                    "latency": answer["latency"],
                    "cached": result["cached"],
                    "pos": position,
                }
            pairs.setdefault(query, {})[doc] = score
    return pairs, {}


def gemini_listwise(task: Task) -> tuple[Pairs, dict]:
    """The score is the reversed rank. Passages left out of the answer go last, in first-stage order."""
    client = GeminiListwise()
    requests = [
        client.request(task.queries[query], [task.passages[doc] for doc in docs])
        for query, docs in task.candidates.items()
    ]
    results = client.ask_all(requests)
    pairs: Pairs = {}
    for (query, docs), result in zip(task.candidates.items(), results):
        ranking = complete_ranking(docs, result)
        pairs[query] = {doc: {"p": float(len(docs) - rank)} for rank, doc in enumerate(ranking)}
    answers = [result["answer"] for result in results if "answer" in result]
    usage = [answer["usage"] for answer in answers]
    return pairs, {
        "failed_queries": sum("error" in result for result in results),
        "prompt_tokens": sum(call.get("promptTokenCount", 0) for call in usage),
        "output_tokens": sum(call.get("candidatesTokenCount", 0) + call.get("thoughtsTokenCount", 0) for call in usage),
        "latency_p50": statistics.median_high(answer["latency"] for answer in answers),
    }


def complete_ranking(docs: list[str], result: dict) -> list[str]:
    """The documents in the order the model wrote, without repeated or invalid numbers, then those it left out."""
    numbers = result["answer"]["ranking"] if "answer" in result else []
    named = [docs[number - 1] for number in numbers if 1 <= number <= len(docs)]
    return list(dict.fromkeys(named + docs))


def hosted(task: Task) -> tuple[Pairs, dict]:
    client = CohereRerank()
    requests = [
        client.request(task.queries[query], [task.passages[doc] for doc in docs])
        for query, docs in task.candidates.items()
    ]
    pairs, searches, seconds = {}, 0.0, []
    for (query, docs), result in zip(task.candidates.items(), client.ask_all(requests)):
        if "error" in result:
            raise RuntimeError(result["error"])
        answer = result["answer"]
        relevance = {docs[row["index"]]: row["relevance_score"] for row in answer["results"]}
        pairs[query] = {
            doc: {"p": float(relevance.get(doc, 0.0)), "latency": answer["latency"], "cached": result["cached"]}
            for doc in docs
        }
        searches += float(answer["billed"].get("search_units") or 0)
        seconds.append(answer["latency"])
    cost = {"search_units": searches, "usd": searches * COHERE_DOLLARS_PER_SEARCH}
    return pairs, {**cost, "latency_mean_s": sum(seconds) / len(seconds)}


def deepseek(task: Task) -> tuple[Pairs, dict]:
    client = DeepSeekYesNo()
    results = client.ask_all([client.request(*texts) for texts in task.texts()])
    scores = [
        {"p": 0.0, "error": result["error"]} if "error" in result else {"p": client.probability(result["answer"])}
        for result in results
    ]
    dollars = sum(result["answer"]["cost"] or 0 for result in results if "answer" in result)
    return task.by_query(scores), {"usd": dollars}


def on_this_machine(model: Callable[[list], list]) -> Callable[[Task], tuple[Pairs, dict]]:
    def score(task: Task) -> tuple[Pairs, dict]:
        values = model(task.texts())
        return task.by_query([value if isinstance(value, dict) else {"p": value} for value in values]), {}

    return score


def systems(wording: str, repetition: int) -> dict[str, tuple[str, Callable[[Task], tuple[Pairs, dict]]]]:
    """Name of the score file and scoring function of every system."""
    words = WORDINGS[wording]
    again = f"-rep{repetition}" if repetition else ""
    return {
        "openai": (f"dm-point-luna-{wording}", lambda task: pointwise(OpenAIDecisions(), words, task)),
        "jev": (f"dm-point-jev-{wording}{again}", lambda task: pointwise(JevDecisions(repetition), words, task)),
        "openai-listwise": (f"dm-list-luna-{wording}", lambda task: listwise(OpenAIDecisions(), words, False, task)),
        "jev-listwise": (f"dm-list-jev-{wording}", lambda task: listwise(JevDecisions(), words, False, task)),
        "openai-listwise-reversed": (
            f"dm-listrev-luna-{wording}",
            lambda task: listwise(OpenAIDecisions(), words, True, task),
        ),
        "jev-listwise-reversed": (
            f"dm-listrev-jev-{wording}",
            lambda task: listwise(JevDecisions(), words, True, task),
        ),
        "gemini-listwise": (GEMINI_LISTWISE, gemini_listwise),
        "hosted": (HOSTED, hosted),
        "deepseek": (DEEPSEEK, deepseek),
        "cross-encoder": (
            CROSS_ENCODER,
            on_this_machine(lambda texts: local.cross_encoder("BAAI/bge-reranker-v2-m3", texts)),
        ),
        "second-cross-encoder": (
            SECOND_CROSS_ENCODER,
            on_this_machine(
                lambda texts: local.cross_encoder("cross-encoder/mmarco-mMiniLMv2-L12-H384-v1", texts, max_length=512)
            ),
        ),
        "qwen-reranker": (
            QWEN_RERANKER,
            on_this_machine(
                lambda texts: local.qwen_reranker("tomaarsen/Qwen3-Reranker-0.6B-seq-cls", texts, QWEN_REGULATORY)
            ),
        ),
        "qwen-reranker-generic": (
            QWEN_RERANKER_GENERIC,
            on_this_machine(
                lambda texts: local.qwen_reranker("tomaarsen/Qwen3-Reranker-0.6B-seq-cls", texts, QWEN_GENERIC)
            ),
        ),
        "qwen-llm": (
            QWEN_LLM,
            on_this_machine(lambda texts: local.yes_probability("mlx-community/Qwen3.5-4B-MLX-4bit", texts)),
        ),
        "laya": (LAYA, on_this_machine(lambda texts: local.laya("multilingual", texts, ENGLISH))),
    }


def load_task(collection: str, candidates: str, max_queries: int | None, sample: int | None) -> Task:
    lists = candidate_lists(collection, candidates, max_queries)
    if sample:
        lists = {query: lists[query] for query in sample_queries(lists, sample)}
    wanted = {doc for docs in lists.values() for doc in docs}
    return Task(query_texts(collection), passage_texts(collection, wanted), lists)


def ranked(task: Task, pairs: Pairs, key: str) -> dict[str, list]:
    """Best first; ties keep the order of the first stage."""
    return {
        query: [[doc, pairs[query][doc][key]] for doc in sorted(docs, key=lambda doc: -pairs[query][doc][key])]
        for query, docs in task.candidates.items()
    }


def store(collection: str, candidates: str, name: str, task: Task, pairs: Pairs, cost: dict) -> None:
    scored = [pair for docs in pairs.values() for pair in docs.values()]
    failed = sum("error" in pair for pair in scored)
    if failed > TOLERATED_FAILURES * len(scored):
        raise SystemExit(f"{collection}: {failed} of {len(scored)} calls failed, nothing was written")
    result = {
        "run": ranked(task, pairs, "p"),
        "pairs": pairs,
        "n_failed_pairs": failed,
        "cost": {
            "n_queries": len(task.candidates),
            "depth": int(candidates.split("@")[1]),
            "input_tokens": sum(pair.get("tokens", 0) for pair in scored),
            **cost,
        },
    }
    if all("grade" in pair for pair in scored):
        result["run_grade"] = ranked(task, pairs, "grade")
    path = SCORES / collection / candidates / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result))
    print(f"wrote {path.relative_to(SCORES.parents[1])}, {len(scored)} pairs, {failed} failed")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("system", choices=systems("en", 0))
    parser.add_argument("collections", nargs="+", choices=COLLECTIONS, metavar="collection")
    parser.add_argument("--candidates", help="first stage and depth, such as bm25@100; default: those of the paper")
    parser.add_argument("--wording", default="en", choices=WORDINGS, help="questions for the decision models")
    parser.add_argument("--repetition", type=int, default=0, help="ask Jev again instead of reading its cache")
    parser.add_argument("--queries", type=int, help="score only the first queries of the file")
    parser.add_argument("--sample", type=int, help="score a fixed random sample of the queries")
    options = parser.parse_args()
    name, score = systems(options.wording, options.repetition)[options.system]
    for collection in options.collections:
        candidates = options.candidates or COLLECTIONS[collection].candidates
        task = load_task(collection, candidates, options.queries, options.sample)
        start = time.perf_counter()
        pairs, cost = score(task)
        store(collection, candidates, name, task, pairs, {"wall_s": time.perf_counter() - start, **cost})


if __name__ == "__main__":
    main()
