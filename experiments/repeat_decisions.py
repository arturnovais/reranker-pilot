"""Ask the decision models again about pairs they already answered. This always calls the APIs."""

import random

import numpy as np

from reranker_pilot.cache import Cache
from reranker_pilot.clients.decisions import JevDecisions, OpenAIDecisions
from reranker_pilot.prompts import ENGLISH
from reranker_pilot.reporting import table
from reranker_pilot.texts import candidate_lists, passage_texts, query_texts

COLLECTION = "regulation"
QUERIES = 50
CANDIDATES = 20


def sampled_texts() -> list[tuple[str, str]]:
    lists = candidate_lists(COLLECTION)
    sample = random.Random(11).sample(list(lists), QUERIES)
    pairs = [(query, doc) for query in sample for doc in lists[query][:CANDIDATES]]
    queries, passages = query_texts(COLLECTION), passage_texts(COLLECTION, {doc for _, doc in pairs})
    return [(queries[query], passages[doc]) for query, doc in pairs]


def probabilities(
    client: OpenAIDecisions | JevDecisions, texts: list[tuple[str, str]]
) -> tuple[np.ndarray, np.ndarray]:
    """The stored answers and new ones, which go to a cache of their own."""
    requests = [client.about_passage(ENGLISH, *pair) for pair in texts]
    stored = [client.cache.get(request) for request in requests]
    client.cache = Cache(f"again-{client.model.replace('/', '_')}")
    repeated = [result.get("answer") for result in client.ask_all(requests)]
    both = [(old, new) for old, new in zip(stored, repeated) if old and new]
    first, second = ([answer["answers"]["answers"]["p"] for answer in answers] for answers in zip(*both))
    return np.array(first), np.array(second)


def main() -> None:
    texts = sampled_texts()
    rows = []
    for name, client in {"OpenAI": OpenAIDecisions(), "Jev": JevDecisions()}.items():
        first, second = probabilities(client, texts)
        gap = np.abs(first - second)
        rows.append([name, len(gap), float((gap == 0).mean()), float(gap.mean()), float(gap.max())])
    table(
        f"{COLLECTION}: probability on a second call", ["model", "pairs", "identical", "mean gap", "largest gap"], rows
    )


if __name__ == "__main__":
    main()
