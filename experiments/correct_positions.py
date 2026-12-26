"""Place the correct passage first, in the middle and last in a list, and ask the OpenAI model for the best passage.

The probabilities go to results/derived/correct_positions.jsonl, which `exploration.list_positions` reads.
"""

import random

from reranker_pilot.clients.decisions import OpenAIDecisions
from reranker_pilot.labels import grades, write_jsonl
from reranker_pilot.paths import DERIVED
from reranker_pilot.prompts import ENGLISH
from reranker_pilot.texts import candidate_lists, passage_texts, query_texts

COLLECTION = "regulation"
QUERIES = 100
POSITIONS = (1, 15, 30)


def shuffled(docs: list[str], seed: str) -> list[str]:
    copy = list(docs)
    random.Random(seed).shuffle(copy)
    return copy


def lists_for(query: str, docs: list[str], correct: str) -> list[dict]:
    """The correct passage at each position of a fixed shuffled list, read in both directions, and two random lists."""
    others = shuffled([doc for doc in docs if doc != correct], query)
    lists = []
    for position in POSITIONS:
        placed = [*others[: position - 1], correct, *others[position - 1 :]]
        lists.append({"placed": position, "order": "as given", "docs": placed})
        lists.append({"placed": position, "order": "reversed", "docs": placed[::-1]})
    for draw in (1, 2):
        lists.append({"placed": None, "order": f"random {draw}", "docs": shuffled(docs, f"{query}-shuffle{draw}")})
    return [{"qid": query, "correct": correct, **shown} for shown in lists]


def main() -> None:
    correct = grades(COLLECTION)
    found = {
        query: docs for query, docs in candidate_lists(COLLECTION).items() if any(doc in correct[query] for doc in docs)
    }
    sample = random.Random(42).sample(list(found), QUERIES)
    rows = [
        row
        for query in sample
        for row in lists_for(query, found[query], next(doc for doc in found[query] if doc in correct[query]))
    ]
    queries, passages = query_texts(COLLECTION), passage_texts(COLLECTION, {doc for row in rows for doc in row["docs"]})
    client = OpenAIDecisions()
    requests = [
        client.about_list(
            ENGLISH, queries[row["qid"]], {f"P{place}": passages[doc] for place, doc in enumerate(row["docs"], 1)}
        )
        for row in rows
    ]
    for row, result in zip(rows, client.ask_all(requests)):
        if "error" in result:
            raise SystemExit(result["error"])
        given = result["answer"]["answers"]["best"]["probs"]
        row["p"] = [given.get(f"P{place}", 0.0) for place in range(1, len(row["docs"]) + 1)]
    write_jsonl(DERIVED / "correct_positions.jsonl", rows)
    print(f"stored {len(rows)} lists")


if __name__ == "__main__":
    main()
