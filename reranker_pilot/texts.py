"""Texts of the collections. They are not distributed: `experiments.build_collections` downloads and writes them."""

import json
import random
from collections.abc import Iterable
from pathlib import Path

from reranker_pilot.collections import COLLECTIONS
from reranker_pilot.labels import read_jsonl
from reranker_pilot.paths import FIRST_STAGE, LABELS


def text_file(collection: str, name: str) -> Path:
    path = LABELS / collection / f"{name}.jsonl"
    if not path.exists():
        raise SystemExit(f"{path} is missing. Run: python -m experiments.build_collections {collection}")
    return path


def query_texts(collection: str) -> dict[str, str]:
    """In the order of the file, which is the order in which queries are sampled."""
    return {row["qid"]: row["text"] for row in read_jsonl(text_file(collection, "queries"))}


def passage_texts(collection: str, wanted: Iterable[str] | None = None) -> dict[str, str]:
    wanted = None if wanted is None else set(wanted)
    with open(text_file(collection, "corpus")) as lines:
        rows = map(json.loads, lines)
        return {row["docid"]: row["text"] for row in rows if wanted is None or row["docid"] in wanted}


def first_stage_run(collection: str, method: str) -> dict[str, list]:
    return json.loads((FIRST_STAGE / collection / f"{method}.json").read_text())


def candidate_lists(
    collection: str, candidates: str | None = None, max_queries: int | None = None
) -> dict[str, list[str]]:
    """The documents to re-rank per query, best first."""
    entry = COLLECTIONS[collection]
    method, depth = (candidates or entry.candidates).split("@")
    run = first_stage_run(collection, method)
    queries = list(query_texts(collection))[: max_queries or entry.max_queries]
    return {query: [doc for doc, _ in run[query][: int(depth)]] for query in queries}


def sample_queries(queries: Iterable[str], size: int) -> list[str]:
    """The fixed sample used where a model is too expensive for every query."""
    return sorted(random.Random(7).sample(sorted(queries), size))
