"""Relevance judgements, stored as one JSON object per line."""

import json
from collections.abc import Iterable
from functools import cache
from pathlib import Path

from reranker_pilot.paths import LABELS


def read_jsonl(path: Path) -> list[dict]:
    with open(path) as lines:
        return [json.loads(line) for line in lines]


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as output:
        output.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def grades_in(path: Path) -> dict[str, dict[str, int]]:
    """Grade of each labelled document, per query."""
    by_query: dict[str, dict[str, int]] = {}
    for row in read_jsonl(path):
        by_query.setdefault(row["qid"], {})[row["docid"]] = int(row["rel"])
    return by_query


@cache
def grades(collection: str, file: str = "qrels") -> dict[str, dict[str, int]]:
    return grades_in(LABELS / collection / f"{file}.jsonl")


def judged(collection: str) -> dict[str, dict[str, int]]:
    """Every pair an assessor graded, including the irrelevant ones, for the collections that publish them."""
    return grades(collection, "judged")


def publishes_irrelevant(collection: str) -> bool:
    return (LABELS / collection / "judged.jsonl").exists()
