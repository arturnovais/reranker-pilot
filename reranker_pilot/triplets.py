"""Turn training triplets (question, positive passage, negative passage) into a retrieval collection."""

import hashlib
import random
from typing import NamedTuple

import pandas as pd

SEED = 13


class TripletSet(NamedTuple):
    queries: dict[str, str]
    passages: dict[str, str]
    synthetic: dict[str, str]
    labels: list[tuple[str, str, int]]
    own_negatives: dict[str, list[str]]


def text_id(prefix: str, text: str) -> str:
    return prefix + hashlib.sha1(text.encode()).hexdigest()[:12]


def end_of_chain(longest: dict[str, str], name: str) -> str:
    while longest[name] != name:
        name = longest[name]
    return name


def longest_versions(passages: dict[str, str]) -> dict[str, str]:
    """Map every passage to the longest one that starts with it.

    The regulatory sources cut the same chunk at several lengths. Kept apart, the copies of the correct passage would
    count as errors.
    """
    by_text = sorted((" ".join(text.split()), name) for name, text in passages.items())
    longest = {name: name for name in passages}
    for index, (text, name) in enumerate(by_text):
        best = text
        for other, other_name in by_text[index + 1 :]:
            if not other.startswith(text):
                break
            if len(other) > len(best) or longest[name] == name:
                best, longest[name] = other, other_name
    return {name: end_of_chain(longest, name) for name in passages}


def build_set(triplets: pd.DataFrame, rows: int | None, queries: int, real_negatives: bool) -> TripletSet:
    """Sample rows and queries. Negatives written by a model are kept apart from the real passages."""
    triplets = triplets[triplets["positive"].astype(str).str.strip().str.len() > 0]
    rng = random.Random(SEED)
    if rows is not None and rows < len(triplets):
        triplets = triplets.iloc[sorted(rng.sample(range(len(triplets)), rows))]
    questions, positives, negatives, answers, own_negatives = {}, {}, {}, {}, {}
    for question, positive, negative in zip(triplets["anchor"], triplets["positive"], triplets["negative"]):
        query, doc = text_id("q", question), text_id("d", positive)
        questions[query] = question
        positives[doc] = positive
        answers.setdefault(query, set()).add(doc)
        negatives[text_id("d", negative)] = negative
        own_negatives.setdefault(query, set()).add(text_id("d", negative))
    negatives = {doc: text for doc, text in negatives.items() if doc not in positives}
    longest = longest_versions(positives)
    positives = {doc: text for doc, text in positives.items() if longest[doc] == doc}
    sampled = sorted(rng.sample(sorted(answers), min(queries, len(answers))))
    labels = [(query, doc, 1) for query in sampled for doc in sorted({longest[doc] for doc in answers[query]})]
    return TripletSet(
        {query: questions[query] for query in sampled},
        {**positives, **negatives} if real_negatives else positives,
        {} if real_negatives else negatives,
        labels,
        {query: sorted(own_negatives[query]) for query in sampled},
    )
