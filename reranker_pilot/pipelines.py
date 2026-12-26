"""The pipelines compared in the paper. Each one turns the scored candidates of a query into a ranking."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass

THRESHOLD = 0.9
REJECT = 0.1


@dataclass(frozen=True)
class Candidates:
    """The candidates of one query in first-stage order, with the scores of two rankers."""

    docs: tuple[str, ...]
    c: dict[str, float]  # score of the model that orders (a cross-encoder)
    p: dict[str, float]  # probability of relevance given by the model that selects (a decision model)
    r: dict[str, float]  # ranking score of the model that selects


Pipeline = Callable[..., list[str]]


def order(docs: Iterable[str], score: dict[str, float]) -> list[str]:
    """Best first. Ties keep their order, so they fall back to the first stage."""
    return sorted(docs, key=score.__getitem__, reverse=True)


def first_stage(query: Candidates) -> list[str]:
    return list(query.docs)


def cross_encoder(query: Candidates) -> list[str]:
    return order(query.docs, query.c)


def decision_model(query: Candidates) -> list[str]:
    return order(query.docs, query.r)


def fusion_sum(query: Candidates) -> list[str]:
    return order(query.docs, {doc: query.c[doc] + query.r[doc] for doc in query.docs})


def fusion_rrf(query: Candidates) -> list[str]:
    by_c = {doc: rank for rank, doc in enumerate(cross_encoder(query))}
    by_r = {doc: rank for rank, doc in enumerate(decision_model(query))}
    return order(query.docs, {doc: 1 / (60 + by_c[doc]) + 1 / (60 + by_r[doc]) for doc in query.docs})


def fusion_ranks(query: Candidates) -> list[str]:
    """Plain sum of the two ranks."""
    by_c = {doc: rank for rank, doc in enumerate(cross_encoder(query))}
    by_r = {doc: rank for rank, doc in enumerate(decision_model(query))}
    return order(query.docs, {doc: -(by_c[doc] + by_r[doc]) for doc in query.docs})


def gate(query: Candidates, kept: set[str]) -> list[str]:
    """The cross-encoder orders the kept candidates; the others follow, ordered by the decision model."""
    return order([doc for doc in query.docs if doc in kept], query.c) + order(
        [doc for doc in query.docs if doc not in kept], query.r
    )


def accepted(query: Candidates, threshold: float = THRESHOLD) -> set[str]:
    return {doc for doc in query.docs if query.p[doc] >= threshold}


def selection(query: Candidates, threshold: float = THRESHOLD) -> list[str]:
    return gate(query, accepted(query, threshold))


def not_rejected(query: Candidates) -> list[str]:
    """The cross-encoder orders every candidate except the confident rejects."""
    return gate(query, {doc for doc in query.docs if query.p[doc] > REJECT})


def uncertain_band(query: Candidates) -> list[str]:
    """Accepted first and rejected last, both ordered by the decision model; the cross-encoder orders the rest."""
    accept = [doc for doc in query.docs if query.p[doc] >= THRESHOLD]
    uncertain = [doc for doc in query.docs if REJECT < query.p[doc] < THRESHOLD]
    reject = [doc for doc in query.docs if query.p[doc] <= REJECT]
    return order(accept, query.r) + order(uncertain, query.c) + order(reject, query.r)


def truncation(query: Candidates, kept: int) -> list[str]:
    """The cross-encoder orders the top of the first stage."""
    return order(query.docs[:kept], query.c) + list(query.docs[kept:])


def cascade(query: Candidates, kept: int) -> list[str]:
    """The cross-encoder orders a fixed number of candidates, the top of the decision model."""
    ranking = decision_model(query)
    return order(ranking[:kept], query.c) + ranking[kept:]
