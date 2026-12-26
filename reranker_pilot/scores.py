"""Stored scores of every ranker, and the comparison of two rankers on the same candidates."""

import json
from functools import cache
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy.special import expit
from scipy.stats import spearmanr

from reranker_pilot.collections import COLLECTIONS, NATIVE, Regime
from reranker_pilot.labels import grades, judged
from reranker_pilot.metrics import ndcg
from reranker_pilot.paths import SCORES
from reranker_pilot.pipelines import THRESHOLD, Candidates, Pipeline, accepted

CROSS_ENCODER = "ce-BAAI_bge-reranker-v2-m3"
SECOND_CROSS_ENCODER = "ce-cross-encoder_mmarco-mMiniLMv2-L12-H384-v1"
HOSTED = "hosted-cohere-rerank-v4.0-pro"
OPENAI = "dm-point-luna-en"
JEV = "dm-point-jev-en"
QWEN_RERANKER = "ce-tomaarsen_Qwen3-Reranker-0.6B-seq-cls"
QWEN_RERANKER_GENERIC = "ce-tomaarsen_Qwen3-Reranker-0.6B-seq-cls-generic"
QWEN_LLM = "open-qwen3.5-4b-yesno"
DEEPSEEK = "open-deepseek-v4-flash-yesno"
GEMINI_LISTWISE = "llm-list-gemini-3.5-flash"
LAYA = "laya-multilingual"

DECISION_MODELS = {"OpenAI": OPENAI, "Jev": JEV}
SELECTORS = {
    "OpenAI": OPENAI,
    "Jev": JEV,
    "Qwen3-Reranker-0.6B": QWEN_RERANKER,
    "Qwen3.5-4B": QWEN_LLM,
    "DeepSeek V4 Flash": DEEPSEEK,
    "Qwen3-Reranker-0.6B, generic instruction": QWEN_RERANKER_GENERIC,
}
ORDERERS = {"cross-encoder": CROSS_ENCODER, "hosted": HOSTED}
STORED_AS_LOGITS = {SECOND_CROSS_ENCODER}


class Scores(NamedTuple):
    p: dict[str, float]
    r: dict[str, float]


def score_file(collection: str, system: str, candidates: str | None = None) -> Path:
    return SCORES / collection / (candidates or COLLECTIONS[collection].candidates) / f"{system}.json"


def is_scored(collection: str, system: str) -> bool:
    return score_file(collection, system).exists()


def read_scores(collection: str, system: str, candidates: str | None = None) -> dict:
    return json.loads(score_file(collection, system, candidates).read_text())


def stored_ranking(collection: str, system: str, key: str = "run") -> dict[str, list[str]]:
    return {query: [doc for doc, _ in docs] for query, docs in read_scores(collection, system)[key].items()}


def ranking_score(pair: dict) -> float:
    """Equation 1 for the models that also give a 0-3 grade; the probability alone for the others."""
    return (pair["p"] + pair["grade"] / 3) / 2 if "grade" in pair else pair["p"]


@cache
def load_scores(collection: str, system: str, candidates: str | None = None) -> dict[str, Scores]:
    """Scores in [0, 1] per query, documents in first-stage order, without the pairs whose call failed."""
    to_unit_interval = expit if system in STORED_AS_LOGITS else float
    scores = {}
    for query, pairs in read_scores(collection, system, candidates)["pairs"].items():
        answered = {
            doc: {**pair, "p": float(to_unit_interval(pair["p"]))} for doc, pair in pairs.items() if "error" not in pair
        }
        scores[query] = Scores(
            {doc: pair["p"] for doc, pair in answered.items()},
            {doc: ranking_score(pair) for doc, pair in answered.items()},
        )
    return scores


class Comparison:
    """An orderer and a selector on the queries of one collection that both scored completely and that have labels."""

    def __init__(self, orderer: dict[str, Scores], selector: dict[str, Scores], labels: dict, kept: dict | None = None):
        self.labels = labels
        self.kept = kept
        self.candidates = {
            query: Candidates(tuple(orderer[query].r), orderer[query].r, selector[query].p, selector[query].r)
            for query in sorted(orderer)
            if query in selector and query in labels and orderer[query].p.keys() <= selector[query].p.keys()
        }
        self.queries = list(self.candidates)
        self._ndcg: dict = {}

    def __len__(self) -> int:
        return len(self.queries)

    def rankings(self, pipeline: Pipeline, **options) -> dict[str, list[str]]:
        rankings = {query: pipeline(candidates, **options) for query, candidates in self.candidates.items()}
        return self.condensed(rankings)

    def condensed(self, rankings: dict[str, list[str]]) -> dict[str, list[str]]:
        """Under judged-only labels, unjudged documents leave the ranking instead of counting as irrelevant."""
        if self.kept is None:
            return rankings
        return {query: [doc for doc in docs if doc in self.kept.get(query, ())] for query, docs in rankings.items()}

    def ndcg(self, pipeline: Pipeline, **options) -> np.ndarray:
        """nDCG@10 per query."""
        key = (pipeline, tuple(sorted(options.items())))
        if key not in self._ndcg:
            self._ndcg[key] = self.ndcg_of(self.rankings(pipeline, **options))
        return self._ndcg[key]

    def ndcg_of(self, rankings: dict[str, list[str]]) -> np.ndarray:
        return np.array([ndcg(rankings[query], self.labels[query]) for query in self.queries])

    def accepted(self, threshold: float = THRESHOLD) -> np.ndarray:
        return np.array([len(accepted(candidates, threshold)) for candidates in self.candidates.values()])

    def list_lengths(self) -> np.ndarray:
        return np.array([len(candidates.docs) for candidates in self.candidates.values()])

    def rank_correlation(self) -> float:
        """Mean Spearman correlation between the orderer and the selector over the candidates of a query."""
        correlations = [
            spearmanr([query.c[doc] for doc in query.docs], [query.r[doc] for doc in query.docs]).statistic
            for query in self.candidates.values()
        ]
        return float(np.nanmean(correlations))

    def accepted_share(self) -> float:
        return float(self.accepted().mean() / self.list_lengths().mean())


@cache
def compare(
    collection: str,
    selector: str = OPENAI,
    orderer: str = CROSS_ENCODER,
    regime: Regime = NATIVE,
    candidates: str | None = None,
) -> Comparison:
    return Comparison(
        load_scores(collection, orderer, candidates),
        load_scores(collection, selector, candidates),
        grades(collection, regime.file),
        judged(collection) if regime.judged_only else None,
    )
