"""Grades given by the LLM judges, stored by query and document id, and which pairs each judge was asked to grade."""

import random
from functools import cache

import numpy as np

from reranker_pilot import pipelines
from reranker_pilot.collections import COMPLETED, STUDY_NAMES, in_test
from reranker_pilot.labels import grades, grades_in, judged
from reranker_pilot.metrics import quadratic_kappa
from reranker_pilot.paths import DERIVED
from reranker_pilot.pilot import OPTIONS, PIPELINES
from reranker_pilot.scores import (
    CROSS_ENCODER,
    GEMINI_LISTWISE,
    JEV,
    OPENAI,
    compare,
    load_scores,
    read_scores,
    stored_ranking,
)
from reranker_pilot.texts import first_stage_run

GEMINI = "gemini-3.5-flash"
GPT = "gpt-5.5"
PILOT_QUERIES = 100
CALIBRATION_PAIRS = 900
POOLED = (pipelines.first_stage, pipelines.cross_encoder, pipelines.decision_model, pipelines.fusion_sum)

SCALES = {
    "3 becomes 2": lambda grade: min(2, grade),
    "one grade lower": lambda grade: max(0, grade - 1),
}

Pair = tuple[str, str]
Rankings = dict[str, list[str]]


def grade_file(judge: str, prompt: str, collection: str):
    return DERIVED / "judge_grades" / judge / prompt / f"{collection}.jsonl"


@cache
def judge_grades(collection: str, prompt: str = "english", judge: str = GEMINI) -> dict[str, dict[str, int]]:
    return grades_in(grade_file(judge, prompt, collection))


def top_pairs(rankings: Rankings, depth: int = 10) -> set[Pair]:
    return {(query, doc) for query, docs in rankings.items() for doc in docs[:depth]}


def pool(collection: str, pooled=POOLED) -> set[Pair]:
    """The first ten documents of every pipeline."""
    comparison = compare(collection)
    return set().union(*[top_pairs(comparison.rankings(pipeline)) for pipeline in pooled])


def flat(labels: dict[str, dict[str, int]]) -> dict[Pair, int]:
    return {(query, doc): grade for query, docs in labels.items() for doc, grade in docs.items()}


def calibration_pairs(collection: str) -> set[Pair]:
    """Pairs with a human grade that the judge also grades, to choose how to map its scale to theirs."""
    return set(sorted(flat(judged(collection)))[:CALIBRATION_PAIRS])


def kappa_by_scale(collection: str) -> dict[str, float]:
    """The assessors used three grades and the judge four, so both ways of merging its grades are tried."""
    human, judge = flat(judged(collection)), flat(judge_grades(collection, "regulatory"))
    pairs = sorted(calibration_pairs(collection) & judge.keys())
    return {
        scale: quadratic_kappa([human[pair] for pair in pairs], [merge(judge[pair]) for pair in pairs])
        for scale, merge in SCALES.items()
    }


def validated_sample() -> list[Pair]:
    """Pairs of JurisTCU labelled in the original collection, to measure how far the judge agrees with it."""
    return random.Random(5).sample(sorted(flat(grades("juristcu", "validated"))), 300)


@cache
def pilot_queries() -> dict[str, list[str]]:
    """Up to 100 random queries per collection for the pilot graded by the judge; BRIGHT has too long documents."""
    rng = np.random.default_rng(22)
    sampled = {}
    for name in STUDY_NAMES + in_test(1, 3, 4, 5):
        queries = compare(name).queries
        if len(queries) > PILOT_QUERIES:
            queries = sorted(rng.choice(queries, PILOT_QUERIES, replace=False).tolist())
        sampled[name] = queries
    return sampled


def pilot_pool(collection: str) -> set[Pair]:
    """What a pilot on those queries needs graded."""
    sampled = set(pilot_queries()[collection])
    return {pair for pair in pool(collection, [PIPELINES[name] for name in OPTIONS]) if pair[0] in sampled}


def depletion_pool() -> set[Pair]:
    """The first ten documents of the pipelines compared on the depleted labels of TREC DL."""
    return pool("trecdl", [PIPELINES[name] for name in ("CE", "DM", "Selection")])


def unjudged_pool(collection: str) -> set[Pair]:
    return pool(collection) - flat(judged(collection)).keys()


def both_orders(collection: str, model: str) -> Rankings:
    """List-wise scores averaged over the original and the reversed presentation order."""
    forward = read_scores(collection, f"dm-list-{model}-en")["pairs"]
    backward = read_scores(collection, f"dm-listrev-{model}-en")["pairs"]
    return {
        query: sorted(docs, key=lambda doc: -(docs[doc]["p"] + backward[query][doc]["p"]))
        for query, docs in forward.items()
    }


def regulation_systems() -> dict[str, Rankings]:
    """Every system whose first ten documents were graded to complete the labels of Regulation-BR."""
    queries = stored_ranking("regulation", CROSS_ENCODER)
    systems = {}
    for method in ("bm25", "e5", "hybrid"):
        run = first_stage_run("regulation", method)
        systems[method] = {query: [doc for doc, _ in run[query]] for query in queries}
    listwise = [f"dm-{order}-{model}-en" for order in ("list", "listrev") for model in ("luna", "jev")]
    for name in (CROSS_ENCODER, GEMINI_LISTWISE, "dm-list-luna-pt", *listwise):
        systems[name] = stored_ranking("regulation", name)
    for name in (OPENAI, JEV, "dm-point-luna-pt"):
        systems[name] = stored_ranking("regulation", name)
        systems[f"{name}, by grade"] = stored_ranking("regulation", name, "run_grade")
    for model in ("luna", "jev"):
        systems[f"dm-list-{model}-en, both orders"] = both_orders("regulation", model)
    return systems


def aneel_systems() -> dict[str, Rankings]:
    run = first_stage_run("aneel", "hybrid")
    systems = {"hybrid": {query: [doc for doc, _ in docs] for query, docs in run.items()}}
    for name in (CROSS_ENCODER, OPENAI, JEV, "dm-list-luna-en", "dm-list-jev-en"):
        systems[name] = stored_ranking("aneel", name)
    for name in (OPENAI, JEV):
        systems[f"{name}, by grade"] = stored_ranking("aneel", name, "run_grade")
    return systems


def compared_top_1() -> dict[str, Rankings]:
    """The systems of Regulation-BR whose first passage was graded by both judges."""
    systems = regulation_systems()
    names = (CROSS_ENCODER, JEV, OPENAI, "dm-list-jev-en", "dm-list-luna-en", GEMINI_LISTWISE, "hybrid")
    return {name: systems[name] for name in names}


def probability_strata() -> dict[str, list[Pair]]:
    """Every candidate of Regulation-BR: the labelled pairs, and the others by the decision model's probability."""
    gold = grades("regulation")
    strata: dict[str, list[Pair]] = {"gold": [], "high": [], "mid": [], "low": []}
    for query, scores in load_scores("regulation", OPENAI).items():
        for doc, p in scores.p.items():
            stratum = "gold" if doc in gold[query] else "high" if p >= 0.9 else "mid" if p >= 0.3 else "low"
            strata[stratum].append((query, doc))
    return strata


def adjudication_sample(size: int = 60) -> dict[str, list[Pair]]:
    """Pairs of each stratum that the judge graded to audit the original labels."""
    strata = probability_strata()
    rng = random.Random(7)
    sizes = {"gold": size, "high": 2 * size, "mid": size, "low": size}
    return {name: rng.sample(pairs, min(sizes[name], len(pairs))) for name, pairs in strata.items()}


def regulatory_pool(collection: str) -> set[Pair]:
    """What the judge graded to complete a corpus with one gold passage per question."""
    systems, depth = (regulation_systems(), 10) if collection == "regulation" else (aneel_systems(), 5)
    pooled = set().union(*[top_pairs(rankings, depth) for rankings in systems.values()])
    return pooled - flat(grades(collection)).keys()


def juristcu_pool() -> set[Pair]:
    """Read from the completed labels: the pool used a first run of Jev with failed calls, which was later repeated."""
    completed = flat(grades("juristcu", COMPLETED.file))
    return completed.keys() - flat(grades("juristcu", "validated")).keys()


def first_passages_of_msmarco() -> dict[str, Rankings]:
    """The systems whose first passage was graded on mMARCO-pt, where each query has about one labelled passage."""
    names = (CROSS_ENCODER, OPENAI, JEV, "dm-list-luna-en", "dm-list-jev-en")
    return {name: stored_ranking("msmarco", name) for name in names}


def second_judge_pairs() -> set[Pair]:
    return set().union(*[top_pairs(rankings, 1) for rankings in compared_top_1().values()])


def pairs_to_judge(judge: str, prompt: str, collection: str) -> list[Pair]:
    """Everything the analyses need from a judge on a collection."""
    if judge == GPT:
        pairs = second_judge_pairs()
    elif prompt == "english":
        pairs = pilot_pool(collection) | (depletion_pool() if collection == "trecdl" else set())
    elif prompt == "search":
        first = set().union(*[top_pairs(rankings, 1) for rankings in first_passages_of_msmarco().values()])
        pairs = first - flat(grades(collection)).keys()
    elif collection == "regulation":
        pairs = regulatory_pool(collection).union(second_judge_pairs(), *adjudication_sample().values())
    elif collection == "aneel":
        pairs = regulatory_pool(collection)
    elif collection == "juristcu":
        pairs = juristcu_pool() | set(validated_sample())
    else:
        pairs = unjudged_pool(collection) | calibration_pairs(collection)
    return sorted(pairs)


SAMPLES = [
    *[(GEMINI, "regulatory", name) for name in ("regulation", "aneel", "ulysses", "normastcu")],
    (GEMINI, "case_law", "juristcu"),
    (GEMINI, "search", "msmarco"),
    *[(GEMINI, "english", name) for name in STUDY_NAMES + in_test(1, 3, 4, 5)],
    (GPT, "regulatory", "regulation"),
]
