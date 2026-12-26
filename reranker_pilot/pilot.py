"""Simulated pilots: label a few random queries of a collection and deploy the pipeline that scores best on them."""

from collections.abc import Callable, Iterable
from typing import NamedTuple

import numpy as np

from reranker_pilot import pipelines
from reranker_pilot.collections import family
from reranker_pilot.scores import CROSS_ENCODER, OPENAI, Comparison, compare
from reranker_pilot.statistics import resamples

PILOT_SIZE = 20
DRAWS = 300
PIPELINES = {
    "CE": pipelines.cross_encoder,
    "DM": pipelines.decision_model,
    "Selection": pipelines.selection,
    "Sum": pipelines.fusion_sum,
}
OPTIONS = ("CE", "Selection", "Sum")


class Choice(NamedTuple):
    """The deployed pipeline, and what the pilot cost in labelled queries and judged documents."""

    pipeline: str
    queries: int = 0
    judgements: int = 0


class Simulation:
    """One collection as a pilot sees it: nDCG@10 per query of every pipeline it can deploy."""

    def __init__(self, comparison: Comparison):
        self.ndcg = {name: comparison.ndcg(pipeline) for name, pipeline in PIPELINES.items()}
        self.ce_share = {"CE": 1.0, "Sum": 1.0, "Selection": comparison.accepted_share(), "DM": 0.0}
        self.size = len(comparison)
        self._comparison = comparison
        self._pool_sizes: dict[frozenset, np.ndarray] = {}

    def pool_sizes(self, options: Iterable[str]) -> np.ndarray:
        """Documents to judge per query: the union of the top-10 lists of the pipelines."""
        key = frozenset(options)
        if key not in self._pool_sizes:
            rankings = [self._comparison.rankings(PIPELINES[name]) for name in key]
            self._pool_sizes[key] = np.array(
                [
                    len({doc for ranking in rankings for doc in ranking[query][:10]})
                    for query in self._comparison.queries
                ]
            )
        return self._pool_sizes[key]

    def best(self, queries: np.ndarray, options=OPTIONS, penalty: dict[str, float] | None = None) -> str:
        """The pipeline with the highest mean on these queries, minus its cost when one is given."""
        penalty = penalty or dict.fromkeys(options, 0.0)
        return max(options, key=lambda name: self.ndcg[name][queries].mean() - penalty[name])

    def shortfall(self, pipeline: str, queries: np.ndarray) -> float:
        """How far a pipeline falls below the better of the cross-encoder and the decision model alone."""
        better = max(self.ndcg["CE"][queries].mean(), self.ndcg["DM"][queries].mean())
        return float(better - self.ndcg[pipeline][queries].mean())


Policy = Callable[[Simulation, np.ndarray], Choice]


def always(pipeline: str) -> Policy:
    return lambda simulation, order: Choice(pipeline)


def pilot(size: int = PILOT_SIZE, options=OPTIONS, penalty: dict[str, float] | None = None) -> Policy:
    def policy(simulation: Simulation, order: np.ndarray) -> Choice:
        labelled = order[:size]
        judgements = int(simulation.pool_sizes(options)[labelled].sum())
        return Choice(simulation.best(labelled, options, penalty), size, judgements)

    return policy


FIXED_POLICIES = {f"{name} always": always(name) for name in OPTIONS}


class Outcomes(NamedTuple):
    """What a policy did over the simulated pilots of one collection."""

    shortfall: list[float]
    choices: list[Choice]

    def picks(self, options=OPTIONS) -> dict[str, float]:
        """How often each pipeline was deployed."""
        deployed = [choice.pipeline for choice in self.choices]
        return {name: deployed.count(name) / len(deployed) for name in options}


def simulate(
    simulation: Simulation,
    policies: dict[str, Policy],
    rng: np.random.Generator,
    scored_after: int = PILOT_SIZE,
    draws: int = DRAWS,
) -> dict[str, Outcomes]:
    """Every policy sees the same random order of the queries and is scored on those after the pilot."""
    outcomes = {name: Outcomes([], []) for name in policies}
    for _ in range(draws):
        order = rng.permutation(simulation.size)
        for name, policy in policies.items():
            choice = policy(simulation, order)
            outcomes[name].shortfall.append(simulation.shortfall(choice.pipeline, order[scored_after:]))
            outcomes[name].choices.append(choice)
    return outcomes


def by_family(per_collection: dict[str, float]) -> dict[str, float]:
    """Mean per collection, with the five BRIGHT domains of Test 2 averaged into one."""
    groups: dict[str, list[float]] = {}
    for name, value in per_collection.items():
        groups.setdefault(family(name), []).append(value)
    return {name: float(np.mean(values)) for name, values in groups.items()}


def mean_and_worst(values: dict[str, float], names: Iterable[str] | None = None) -> dict:
    names = list(names or values)
    worst = max(names, key=values.get)
    return {"mean": float(np.mean([values[name] for name in names])), "worst": values[worst], "worst_collection": worst}


def evaluate_policies(
    names: list[str],
    policies: dict[str, Policy],
    rng: np.random.Generator,
    selector: str = OPENAI,
    orderer: str = CROSS_ENCODER,
    scored_after: int = PILOT_SIZE,
) -> dict[str, dict]:
    return evaluate({name: Simulation(compare(name, selector, orderer)) for name in names}, policies, rng, scored_after)


def evaluate(
    simulations: dict[str, Simulation],
    policies: dict[str, Policy],
    rng: np.random.Generator,
    scored_after: int = PILOT_SIZE,
) -> dict[str, dict]:
    """Shortfall, cross-encoder use and labelling effort of each policy, per collection and over all of them."""
    outcomes = {name: simulate(simulation, policies, rng, scored_after) for name, simulation in simulations.items()}

    def average(policy: str, value: Callable[[str, Choice], float]) -> float:
        per_collection = {
            name: np.mean([value(name, choice) for choice in by_policy[policy].choices])
            for name, by_policy in outcomes.items()
        }
        return float(np.mean(list(by_family(per_collection).values())))

    evaluation = {}
    for policy in policies:
        shortfall = by_family({name: np.mean(by_policy[policy].shortfall) for name, by_policy in outcomes.items()})
        evaluation[policy] = {
            **mean_and_worst(shortfall),
            "p95_single_pilot": float(
                np.percentile([x for by_policy in outcomes.values() for x in by_policy[policy].shortfall], 95)
            ),
            "ce_share": average(policy, lambda name, choice: simulations[name].ce_share[choice.pipeline]),
            "queries": average(policy, lambda name, choice: choice.queries),
            "judgements": average(policy, lambda name, choice: choice.judgements),
            "per_collection": shortfall,
        }
    return evaluation


def hedge(ndcg: dict[str, np.ndarray], rng: np.random.Generator) -> tuple[float, float]:
    """Selection minus the better ranker, and its variance over resamples that pick the better ranker again."""
    ce, dm, selection = ndcg["CE"], ndcg["DM"], ndcg["Selection"]
    index = resamples(len(ce), rng)
    better = np.maximum(ce[index].mean(axis=1), dm[index].mean(axis=1))
    variance = (selection[index].mean(axis=1) - better).var(ddof=1)
    return float(selection.mean() - max(ce.mean(), dm.mean())), float(variance)
