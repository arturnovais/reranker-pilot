"""Does the list-wise variant of the OpenAI model favour some positions of the list, and can that be corrected?

Two settings: the correct passage of 100 questions placed on purpose at positions 1, 15 and 30, and the usual
candidates read in both directions.
"""

import numpy as np

from reranker_pilot import pipelines
from reranker_pilot.collections import COLLECTIONS, COMPLETED_ALL_SYSTEMS, NATIVE
from reranker_pilot.labels import grades, read_jsonl
from reranker_pilot.metrics import ndcg
from reranker_pilot.paths import DERIVED, EXPLORATION
from reranker_pilot.pipelines import order
from reranker_pilot.reporting import save, table
from reranker_pilot.scores import OPENAI, compare, read_scores
from reranker_pilot.statistics import paired_randomization

POSITIONS = (1, 15, 30)
METHODS = {
    "as given": (),
    "averaged with the reversed list": ("reversed",),
    "averaged with two random lists": ("random 1", "random 2"),
    "divided by the bias of each position": (),
}
FORWARD, REVERSED = "dm-list-luna-en", "dm-listrev-luna-en"
SETTINGS = [("regulation", NATIVE), ("regulation", COMPLETED_ALL_SYSTEMS), ("trecdl", NATIVE), ("bsard", NATIVE)]


def placed_lists() -> dict[str, dict[tuple, dict]]:
    """The answers about the lists built on purpose, by question, position of the correct passage and order."""
    lists: dict[str, dict[tuple, dict]] = {}
    for row in read_jsonl(DERIVED / "correct_positions.jsonl"):
        lists.setdefault(row["qid"], {})[row["placed"], row["order"]] = row
    return dict(sorted(lists.items()))


def position_bias(lists: list[dict[tuple, dict]]) -> np.ndarray:
    """Probability that each position gets in random lists, 1 meaning no preference."""
    given = [np.array(shown[None, f"random {draw}"]["p"]) for shown in lists for draw in (1, 2)]
    share = np.mean([p / p.sum() for p in given if p.sum() > 0], axis=0)
    return np.maximum(share, 1e-3) * len(share)


def corrected(shown: dict[tuple, dict], position: int, method: str, bias: np.ndarray) -> dict[str, float]:
    row = shown[position, "as given"]
    if method == "divided by the bias of each position":
        adjusted = np.array(row["p"]) / bias
        return dict(zip(row["docs"], adjusted / adjusted.sum()))
    answers = [dict(zip(row["docs"], row["p"]))]
    for other in METHODS[method]:
        extra = shown[position if other == "reversed" else None, other]
        answers.append(dict(zip(extra["docs"], extra["p"])))
    return {doc: float(np.mean([answer[doc] for answer in answers])) for doc in row["docs"]}


def placed_on_purpose() -> dict:
    """How often the correct passage gets the highest probability. The bias is learned on the other half."""
    lists = list(placed_lists().values())
    bias = [position_bias(lists[1 - half :: 2]) for half in (0, 1)]
    result = {}
    for method, other_orders in METHODS.items():
        first = {position: [] for position in POSITIONS}
        for index, shown in enumerate(lists):
            for position in POSITIONS:
                scores = corrected(shown, position, method, bias[index % 2])
                first[position].append(float(max(scores, key=scores.get) == shown[position, "as given"]["correct"]))
        result[method] = {
            "calls": 1 + len(other_orders),
            "chosen": {position: float(np.mean(values)) for position, values in first.items()},
            "p_first_against_last": paired_randomization(np.array(first[1]), np.array(first[30])),
        }
    return {"methods": result, "bias_by_position": position_bias(lists).tolist()}


def answered(collection: str) -> tuple[dict, dict]:
    """The answers for the forward and the reversed list, on the queries where both calls worked."""
    forward, backward = (read_scores(collection, system)["pairs"] for system in (FORWARD, REVERSED))
    queries = [
        query
        for query in sorted(grades(collection))
        if query in forward
        and query in backward
        and not any("error" in pair for pair in [*forward[query].values(), *backward[query].values()])
    ]
    return {query: forward[query] for query in queries}, {query: backward[query] for query in queries}


def where_probability_goes(answers: dict) -> dict:
    size = max(len(pairs) for pairs in answers.values())
    mass, first = np.zeros(size), np.zeros(size)
    for pairs in answers.values():
        for pair in pairs.values():
            mass[pair["pos"] - 1] += pair["p"]
        first[max(pairs.values(), key=lambda pair: pair["p"])["pos"] - 1] += 1
    return {
        "probability_on_first_5": float(mass[:5].sum() / mass.sum()),
        "probability_on_last_5": float(mass[-5:].sum() / mass.sum()),
        "first_position_chosen": float(first[0] / first.sum()),
        "last_position_chosen": float(first[-1] / first.sum()),
    }


def usual_candidates(collection: str, regime) -> dict:
    forward, backward = answered(collection)
    labels = grades(collection, regime.file)
    bias = position_bias(list(placed_lists().values()))
    rankings = {
        "one passage per call": lambda query: pipelines.decision_model(compare(collection, OPENAI).candidates[query]),
        "forward": lambda query: ranked(forward[query]),
        "reversed": lambda query: ranked(backward[query]),
        "average of both": lambda query: order(
            docs_in_order(forward[query]),
            {doc: pair["p"] + backward[query][doc]["p"] for doc, pair in forward[query].items()},
        ),
    }
    if collection == "regulation":
        rankings["forward, divided by the bias of each position"] = lambda query: order(
            docs_in_order(forward[query]),
            {doc: pair["p"] / bias[pair["pos"] - 1] for doc, pair in forward[query].items()},
        )
    values = {
        title: np.array([ndcg(ranking(query), labels[query]) for query in forward])
        for title, ranking in rankings.items()
    }
    return {
        "queries": len(forward),
        "ndcg": {title: float(per_query.mean()) for title, per_query in values.items()},
        "p_against_forward": {
            title: paired_randomization(per_query, values["forward"])
            for title, per_query in values.items()
            if title != "forward"
        },
        "forward": where_probability_goes(forward),
        "reversed": where_probability_goes(backward),
        "best_passage_changes": float(np.mean([best(forward[query]) != best(backward[query]) for query in forward])),
    }


def docs_in_order(pairs: dict) -> list[str]:
    return sorted(pairs, key=lambda doc: pairs[doc]["pos"])


def ranked(pairs: dict) -> list[str]:
    """Ties keep the order in which the model saw the passages."""
    return order(docs_in_order(pairs), {doc: pair["p"] for doc, pair in pairs.items()})


def best(pairs: dict) -> str:
    return max(pairs, key=lambda doc: pairs[doc]["p"])


def main() -> None:
    result = {
        "placed_on_purpose": placed_on_purpose(),
        "usual_candidates": {
            f"{collection}, {regime.file}": usual_candidates(collection, regime) for collection, regime in SETTINGS
        },
    }
    save("list_positions", result, EXPLORATION)

    table(
        "Correct passage chosen, by its position in the list",
        ["method", "calls", *POSITIONS, "p (1 against 30)"],
        [
            [method, x["calls"], *(f"{share:.0%}" for share in x["chosen"].values()), x["p_first_against_last"]]
            for method, x in result["placed_on_purpose"]["methods"].items()
        ],
    )
    table(
        "nDCG@10 on the usual candidates",
        ["collection", "forward", "reversed", "average", "one passage per call", "best passage changes"],
        [
            [
                f"{COLLECTIONS[name.split(',')[0]].label},{name.split(',')[1]}",
                *(x["ndcg"][key] for key in ("forward", "reversed", "average of both", "one passage per call")),
                f"{x['best_passage_changes']:.0%}",
            ]
            for name, x in result["usual_candidates"].items()
        ],
    )


if __name__ == "__main__":
    main()
