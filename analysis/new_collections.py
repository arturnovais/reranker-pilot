"""Table 4: every pipeline on the new collections of the seven pre-registered tests."""

import numpy as np

from reranker_pilot import pipelines
from reranker_pilot.collections import COLLECTIONS, NEW, label
from reranker_pilot.pilot import PIPELINES
from reranker_pilot.reporting import save, table
from reranker_pilot.scores import JEV, OPENAI, compare, is_scored
from reranker_pilot.statistics import verdict

SYSTEMS = {"OpenAI": OPENAI, "Jev": JEV}
MARKS = {1: "+", 0: "", -1: "-"}


def evaluate(name: str, system: str) -> dict:
    comparison = compare(name, system)
    ndcg = {pipeline: comparison.ndcg(rank) for pipeline, rank in PIPELINES.items()}
    return {
        "queries": len(comparison),
        "first stage": float(comparison.ndcg(pipelines.first_stage).mean()),
        **{pipeline: float(values.mean()) for pipeline, values in ndcg.items()},
        "accepted": float(comparison.accepted().mean()),
        "against_ce": {pipeline: verdict(ndcg[pipeline], ndcg["CE"]) for pipeline in ("DM", "Sum", "Selection")},
        "selection_against_dm": verdict(ndcg["Selection"], ndcg["DM"]),
    }


def bright(rows: dict[str, dict]) -> dict:
    """The five domains of Test 2 as one row; a verdict stands when it holds on each of them."""
    domains = [row for name, row in rows.items() if COLLECTIONS[name].test == 2]

    def shared(verdicts: set[int]) -> int:
        return verdicts.pop() if len(verdicts) == 1 else 0

    return {
        "queries": sum(row["queries"] for row in domains),
        **{key: float(np.mean([row[key] for row in domains])) for key in ("first stage", *PIPELINES, "accepted")},
        "against_ce": {
            pipeline: shared({row["against_ce"][pipeline] for row in domains})
            for pipeline in ("DM", "Sum", "Selection")
        },
        "selection_against_dm": shared({row["selection_against_dm"] for row in domains}),
    }


def main() -> None:
    result = {}
    for model, system in SYSTEMS.items():
        scored = [collection.name for collection in NEW if is_scored(collection.name, system)]
        result[model] = {name: evaluate(name, system) for name in scored}
        result[model]["bright"] = bright(result[model])
    result["selection_significantly_below_dm"] = [
        name for name, row in result["OpenAI"].items() if row["selection_against_dm"] == -1
    ]
    save("new_collections", result)

    def cell(row: dict, pipeline: str) -> str:
        above_dm = "†" if pipeline == "Selection" and row["selection_against_dm"] == 1 else ""
        return f"{row[pipeline]:.3f}{MARKS[row['against_ce'].get(pipeline, 0)]}{above_dm}"

    jev = result["Jev"]
    table(
        "nDCG@10 on the new collections (+ or -: significantly above or below the CE; †: above the DM alone)",
        ["collection", "test", "n", "CE", "DM", "Sum", "accepted", "Selection", "Jev selection"],
        [
            [
                label(name),
                "2" if name == "bright" else COLLECTIONS[name].test,
                row["queries"],
                *(cell(row, pipeline) for pipeline in ("CE", "DM", "Sum")),
                f"{row['accepted']:.1f}",
                cell(row, "Selection"),
                cell(jev[name], "Selection") if name in jev else "not run",
            ]
            for name, row in result["OpenAI"].items()
        ],
    )
    print(f"selection significantly below the DM alone: {result['selection_significantly_below_dm'] or 'never'}")


if __name__ == "__main__":
    main()
