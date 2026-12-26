"""Scope: does another way of asking the OpenAI decision model change its verdict against the cross-encoder?"""

import numpy as np

from reranker_pilot import pipelines
from reranker_pilot.collections import JUDGED_ONLY, NATIVE, STUDY_NAMES, label
from reranker_pilot.reporting import save, table
from reranker_pilot.scores import OPENAI, compare, is_scored
from reranker_pilot.statistics import paired_randomization, verdict

VARIANTS = {
    "search wording": "dm-point-luna-enrel",
    "Portuguese": "dm-point-luna-pt",
    "list-wise": "dm-list-luna-en",
}
SHALLOW = ("normastcu", "ulysses")
SIGNS = {1: "above", 0: "same", -1: "below"}


def against(name: str, system: str, regime) -> dict:
    original, variant = compare(name, OPENAI, regime=regime), compare(name, system, regime=regime)
    shared = sorted(set(original.queries) & set(variant.queries))
    rows_original = [original.queries.index(query) for query in shared]
    rows_variant = [variant.queries.index(query) for query in shared]

    def scores(comparison, rows, pipeline) -> np.ndarray:
        return comparison.ndcg(pipeline)[rows]

    ce = scores(original, rows_original, pipelines.cross_encoder)
    result = {"queries": len(shared), "CE": float(ce.mean())}
    for pipeline, function in (("DM", pipelines.decision_model), ("Selection", pipelines.selection)):
        before = scores(original, rows_original, function)
        after = scores(variant, rows_variant, function)
        result[pipeline] = {
            "original": float(before.mean()),
            "variant": float(after.mean()),
            "p_variant_against_original": paired_randomization(after, before),
            "verdict_original": verdict(before, ce),
            "verdict_variant": verdict(after, ce),
        }
    return result


def main() -> None:
    result = {
        variant: {
            f"{name}, {title}": against(name, system, regime)
            for name in STUDY_NAMES
            if is_scored(name, system)
            for title, regime in (("native", NATIVE), ("judged only", JUDGED_ONLY))
            if title == "native" or name in SHALLOW
        }
        for variant, system in VARIANTS.items()
    }
    save("prompt_variants", result)
    for variant, rows in result.items():
        table(
            f"OpenAI decision model, {variant}",
            ["collection", "labels", "CE", "DM", "DM, variant", "p", "against the CE", "variant against the CE"],
            [
                [
                    label(key.split(", ")[0]),
                    key.split(", ")[1],
                    row["CE"],
                    row["DM"]["original"],
                    row["DM"]["variant"],
                    row["DM"]["p_variant_against_original"],
                    SIGNS[row["DM"]["verdict_original"]],
                    SIGNS[row["DM"]["verdict_variant"]],
                ]
                for key, row in rows.items()
            ],
        )


if __name__ == "__main__":
    main()
