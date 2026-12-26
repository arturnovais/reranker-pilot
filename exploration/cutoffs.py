"""Does selection depend on the acceptance cut-off? nDCG@10 for cut-offs from 0 to 0.99, with three selectors."""

import numpy as np

from reranker_pilot import pipelines
from reranker_pilot.collections import COMPLETED_ALL_SYSTEMS, JUDGED_ONLY, NATIVE, NEAR_DUPLICATES
from reranker_pilot.paths import EXPLORATION
from reranker_pilot.reporting import save, table
from reranker_pilot.scores import HOSTED, JEV, OPENAI, compare
from reranker_pilot.statistics import verdict

CUTOFFS = (0.0, 0.1, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99)
SELECTORS = {"OpenAI": OPENAI, "Jev": JEV, "hosted": HOSTED}
SAMPLES = {
    "regulation, original labels": ("regulation", NATIVE),
    "regulation, near duplicates": ("regulation", NEAR_DUPLICATES),
    "regulation, completed labels": ("regulation", COMPLETED_ALL_SYSTEMS),
    "trecdl": ("trecdl", NATIVE),
    "bsard": ("bsard", NATIVE),
    "ulysses, judged only": ("ulysses", JUDGED_ONLY),
    "normastcu, judged only": ("normastcu", JUDGED_ONLY),
}


def sweep(name: str, selector: str, regime) -> dict:
    comparison = compare(name, selector, regime=regime)
    ce = comparison.ndcg(pipelines.cross_encoder)
    by_cutoff = {}
    for cutoff in CUTOFFS:
        selection = comparison.ndcg(pipelines.selection, threshold=cutoff)
        by_cutoff[cutoff] = {
            "ndcg": float(selection.mean()),
            "against_ce": verdict(selection, ce),
            "sent_to_ce": float(np.mean(comparison.accepted(cutoff))),
        }
    return {"queries": len(comparison), "CE": float(ce.mean()), "by_cutoff": by_cutoff}


def main() -> None:
    result = {
        title: {sample: sweep(name, selector, regime) for sample, (name, regime) in SAMPLES.items()}
        for title, selector in SELECTORS.items()
    }
    save("cutoffs", result, EXPLORATION)

    for title, samples in result.items():
        table(
            f"nDCG@10 of selection by {title} (* above the cross-encoder, p < 0.05)",
            ["collection", "CE", *CUTOFFS],
            [
                [
                    sample,
                    row["CE"],
                    *(f"{x['ndcg']:.3f}{'*' if x['against_ce'] == 1 else ''}" for x in row["by_cutoff"].values()),
                ]
                for sample, row in samples.items()
            ],
        )


if __name__ == "__main__":
    main()
