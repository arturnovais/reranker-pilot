"""Recompute the tables, figures and quoted numbers of the paper from the stored scores, without network or API keys.

python reproduce.py                 the paper
python reproduce.py --exploration   also the analyses that the paper does not report
"""

import argparse
import time
from importlib import import_module

import figures
from reranker_pilot.paths import ROOT
from reranker_pilot.reporting import table

PAPER = {
    "collections_table": "Table 1",
    "main_table": "Table 2; wins, losses and pooled gain (RQ1, RQ2)",
    "hedge": "Table 3; cut-off on the gap between the rankers (RQ2)",
    "new_collections": "Table 4",
    "pilot_policies": "Table 5, first cross-encoder",
    "second_cross_encoder": "Tables 3 and 5, second cross-encoder (RQ3)",
    "costs": "Table 6; break-even and pipeline costs (RQ3)",
    "cost_aware_pilot": "Table 7",
    "calibration": "Figure 2; calibration (RQ1)",
    "budget_quality": "Figure 3; truncation, cascades, uncertain band (RQ2)",
    "pilot_budget": "Figure 4; adaptive pilots, Proposition 1 (RQ3)",
    "label_regimes": "Figure 5; judged share of the top 10 (RQ1, RQ4)",
    "accept_counts": "Pipelines: shuffled accept counts",
    "judge_agreement": "Setup: agreement of the LLM judge",
    "run_variation": "RQ1: repeated runs of Jev",
    "thresholds": "RQ2: threshold chosen on other collections",
    "equivalence": "RQ2: equivalence with fusion and with the looser gate",
    "when_selection_helps": "RQ2: 67 and 56 combinations of selector and orderer",
    "preregistered_tests": "RQ3: outcome of Tests 1 to 7",
    "pilot_judge": "RQ3: pilot graded by the LLM judge",
    "label_free_checks": "RQ3: two label-free checks",
    "pilot_judged_only": "RQ3: pilot on judged-only lists",
    "pool_depletion": "RQ4: depletion with known truth",
    "completed_pools": "RQ4: completing the pool with an LLM judge",
    "prompt_variants": "Limitations: alternative prompts and list-wise variant",
}
FIGURES = {
    "teaser": "Figure 1",
    "calibration": "Figure 2",
    "budget": "Figure 3",
    "pilot_budget": "Figure 4",
    "regimes": "Figure 5",
}


def run(package: str, name: str) -> list[str]:
    print(f"\n[{package}/{name}.py]")
    start = time.perf_counter()
    import_module(f"{package}.{name}").main()
    return [f"{package}/{name}.py", f"results/{package}/{name}.json", f"{time.perf_counter() - start:.0f}"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exploration", action="store_true", help="also run the analyses the paper does not report")
    options = parser.parse_args()
    rows = [[item, *run("analysis", name)] for name, item in PAPER.items()]
    figures.main()
    rows += [[item, "figures.py", f"figures/{name}.pdf", ""] for name, item in FIGURES.items()]
    if options.exploration:
        names = sorted(path.stem for path in (ROOT / "exploration").glob("*.py"))
        rows += [["not in the paper", *run("exploration", name)] for name in names]
    table("What was computed", ["paper", "script", "output", "seconds"], rows)


if __name__ == "__main__":
    main()
