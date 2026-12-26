"""Table 2, and wins and losses in the text: every pipeline against the cross-encoder on the 13 study collections."""

from reranker_pilot import pipelines
from reranker_pilot.collections import COLLECTIONS, HUMAN_LABELLED, NATIVE, STUDY_NAMES, Regime, label
from reranker_pilot.reporting import save, table
from reranker_pilot.scores import DECISION_MODELS, compare
from reranker_pilot.statistics import holm, paired_randomization, random_effects, verdict

PIPELINES = {
    "first stage": pipelines.first_stage,
    "CE": pipelines.cross_encoder,
    "DM": pipelines.decision_model,
    "Sum": pipelines.fusion_sum,
    "Selection": pipelines.selection,
}


def evaluate(name: str, regime: Regime) -> dict:
    comparison = compare(name, regime=regime)
    ndcg = {system: comparison.ndcg(pipeline) for system, pipeline in PIPELINES.items()}
    return {
        "queries": len(comparison),
        "ndcg": {system: float(values.mean()) for system, values in ndcg.items()},
        "p_against_ce": {s: paired_randomization(ndcg[s], ndcg["CE"]) for s in ("DM", "Sum", "Selection")},
        "p_selection_against_dm": paired_randomization(ndcg["Selection"], ndcg["DM"]),
        "accepted": float(comparison.accepted().mean()),
        "candidates": float(comparison.list_lengths().mean()),
        "accepted_share": comparison.accepted_share(),
    }


def selection_counts(rows: dict[str, dict]) -> dict:
    """Significant wins and losses of selection against the cross-encoder, before and after Holm's correction."""
    p_values = {name: row["p_against_ce"]["Selection"] for name, row in rows.items()}

    def split(names):
        above = [name for name in names if rows[name]["ndcg"]["Selection"] > rows[name]["ndcg"]["CE"]]
        return {"wins": above, "losses": [name for name in names if name not in above]}

    return {
        "uncorrected": split([name for name, p in p_values.items() if p < 0.05]),
        "holm": split(holm(p_values)),
    }


def pooled_gain(names: list[str], selector: str) -> dict:
    gains = [
        compare(name, selector).ndcg(pipelines.selection) - compare(name, selector).ndcg(pipelines.cross_encoder)
        for name in names
    ]
    return random_effects([gain.mean() for gain in gains], [gain.var(ddof=1) / len(gain) for gain in gains])


def decision_model_verdicts() -> dict:
    """Verdict against the cross-encoder (1 above, -1 below, 0 tie) of each decision model, alone and as selector."""
    verdicts = {}
    for name in STUDY_NAMES:
        verdicts[name] = {}
        for model, system in DECISION_MODELS.items():
            comparison = compare(name, system)
            ce = comparison.ndcg(pipelines.cross_encoder)
            alone, gated = comparison.ndcg(pipelines.decision_model), comparison.ndcg(pipelines.selection)
            verdicts[name][model] = {
                "alone": verdict(alone, ce),
                "selection": verdict(gated, ce),
                "ndcg_alone": float(alone.mean()),
                "ndcg_selection": float(gated.mean()),
            }
    return verdicts


def main() -> None:
    native = {name: evaluate(name, NATIVE) for name in STUDY_NAMES}
    alternative = {
        name: {"file": regime.file, "judged_only": regime.judged_only, **evaluate(name, regime)}
        for name in STUDY_NAMES
        if (regime := COLLECTIONS[name].alternative)
    }
    human = HUMAN_LABELLED
    verdicts = decision_model_verdicts()
    counts = {
        "all 13": selection_counts(native),
        "without Regulation-BR": selection_counts({k: v for k, v in native.items() if k != "regulation"}),
        "human-labelled": selection_counts({k: native[k] for k in human}),
    }
    result = {
        "native": native,
        "alternative": alternative,
        "selection_against_ce": counts,
        "pooled_gain_over_ce": {
            model: {"all 13": pooled_gain(STUDY_NAMES, system), "human-labelled": pooled_gain(human, system)}
            for model, system in DECISION_MODELS.items()
        },
        "verdicts": verdicts,
        "same_verdict_alone": sum(v["OpenAI"]["alone"] == v["Jev"]["alone"] for v in verdicts.values()),
        "jev_selection": {
            "wins": [name for name, v in verdicts.items() if v["Jev"]["selection"] == 1],
            "losses": [name for name, v in verdicts.items() if v["Jev"]["selection"] == -1],
        },
    }
    save("main_table", result)

    columns = ("CE", "DM", "Sum", "Selection")
    table(
        "nDCG@10 under native labels (* p < 0.05 against the CE)",
        ["collection", "n", *columns, "accepted"],
        [
            [
                label(name),
                row["queries"],
                *(f"{row['ndcg'][s]:.3f}{'*' if row['p_against_ce'].get(s, 1) < 0.05 else ''}" for s in columns),
                f"{row['accepted']:.1f}",
            ]
            for name, row in native.items()
        ],
    )
    table(
        "Alternative labels",
        ["collection", *columns],
        [[label(name), *(row["ndcg"][s] for s in columns)] for name, row in alternative.items()],
    )
    for scope, count in counts.items():
        print(scope, {kind: (len(split["wins"]), len(split["losses"])) for kind, split in count.items()})
    gain = result["pooled_gain_over_ce"]["OpenAI"]["all 13"]
    print(f"pooled gain over the CE {gain['estimate']:+.3f} [{gain['interval'][0]:.3f}, {gain['interval'][1]:.3f}]")
    print(f"same verdict for both decision models on {result['same_verdict_alone']} of {len(verdicts)} collections")
    print(
        f"selection by Jev: {len(result['jev_selection']['wins'])} wins, "
        f"{len(result['jev_selection']['losses'])} losses"
    )


if __name__ == "__main__":
    main()
