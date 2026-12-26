"""On mMARCO-pt the cross-encoder puts the labelled passage first more often. Are the other first passages irrelevant?

Each query has about one labelled passage, so an LLM judge graded the unlabelled passages that some system put first.
"""

import numpy as np

from reranker_pilot.judges import first_passages_of_msmarco, judge_grades
from reranker_pilot.labels import grades
from reranker_pilot.paths import EXPLORATION
from reranker_pilot.reporting import save, table
from reranker_pilot.scores import CROSS_ENCODER
from reranker_pilot.statistics import paired_randomization


def main() -> None:
    gold, judge = grades("msmarco"), judge_grades("msmarco", "search")
    systems = first_passages_of_msmarco()
    queries = sorted(set.intersection(*(set(rankings) for rankings in systems.values())))
    labelled = {
        system: np.array([rankings[query][0] in gold[query] for query in queries], float)
        for system, rankings in systems.items()
    }
    completed = {
        system: np.array(
            [found or judge[query][rankings[query][0]] >= 2 for query, found in zip(queries, labelled[system])], float
        )
        for system, rankings in systems.items()
    }
    result = {
        system: {
            "labelled": float(labelled[system].mean()),
            "labelled_or_graded_relevant": float(completed[system].mean()),
            "p_against_ce": paired_randomization(completed[system], completed[CROSS_ENCODER]),
        }
        for system in systems
    }
    save("first_passage", result, EXPLORATION)

    table(
        "Relevant first passages on mMARCO-pt",
        ["system", "original labels", "completed by the judge", "p against the CE"],
        [[system, *row.values()] for system, row in result.items()],
    )


if __name__ == "__main__":
    main()
