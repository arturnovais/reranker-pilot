"""Ask the OpenAI model about every pair the auditors of NormasTCU graded, including those outside the candidate lists.

The probabilities go to results/derived/normastcu_judged_pairs.jsonl, which `exploration.decision_model_as_judge` reads.
"""

from reranker_pilot.clients.decisions import OpenAIDecisions
from reranker_pilot.judges import flat
from reranker_pilot.labels import judged, write_jsonl
from reranker_pilot.paths import DERIVED
from reranker_pilot.prompts import ENGLISH
from reranker_pilot.texts import passage_texts, query_texts


def main() -> None:
    pairs = sorted(flat(judged("normastcu")))
    queries, passages = query_texts("normastcu"), passage_texts("normastcu", {doc for _, doc in pairs})
    client = OpenAIDecisions()
    results = client.ask_all([client.about_passage(ENGLISH, queries[query], passages[doc]) for query, doc in pairs])
    rows = [
        {"qid": query, "docid": doc, "p": result["answer"]["answers"]["answers"]["p"]}
        for (query, doc), result in zip(pairs, results)
        if "answer" in result
    ]
    write_jsonl(DERIVED / "normastcu_judged_pairs.jsonl", rows)
    print(f"stored {len(rows)} of {len(pairs)} pairs")


if __name__ == "__main__":
    main()
