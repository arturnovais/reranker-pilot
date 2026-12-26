"""Write the alternative labels of the study: near-duplicates of the gold passage, and pools completed by the LLM judge.

The completed pools need only the stored grades of the judge. The near-duplicates need the texts of the collection.
"""

from reranker_pilot.collections import COLLECTIONS, COMPLETED, COMPLETED_ALL_SYSTEMS, NEAR_DUPLICATES
from reranker_pilot.judges import SCALES, flat, judge_grades, kappa_by_scale, regulatory_pool, unjudged_pool
from reranker_pilot.labels import grades, judged, write_jsonl
from reranker_pilot.paths import LABELS
from reranker_pilot.texts import first_stage_run, passage_texts, query_texts

SHINGLE = 8
SHARED_SHINGLES = 0.5

Rows = list[tuple[str, str, int]]


def write(collection: str, file: str, rows: Rows) -> None:
    write_jsonl(
        LABELS / collection / f"{file}.jsonl",
        ({"qid": query, "docid": doc, "rel": grade} for query, doc, grade in rows),
    )
    print(f"{collection}: {len(rows)} labels in {file}.jsonl")


def shingles(text: str) -> set[str]:
    text = " ".join(text.lower().split())
    return {text[start : start + SHINGLE] for start in range(0, max(1, len(text) - SHINGLE), 2)}


def near_duplicates(collection: str) -> Rows:
    """Candidates that share half of the 8-character pieces of the shorter text with the gold passage."""
    entry = COLLECTIONS[collection]
    run, gold = first_stage_run(collection, entry.first_stage), grades(collection)
    candidates = {query: [doc for doc, _ in run[query][: entry.depth]] for query in query_texts(collection)}
    wanted = {doc for docs in (*candidates.values(), *gold.values()) for doc in docs}
    pieces = {doc: shingles(text) for doc, text in passage_texts(collection, wanted).items()}

    def repeats(doc: str, original: str) -> bool:
        a, b = pieces[doc], pieces[original]
        return len(a & b) / max(1, min(len(a), len(b))) >= SHARED_SHINGLES

    rows = []
    for query, docs in candidates.items():
        found = {doc for doc in docs if any(repeats(doc, original) for original in gold[query])}
        rows += [(query, doc, 1) for doc in sorted(found | gold[query].keys())]
    return rows


def one_gold_completed(collection: str) -> Rows:
    """The gold passage keeps the highest grade and every other pooled passage gets the judge's."""
    judge = flat(judge_grades(collection, "regulatory"))
    gold = [(query, doc, 3) for query, docs in grades(collection).items() for doc in docs]
    return gold + [(*pair, judge[pair]) for pair in sorted(regulatory_pool(collection) & judge.keys())]


def shallow_pool_completed(collection: str) -> Rows:
    """Human grades are kept; the judge's are merged to three grades, in the way that agrees best with the assessors."""
    human, judge = flat(judged(collection)), flat(judge_grades(collection, "regulatory"))
    kappas = kappa_by_scale(collection)
    merge = SCALES[max(kappas, key=kappas.get)]
    completed = human | {pair: merge(judge[pair]) for pair in unjudged_pool(collection) & judge.keys()}
    return [(*pair, grade) for pair, grade in sorted(completed.items()) if grade > 0]


def juristcu_completed() -> Rows:
    original, judge = flat(grades("juristcu", "validated")), flat(judge_grades("juristcu", "case_law"))
    rows = [(*pair, grade) for pair, grade in original.items()]
    return rows + [(*pair, judge[pair]) for pair in sorted(judge.keys() - original.keys())]


def main() -> None:
    write("juristcu", COMPLETED.file, juristcu_completed())
    for name in ("ulysses", "normastcu"):
        write(name, COMPLETED.file, shallow_pool_completed(name))
    for name in ("regulation", "aneel"):
        write(name, COMPLETED_ALL_SYSTEMS.file, one_gold_completed(name))
        write(name, NEAR_DUPLICATES.file, near_duplicates(name))


if __name__ == "__main__":
    main()
