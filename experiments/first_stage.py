"""Retrieve the 100 best passages per query, with BM25 or with an embedding model fused with BM25.

python -m experiments.first_stage bm25 nq quora
python -m experiments.first_stage bgem3 bsard
"""

import argparse
import json
from typing import NamedTuple

import numpy as np

from reranker_pilot.collections import COLLECTIONS
from reranker_pilot.paths import EMBEDDINGS, FIRST_STAGE
from reranker_pilot.texts import first_stage_run, passage_texts, query_texts

DEPTH = 100
RRF_CONSTANT = 60
WITH_THEIR_OWN_CANDIDATES = ("juristcu", "quati")

Run = dict[str, list[list]]


class Embedder(NamedTuple):
    model: str
    hybrid: str
    query_prefix: str = ""
    passage_prefix: str = ""


EMBEDDERS = {
    "e5": Embedder("intfloat/multilingual-e5-base", "hybrid", "query: ", "passage: "),
    "e5large": Embedder("intfloat/multilingual-e5-large", "hybrid-e5large", "query: ", "passage: "),
    "bgem3": Embedder("BAAI/bge-m3", "hybrid-bgem3"),
    "qwen3emb": Embedder(
        "Qwen/Qwen3-Embedding-0.6B",
        "hybrid-qwen3emb",
        "Instruct: Given a question, retrieve passages that answer the question\nQuery: ",
    ),
}


def bm25(collection: str, language: str) -> Run:
    import bm25s
    import Stemmer

    queries, passages = query_texts(collection), passage_texts(collection)
    options = {
        "stopwords": "en" if language == "english" else "pt",
        "stemmer": Stemmer.Stemmer(language),
        "show_progress": False,
    }
    retriever = bm25s.BM25()
    retriever.index(bm25s.tokenize(list(passages.values()), **options), show_progress=False)
    found, scores = retriever.retrieve(bm25s.tokenize(list(queries.values()), **options), k=DEPTH, show_progress=False)
    docs = list(passages)
    return {
        query: [[docs[index], float(score)] for index, score in zip(found[row], scores[row])]
        for row, query in enumerate(queries)
    }


def passage_vectors(embedder: Embedder, model, passages: dict[str, str]) -> np.ndarray:
    """Vectors are kept per passage id, because the collections with hard negatives contain the ones without them."""
    path = EMBEDDINGS / f"{embedder.model.replace('/', '_')}.npz"
    vectors = {}
    if path.exists():
        stored = np.load(path)
        vectors = dict(zip(stored["ids"].tolist(), stored["vecs"]))
    missing = sorted((doc for doc in passages if doc not in vectors), key=lambda doc: -len(passages[doc]))
    if missing:
        texts = [embedder.passage_prefix + passages[doc] for doc in missing]
        vectors.update(
            zip(missing, model.encode(texts, batch_size=16, normalize_embeddings=True, show_progress_bar=True))
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, ids=np.array(list(vectors)), vecs=np.stack(list(vectors.values())))
    return np.stack([vectors[doc] for doc in passages])


def dense(collection: str, embedder: Embedder) -> Run:
    from sentence_transformers import SentenceTransformer

    queries, passages = query_texts(collection), passage_texts(collection)
    model = SentenceTransformer(embedder.model)
    model.max_seq_length = 512
    vectors = passage_vectors(embedder, model, passages)
    texts = [embedder.query_prefix + text for text in queries.values()]
    similarity = model.encode(texts, batch_size=64, normalize_embeddings=True) @ vectors.T
    docs = list(passages)
    return {
        query: [[docs[index], float(row[index])] for index in np.argsort(-row)[:DEPTH]]
        for query, row in zip(queries, similarity)
    }


def reciprocal_rank_fusion(runs: list[Run]) -> Run:
    fused = {}
    for query in runs[0]:
        scores: dict[str, float] = {}
        for run in runs:
            for rank, (doc, _) in enumerate(run[query], 1):
                scores[doc] = scores.get(doc, 0.0) + 1 / (RRF_CONSTANT + rank)
        fused[query] = [[doc, score] for doc, score in sorted(scores.items(), key=lambda item: -item[1])[:DEPTH]]
    return fused


def store(collection: str, method: str, run: Run) -> None:
    path = FIRST_STAGE / collection / f"{method}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(run))
    print(f"wrote {path.relative_to(FIRST_STAGE.parents[1])}")


def main() -> None:
    names = [name for name in COLLECTIONS if name not in WITH_THEIR_OWN_CANDIDATES]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("method", choices=["bm25", *EMBEDDERS])
    parser.add_argument("collections", nargs="+", choices=names, metavar="collection")
    options = parser.parse_args()
    for name in options.collections:
        if options.method == "bm25":
            store(name, "bm25", bm25(name, COLLECTIONS[name].bm25_language))
            continue
        embedder = EMBEDDERS[options.method]
        store(name, options.method, dense(name, embedder))
        runs = [first_stage_run(name, method) for method in ("bm25", options.method)]
        store(name, embedder.hybrid, reciprocal_rank_fusion(runs))
    if options.method == "bm25" and "trecdl" in options.collections:
        # Both versions of TREC DL re-rank the same passages, so the Portuguese one takes the English candidates.
        store("trecdl-pt", COLLECTIONS["trecdl-pt"].first_stage, first_stage_run("trecdl", "bm25"))


if __name__ == "__main__":
    main()
