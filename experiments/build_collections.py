"""Download the public sources and write the queries, passages and labels of each collection under data/eval.

python -m experiments.build_collections nq quora
python -m experiments.build_collections --all
"""

import argparse
import ast
import csv
import gzip
import json
import random
from collections.abc import Callable, Iterable
from functools import partial
from pathlib import Path

import httpx
import pandas as pd

from experiments.sources import hub_file, hub_table
from reranker_pilot.clients.generative import GeminiTranslator
from reranker_pilot.collections import COLLECTIONS
from reranker_pilot.labels import read_jsonl, write_jsonl
from reranker_pilot.paths import DERIVED, FIRST_STAGE, LABELS, RAW
from reranker_pilot.triplets import build_set

TREC_PASSAGES = "https://msmarco.z22.web.core.windows.net/msmarcoranking/msmarco-passagetest{year}-top1000.tsv.gz"
TREC_LABELS = "https://trec.nist.gov/data/deep/{year}qrels-pass.txt"
TREC_YEARS = (2019, 2020)
SHUFFLED = {name for name, entry in COLLECTIONS.items() if entry.test in (1, 3, 4, 5, 7)} - {"webis-touche2020"}

Labels = list[tuple[str, str, int]]


def write_collection(name: str, queries: dict[str, str], passages: dict[str, str], labels: Labels) -> None:
    """Keep the queries with a relevant document. Labels of irrelevant pairs, when published, go to a second file."""
    answerable = {query for query, _, grade in labels if grade > 0}
    kept = [{"qid": query, "text": text} for query, text in queries.items() if query in answerable]
    if name in SHUFFLED:
        random.Random(0).shuffle(kept)
    rows = [{"qid": query, "docid": doc, "rel": grade} for query, doc, grade in labels if query in answerable]
    folder = LABELS / name
    write_jsonl(folder / "queries.jsonl", kept)
    write_jsonl(folder / "corpus.jsonl", ({"docid": doc, "text": text} for doc, text in passages.items()))
    write_jsonl(folder / "qrels.jsonl", (row for row in rows if row["rel"] > 0))
    if name in PUBLISH_IRRELEVANT:
        write_jsonl(folder / "judged.jsonl", rows)
    print(f"{name}: {len(kept)} queries, {len(passages)} passages, {len(rows)} labels")


def write_json(path: Path, content) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content))


def titled(title: str | None, text: str | None) -> str:
    return f"{title or ''}. {text or ''}".strip(". ").strip()


def download(url: str) -> Path:
    path = RAW / "trec-dl" / url.rsplit("/", 1)[1]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        response = httpx.get(url, follow_redirects=True, timeout=600)
        response.raise_for_status()
        path.write_bytes(response.content)
    return path


def from_triplets(repository: str, rows: int | None, real_negatives: bool, name: str) -> None:
    """Question, positive and negative passages used to train embedding models."""
    triplets = pd.read_parquet(hub_file(repository, "data/train-00000-of-00001.parquet"))
    built = build_set(triplets, rows, queries=400, real_negatives=real_negatives)
    write_collection(name, built.queries, built.passages, built.labels)
    if built.synthetic:
        write_collection(f"{name}-hard", built.queries, {**built.passages, **built.synthetic}, built.labels)
        write_json(DERIVED / f"own_negatives/{name}-hard.json", built.own_negatives)


def from_mteb_br(repository: str, name: str) -> None:
    """Re-ranking tasks that come with their own candidate lists, which take the place of the first stage."""
    corpus, queries, labels, ranked = (
        pd.read_parquet(hub_file(repository, f"{part}/test-00000-of-00001.parquet"))
        for part in ("corpus", "queries", "qrels", "top_ranked")
    )
    passages = {
        str(doc): titled(title, text) if title else str(text)
        for doc, title, text in zip(corpus["_id"], corpus["title"], corpus["text"])
    }
    candidates = {
        str(query): [[str(doc), float(len(docs) - rank)] for rank, doc in enumerate(docs)]
        for query, docs in zip(ranked["query-id"], ranked["corpus-ids"])
    }
    texts = {str(query): str(text) for query, text in zip(queries["_id"], queries["text"]) if str(query) in candidates}
    grades = [(str(q), str(d), int(g)) for q, d, g in zip(labels["query-id"], labels["corpus-id"], labels["score"])]
    folder = LABELS / name
    write_jsonl(folder / "queries.jsonl", ({"qid": query, "text": text} for query, text in texts.items()))
    write_jsonl(folder / "corpus.jsonl", ({"docid": doc, "text": text} for doc, text in passages.items()))
    write_jsonl(folder / "qrels.jsonl", label_rows(grade for grade in grades if grade[2] > 0))
    if name == "juristcu":
        write_jsonl(folder / "validated.jsonl", label_rows(grades))
    write_json(FIRST_STAGE / name / "bm25.json", candidates)
    print(f"{name}: {len(texts)} queries, {len(passages)} passages, {len(grades)} labels")


def label_rows(grades: Iterable[tuple[str, str, int]]) -> Iterable[dict]:
    return ({"qid": query, "docid": doc, "rel": grade} for query, doc, grade in grades)


def from_beir(name: str) -> None:
    corpus = hub_table(f"BeIR/{name}", "corpus", split="corpus")
    queries = hub_table(f"BeIR/{name}", "queries", split="queries")
    labels = hub_table(f"BeIR/{name}-qrels", split="test")
    from_tables(name, corpus, queries, labels)


def from_mteb(name: str) -> None:
    repository = f"mteb/{name}"
    corpus = hub_table(repository, "corpus", split="corpus")
    queries = hub_table(repository, "queries", split="queries")
    labels = hub_table(repository, "default", split="test")
    from_tables(name, corpus, queries, labels)


def from_tables(name: str, corpus: Iterable[dict], queries: Iterable[dict], labels: Iterable[dict]) -> None:
    join = science_abstract if name == "scifact" else titled
    write_collection(
        name,
        {str(row["_id"]): row["text"] for row in queries},
        {str(row["_id"]): join(row.get("title"), row.get("text")) for row in corpus},
        [(str(row["query-id"]), str(row["corpus-id"]), int(row["score"])) for row in labels],
    )


def science_abstract(title: str, text: str) -> str:
    return f"{title}. {text}".strip()


def from_jua(repository: str, name: str) -> None:
    """Portuguese collections converted to the BEIR layout by the JUA benchmark, with every judged pair."""
    with open(hub_file(repository, "qrels/test.tsv")) as lines:
        rows = [row for row in csv.reader(lines, delimiter="\t") if row and row[-1].lstrip("-").isdigit()]
    write_collection(
        name,
        {str(row["_id"]): row["text"] for row in read_jsonl(hub_file(repository, "queries.jsonl"))},
        {
            str(row["_id"]): titled(row.get("title"), row.get("text"))
            for row in read_jsonl(hub_file(repository, "corpus.jsonl"))
        },
        [(row[0], row[1], int(row[-1])) for row in rows],
    )


def normas_tcu(name: str) -> None:
    from_jua("ufca-llms/normas-tcu", name)
    with open(hub_file("LeandroRibeiro/NormasTCU", "raw_human_eval.csv")) as lines:
        evaluations = [row for row in csv.DictReader(lines) if row["AVALIACAO"].isdigit()]
    write_jsonl(
        LABELS / name / "auditors.jsonl",
        (
            {
                "qid": row["QUERY_KEY"],
                "docid": row["DOC_KEY"],
                "auditor": row["USUARIO_AVALIADOR"],
                "rel": int(row["AVALIACAO"]),
            }
            for row in evaluations
        ),
    )


def bsard(name: str) -> None:
    articles = pd.read_csv(hub_file("maastrichtlawtech/bsard", "articles.csv"), dtype=str, keep_default_na=False)
    questions = pd.read_csv(hub_file("maastrichtlawtech/bsard", "questions_test.csv"), dtype=str, keep_default_na=False)
    texts = questions["question"] + " " + questions["extra_description"]
    write_collection(
        name,
        {query: text.strip() for query, text in zip(questions["id"], texts)},
        dict(zip(articles["id"], articles["reference"] + "\n" + articles["article"])),
        [
            (query, article.strip(), 1)
            for query, listed in zip(questions["id"], questions["article_ids"])
            for article in listed.split(",")
            if article.strip()
        ],
    )


def bright(name: str) -> None:
    domain = name.removeprefix("bright-").replace("-", "_")
    examples = hub_table("xlangai/BRIGHT", "examples", split=domain)
    documents = hub_table("xlangai/BRIGHT", "documents", split=domain)
    gold = {
        str(row["id"]): ast.literal_eval(row["gold_ids"]) if isinstance(row["gold_ids"], str) else row["gold_ids"]
        for row in examples
    }
    write_collection(
        name,
        {str(row["id"]): row["query"] for row in examples},
        {row["id"]: row["content"] for row in documents},
        [(query, doc, 1) for query, docs in gold.items() for doc in docs],
    )


def trec_labels() -> Labels:
    labels = []
    for year in TREC_YEARS:
        for line in download(TREC_LABELS.format(year=year)).read_text().splitlines():
            query, _, doc, grade = line.split()
            labels.append((query, doc, int(grade)))
    return labels


def trec_texts(labels: Labels) -> tuple[dict[str, str], dict[str, str]]:
    """The official top-1000 candidates of the queries that have a passage of grade 2 or more."""
    answerable = {query for query, _, grade in labels if grade >= 2}
    queries, passages = {}, {}
    for year in TREC_YEARS:
        with gzip.open(download(TREC_PASSAGES.format(year=year)), "rt") as lines:
            for line in lines:
                query, doc, query_text, passage = line.rstrip("\n").split("\t")
                if query in answerable:
                    queries[query] = query_text
                    passages[doc] = passage
    return queries, passages


def trec_dl(name: str) -> None:
    labels = trec_labels()
    queries, passages = trec_texts(labels)
    write_collection(name, queries, passages, [label for label in labels if label[0] in queries])


def trec_dl_portuguese(name: str) -> None:
    """The passages of mMARCO have the same ids; the queries are translated here and share the English labels."""
    labels = trec_labels()
    queries, passages = trec_texts(labels)
    with open(hub_file("unicamp-dl/mmarco", "data/google/collections/portuguese_collection.tsv")) as lines:
        translated = dict(line.rstrip("\n").split("\t", 1) for line in lines if line.split("\t", 1)[0] in passages)
    translator = GeminiTranslator()
    results = translator.ask_all([translator.request(text) for text in queries.values()])
    write_collection(
        name,
        {query: result["answer"] for query, result in zip(queries, results)},
        {doc: translated[doc] for doc in passages if doc in translated},
        [label for label in labels if label[0] in queries],
    )


PUBLISH_IRRELEVANT = {"normastcu", "ulysses", "brtaxqa", "trecdl", "trecdl-pt", "webis-touche2020"}
BUILDERS: dict[str, Callable[[str], None]] = {
    "regulation": partial(from_triplets, "arturmatos/regulation-br", None, False),
    "aneel": partial(from_triplets, "arturmatos/generated-triplets-final", 25_000, False),
    "msmarco": partial(from_triplets, "arturmatos/msmarco-br", 30_000, True),
    "juristcu": partial(from_mteb_br, "MTEB-BR/juristcu-reranking"),
    "quati": partial(from_mteb_br, "MTEB-BR/quati-reranking"),
    "normastcu": normas_tcu,
    "ulysses": partial(from_jua, "ufca-llms/Ulysses-RFCorpus"),
    "brtaxqa": partial(from_jua, "ufca-llms/BR-TaxQA"),
    "trecdl": trec_dl,
    "trecdl-pt": trec_dl_portuguese,
    "bsard": bsard,
    **{name: bright for name in COLLECTIONS if name.startswith("bright-")},
    **{name: from_mteb for name in COLLECTIONS if name.startswith("cqadupstack-")},
}


def main() -> None:
    names = [name for name in COLLECTIONS if not name.endswith("-hard")]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("collections", nargs="*", metavar="collection", help=", ".join(names))
    parser.add_argument("--all", action="store_true")
    options = parser.parse_args()
    if unknown := set(options.collections) - set(names):
        parser.error(f"unknown collections: {', '.join(sorted(unknown))}")
    for name in names if options.all else options.collections:
        BUILDERS.get(name, from_beir)(name)


if __name__ == "__main__":
    main()
