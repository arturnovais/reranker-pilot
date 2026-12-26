"""Registry of the evaluation collections: what each one is, and which first stage and labels it uses."""

from dataclasses import dataclass
from typing import NamedTuple


class Regime(NamedTuple):
    """A set of labels: a judgement file, and whether rankings are first reduced to the judged documents."""

    file: str
    judged_only: bool = False


NATIVE = Regime("qrels")
JUDGED_ONLY = Regime("qrels", judged_only=True)
NEAR_DUPLICATES = Regime("qrels_dup")
COMPLETED = Regime("qrels_fill")
COMPLETED_ALL_SYSTEMS = Regime("qrels_adj")


@dataclass(frozen=True)
class Collection:
    name: str
    label: str
    language: str
    first_stage: str = "bm25"
    depth: int = 30
    max_queries: int = 200
    test: int | None = None
    human_labels: bool = False
    alternative: Regime | None = None
    relevant_grade: int = 1
    stemmed_as: str | None = None

    @property
    def bm25_language(self) -> str:
        return self.stemmed_as or self.language

    @property
    def candidates(self) -> str:
        return f"{self.first_stage}@{self.depth}"


STUDY = [
    Collection("regulation", "Regulation-BR", "portuguese", "hybrid", 30, 400, alternative=NEAR_DUPLICATES),
    Collection("aneel", "ANEEL", "portuguese", "hybrid", 30, 400),
    Collection("juristcu", "JurisTCU", "portuguese", "bm25", 200, 150, alternative=COMPLETED, relevant_grade=2),
    Collection("quati", "Quati", "portuguese", "bm25", 200, 50, relevant_grade=2),
    Collection("msmarco", "mMARCO-pt", "portuguese", "bm25", 30, 400, human_labels=True),
    Collection("normastcu", "NormasTCU", "portuguese", "bm25", 50, 1000, human_labels=True, alternative=JUDGED_ONLY),
    Collection("ulysses", "Ulysses-RF", "portuguese", "bm25", 30, 1000, human_labels=True, alternative=JUDGED_ONLY),
    Collection("trecdl-pt", "TREC DL (pt)", "portuguese", "bm25en", 50, 1000, relevant_grade=2),
    Collection(
        "trecdl",
        "TREC DL (en)",
        "english",
        "bm25",
        50,
        1000,
        human_labels=True,
        alternative=JUDGED_ONLY,
        relevant_grade=2,
    ),
    Collection("bsard", "BSARD", "french", "hybrid-bgem3", 50, 1000, human_labels=True),
    Collection("scifact", "SciFact", "english", "hybrid", 30, 400, human_labels=True),
    Collection("trec-covid", "TREC-COVID", "english", human_labels=True),
    Collection("nfcorpus", "NFCorpus", "english", max_queries=400, human_labels=True),
]

NEW = [
    Collection("webis-touche2020", "Touché-2020", "english", test=1),
    Collection("fiqa", "FiQA", "english", test=1),
    Collection("brtaxqa", "BR-TaxQA-R", "portuguese", test=1),
    Collection("bright-biology", "BRIGHT biology", "english", test=2),
    Collection("bright-economics", "BRIGHT economics", "english", test=2),
    Collection("bright-psychology", "BRIGHT psychology", "english", test=2),
    Collection("bright-robotics", "BRIGHT robotics", "english", test=2),
    Collection("bright-sustainable-living", "BRIGHT sustainable living", "english", test=2),
    Collection("nq", "NQ", "english", test=3),
    Collection("quora", "Quora", "english", test=4),
    Collection("cqadupstack-english", "CQADup.-English", "english", test=4),
    Collection("arguana", "ArguAna", "english", test=5),
    Collection("dbpedia-entity", "DBPedia", "english", test=5),
    Collection("cqadupstack-physics", "CQADup.-physics", "english", test=5),
    # The candidates of Tests 6 and 7 were retrieved with the Portuguese stemmer and stop words, by mistake.
    Collection("bright-earth-science", "Earth science", "english", test=6, stemmed_as="portuguese"),
    Collection("bright-stackoverflow", "StackOverflow", "english", test=6, stemmed_as="portuguese"),
    Collection("scidocs", "SciDocs", "english", test=7, stemmed_as="portuguese"),
    Collection("cqadupstack-gaming", "CQADup.-gaming", "english", test=7, stemmed_as="portuguese"),
    Collection("cqadupstack-unix", "CQADup.-unix", "english", test=7, stemmed_as="portuguese"),
    Collection("cqadupstack-webmasters", "CQADup.-webmasters", "english", test=7, stemmed_as="portuguese"),
]

# The regulatory corpora with the synthetic hard negatives of their training triplets, used only in `exploration/`.
WITH_HARD_NEGATIVES = [
    Collection("regulation-hard", "Regulation-BR, hard negatives", "portuguese", "hybrid", 30, 400),
    Collection("aneel-hard", "ANEEL, hard negatives", "portuguese", "hybrid", 30, 400),
]

COLLECTIONS = {collection.name: collection for collection in STUDY + NEW + WITH_HARD_NEGATIVES}
STUDY_NAMES = [collection.name for collection in STUDY]
HUMAN_LABELLED = [collection.name for collection in STUDY if collection.human_labels]

MITIGATED = {name: COLLECTIONS[name].alternative for name in ("regulation", "juristcu", "normastcu", "ulysses")}


def least_biased(name: str) -> Regime:
    """The alternative labels where one gold passage or a shallow pool makes the native ones unreliable."""
    return MITIGATED.get(name, NATIVE)


def near_duplicates_on_regulation(name: str) -> Regime:
    return NEAR_DUPLICATES if name == "regulation" else NATIVE


def in_test(*tests: int) -> list[str]:
    return [collection.name for collection in NEW if collection.test in tests]


POOLED = STUDY_NAMES + in_test(1, 2, 3, 4, 5, 6)
PROSPECTIVE = in_test(4, 5, 6)


def family(name: str) -> str:
    """The five BRIGHT domains of Test 2 count as one collection."""
    return "bright" if COLLECTIONS[name].test == 2 else name


def label(name: str) -> str:
    return "BRIGHT" if name == "bright" else COLLECTIONS[name].label
