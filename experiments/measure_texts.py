"""Store the few measures of the texts that the analyses use, so that they run without the texts."""

import json

from transformers import AutoTokenizer

from reranker_pilot.collections import COLLECTIONS
from reranker_pilot.labels import grades
from reranker_pilot.paths import DERIVED, LABELS
from reranker_pilot.scores import CROSS_ENCODER, load_scores
from reranker_pilot.texts import passage_texts, text_file

CONTEXT_COLLECTIONS = ("regulation", "trecdl", "bsard", "ulysses", "normastcu")


def write(name: str, content: dict) -> None:
    path = DERIVED / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=1) + "\n")
    print(f"wrote {path.relative_to(DERIVED.parents[1])}")


def passages_per_collection() -> dict[str, int]:
    counts = {}
    for name in COLLECTIONS:
        if (LABELS / name / "corpus.jsonl").exists():
            with open(text_file(name, "corpus")) as lines:
                counts[name] = sum(1 for _ in lines)
    return counts


def candidate_characters(name: str) -> dict[str, int]:
    """Length of the candidate passages, from which the context of a generator is priced."""
    candidates = {doc for scores in load_scores(name, CROSS_ENCODER).values() for doc in scores.p}
    return {doc: len(text) for doc, text in sorted(passage_texts(name, candidates).items())}


def correct_passage_tokens(name: str) -> dict[str, int]:
    """Length of the correct passages for the cross-encoder, which reads at most 1024 tokens."""
    tokenizer = AutoTokenizer.from_pretrained("BAAI/bge-reranker-v2-m3")
    correct = {doc for labels in grades(name).values() for doc in labels}
    return {doc: len(tokenizer(text)["input_ids"]) for doc, text in sorted(passage_texts(name, correct).items())}


def main() -> None:
    write("passages_per_collection", passages_per_collection())
    for name in CONTEXT_COLLECTIONS:
        write(f"passage_characters/{name}", candidate_characters(name))
    write("passage_tokens/regulation", correct_passage_tokens("regulation"))


if __name__ == "__main__":
    main()
