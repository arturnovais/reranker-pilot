"""Models that run on the local machine. Their libraries are optional, so each function imports its own."""

import math

import numpy as np
from tqdm import tqdm

from reranker_pilot.prompts import (
    PASSAGE_CHARACTERS,
    QWEN_DOCUMENT,
    QWEN_QUERY,
    YES_OR_NO,
    YES_OR_NO_SYSTEM,
    Wording,
)

Pairs = list[tuple[str, str]]


def longest_first(pairs: Pairs) -> np.ndarray:
    """Batches of similar length waste less padding."""
    return np.argsort([-len(passage) for _, passage in pairs])


def predict(model, pairs: Pairs, inputs: Pairs, batch_size: int = 16) -> list[float]:
    order = longest_first(pairs)
    scores = np.empty(len(pairs))
    scores[order] = model.predict([inputs[index] for index in order], batch_size=batch_size, show_progress_bar=True)
    return scores.tolist()


def load_cross_encoder(name: str, max_length: int):
    from sentence_transformers import CrossEncoder

    return CrossEncoder(name, max_length=max_length)


def cross_encoder(name: str, pairs: Pairs, max_length: int = 1024) -> list[float]:
    return predict(load_cross_encoder(name, max_length), pairs, pairs)


def qwen_reranker(name: str, pairs: Pairs, instruction: str, max_length: int = 1024) -> list[float]:
    """Qwen3-Reranker reads its score at the end of a chat template, so only the passage may be cut to fit."""
    model = load_cross_encoder(name, max_length)
    tokenizer = model.tokenizer
    room = max_length - 220  # what the template, the instruction and the query leave for the passage

    def document(passage: str) -> str:
        cut = tokenizer.convert_tokens_to_string(tokenizer.tokenize(passage)[:room])
        return QWEN_DOCUMENT.format(passage=cut)

    inputs = [(QWEN_QUERY.format(instruction=instruction, query=query), document(passage)) for query, passage in pairs]
    return predict(model, pairs, inputs)


def yes_probability(name: str, pairs: Pairs) -> list[float]:
    """Probability that the next token is yes rather than no, for an open model in MLX."""
    import mlx.core as mx
    from mlx_lm import load

    model, tokenizer = load(name)

    def first_tokens(words: tuple[str, ...]):
        return mx.array(sorted({tokenizer.encode(word, add_special_tokens=False)[0] for word in words}))

    yes, no = first_tokens(("yes", "Yes", " yes", " Yes")), first_tokens(("no", "No", " no", " No"))
    probabilities = []
    for query, passage in tqdm(pairs, mininterval=10):
        messages = [
            {"role": "system", "content": YES_OR_NO_SYSTEM},
            {"role": "user", "content": YES_OR_NO.format(query=query, passage=passage[:PASSAGE_CHARACTERS])},
        ]
        prompt = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False, enable_thinking=False
        )
        logits = model(mx.array(tokenizer.encode(prompt, add_special_tokens=False))[None])[0, -1].astype(mx.float32)
        margin = float(mx.logsumexp(logits[no])) - float(mx.logsumexp(logits[yes]))
        probabilities.append(1 / (1 + math.exp(margin)))
    return probabilities


def laya(variant: str, pairs: Pairs, wording: Wording) -> list[dict]:
    """An open decision model. Its yes/no question is asked as a choice between two options."""
    import laya as library

    model = library.load("convaiinnovations/laya", subfolder=variant)
    questions = {
        "answers": {
            "type": "choice",
            "instructions": wording.predicate,
            "criteria": {"A": "yes, it contains the answer", "B": "no, it does not contain the answer"},
        },
        "grade": {"type": "score", "instructions": wording.grade, "criteria": list(wording.levels)},
    }
    states = [{wording.query: query, wording.passage: passage[:PASSAGE_CHARACTERS]} for query, passage in pairs]
    scores = []
    for start in tqdm(range(0, len(states), 256), mininterval=10):
        batch = states[start : start + 256]
        for result in model.predict_batch(batch, questions, batch_size=32, max_len=1024, sort_by_length=True):
            answers = result["answers"]
            scores.append(
                {"p": float(answers["answers"]["probabilities"]["A"]), "grade": float(answers["grade"]["score"])}
            )
    return scores
