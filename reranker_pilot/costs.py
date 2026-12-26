"""Cost model: an API charges per token, a GPU by the hour (Equation 2 of the paper). Prices of October 2026."""

from reranker_pilot.scores import read_scores

JEV_PER_TOKEN = 0.042e-6
OPENAI_PER_TOKEN = 0.10e-6  # assumed: no price was published
GEMINI_PER_INPUT_TOKEN = 0.30e-6
GEMINI_PER_OUTPUT_TOKEN = 2.50e-6
HOSTED_PER_SEARCH_UNIT = 2.00e-3
H100_PER_HOUR = 11.06
L4_PER_HOUR = 0.70
H100_SECONDS_PER_PAIR = 0.011  # measured in an earlier study
L4_SECONDS_PER_PAIR = 0.044  # assumed: four times slower than an H100


def h100_cost(pairs: float, utilisation: float = 1.0) -> float:
    """US$ of scoring the pairs on an H100 that is busy this fraction of the time."""
    return pairs * H100_SECONDS_PER_PAIR * H100_PER_HOUR / 3600 / utilisation


def l4_cost(pairs: float, utilisation: float = 1.0) -> float:
    return pairs * L4_SECONDS_PER_PAIR * L4_PER_HOUR / 3600 / utilisation


def gemini_cost(input_tokens: float, output_tokens: float) -> float:
    return input_tokens * GEMINI_PER_INPUT_TOKEN + output_tokens * GEMINI_PER_OUTPUT_TOKEN


def tokens_per_pair(collection: str, system: str) -> float:
    """Billed input tokens per scored pair."""
    stored = read_scores(collection, system)
    return stored["cost"]["input_tokens"] / sum(len(pairs) for pairs in stored["pairs"].values())
