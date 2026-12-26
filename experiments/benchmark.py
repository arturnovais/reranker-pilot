"""Time the main cross-encoder on this machine, with passages of Regulation-BR."""

import argparse
import json
import time
from collections.abc import Callable

import numpy as np
import torch

from reranker_pilot.clients.local import load_cross_encoder
from reranker_pilot.paths import BENCHMARKS
from reranker_pilot.texts import candidate_lists, passage_texts, query_texts

CANDIDATES = 30
PASSES = 3


def pairs_per_query(queries: int) -> list[list[tuple[str, str]]]:
    lists = candidate_lists("regulation", max_queries=queries)
    questions = query_texts("regulation")
    passages = passage_texts("regulation", {doc for docs in lists.values() for doc in docs})
    return [[(questions[query], passages[doc]) for doc in docs] for query, docs in lists.items()]


def seconds(work: Callable[[], object]) -> float:
    start = time.perf_counter()
    work()
    return time.perf_counter() - start


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", help="name of the machine, used for the output file, such as l4")
    parser.add_argument("--device", choices=["cuda", "mps", "cpu"], help="default: the fastest one available")
    parser.add_argument("--queries", type=int, default=33)
    options = parser.parse_args()
    model = load_cross_encoder("BAAI/bge-reranker-v2-m3", max_length=1024)
    if options.device:
        model.to(options.device)
    batches = pairs_per_query(options.queries)
    everything = sorted((pair for batch in batches for pair in batch), key=lambda pair: -len(pair[1]))

    def score(pairs: list[tuple[str, str]], batch_size: int) -> float:
        """`predict` returns numbers and not tensors, so the device has finished when it returns."""
        return seconds(lambda: model.predict(pairs, batch_size=batch_size, show_progress_bar=False))

    score(everything[:64], 16)
    result = {
        "device": torch.cuda.get_device_name(0) if model.device.type == "cuda" else model.device.type,
        "pairs": len(everything),
        "ms_per_pair": 1000 * float(np.median([score(everything, 16) for _ in range(PASSES)])) / len(everything),
        "seconds_per_query": {
            str(size): float(np.median([score(batch[:size], size) for batch in batches]))
            for size in (1, 3, 7, CANDIDATES)
        },
    }
    BENCHMARKS.mkdir(parents=True, exist_ok=True)
    path = BENCHMARKS / f"{options.name}.json"
    path.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
