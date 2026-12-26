"""Ask the LLM judges for every grade the analyses need, and store the grades under results/derived/judge_grades."""

from reranker_pilot.clients.generative import GeminiJudge, OpenAIJudge
from reranker_pilot.judges import GEMINI, GPT, SAMPLES, Pair, grade_file, pairs_to_judge
from reranker_pilot.labels import write_jsonl
from reranker_pilot.texts import passage_texts, query_texts

CLIENTS = {GEMINI: GeminiJudge, GPT: OpenAIJudge}


def grade(judge: str, prompt: str, collection: str, pairs: list[Pair]) -> list[dict]:
    queries = query_texts(collection)
    passages = passage_texts(collection, {doc for _, doc in pairs})
    client = CLIENTS[judge]()
    results = client.ask_all([client.request(prompt, queries[query], passages[doc]) for query, doc in pairs])
    return [
        {"qid": query, "docid": doc, "rel": result["answer"]["grade"]}
        for (query, doc), result in zip(pairs, results)
        if "answer" in result
    ]


def main() -> None:
    for judge, prompt, collection in SAMPLES:
        pairs = pairs_to_judge(judge, prompt, collection)
        rows = grade(judge, prompt, collection, pairs)
        write_jsonl(grade_file(judge, prompt, collection), rows)
        print(f"{judge}, {prompt} prompt, {collection}: {len(rows)} of {len(pairs)} pairs graded")


if __name__ == "__main__":
    main()
