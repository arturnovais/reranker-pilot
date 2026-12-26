"""A hosted re-ranker, paid per search."""

from reranker_pilot.clients.api import ApiModel
from reranker_pilot.prompts import PASSAGE_CHARACTERS


class CohereRerank(ApiModel):
    url = "https://api.cohere.com/v2/rerank"
    key_variable = "COHERE_API_KEY"
    model = "rerank-v4.0-pro"

    def __init__(self):
        super().__init__(f"hosted-cohere-{self.model}", concurrency=4)

    def request(self, query: str, passages: list[str]) -> dict:
        documents = [passage[:PASSAGE_CHARACTERS] for passage in passages]
        return {"model": self.model, "query": query, "documents": documents, "top_n": len(documents)}

    def read(self, response: dict, seconds: float) -> dict:
        return {
            "results": response["results"],
            "billed": response.get("meta", {}).get("billed_units", {}),
            "latency": seconds,
        }
