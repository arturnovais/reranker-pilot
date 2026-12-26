"""Decision models: typed questions about a text, answered with probabilities."""

from reranker_pilot.clients.api import ApiModel
from reranker_pilot.prompts import Wording


class OpenAIDecisions(ApiModel):
    url = "https://api.openai.com/v1/decisions"
    key_variable = "OPENAI_API_KEY"
    model = "gpt-6-luna"

    def __init__(self):
        super().__init__(f"openai-decisions-{self.model}", concurrency=32)

    def about_passage(self, wording: Wording, query: str, passage: str) -> dict:
        """Does the passage answer the query, and how well?"""
        levels = [{"label": f"L{index}", "description": level} for index, level in enumerate(wording.levels)]
        return {
            "model": self.model,
            "input": wording.about_passage(query, passage),
            "questions": [
                {"type": "predicate", "name": "answers", "instructions": wording.predicate},
                {"type": "score", "name": "grade", "instructions": wording.grade, "levels": levels},
            ],
        }

    def about_list(self, wording: Wording, query: str, passages: dict[str, str]) -> dict:
        """Which of the labelled passages is the best one?"""
        choices = [{"value": label} for label in passages]
        return {
            "model": self.model,
            "input": wording.about_list(query, passages),
            "questions": [{"type": "choice", "name": "best", "instructions": wording.best, "choices": choices}],
        }

    def read(self, response: dict, seconds: float) -> dict:
        answers = {}
        for answer in response["answers"]:
            if answer["type"] == "predicate":
                answers[answer["name"]] = {"type": "predicate", "p": answer["probability"]}
                continue
            answers[answer["name"]] = {
                "type": answer["type"],
                "probs": {str(option["value"]): option["probability"] for option in answer["probabilities"]},
                "confidence": answer.get("confidence"),
            }
            if answer["type"] == "score":
                answers[answer["name"]]["score"] = answer["score"]
        return summary(answers, response, seconds)


class JevDecisions(ApiModel):
    url = "https://openrouter.ai/api/v1/systemone"
    key_variable = "OPENROUTER_API_KEY"
    model = "typesafe/jev-1.13"

    def __init__(self, repetition: int = 0):
        """Jev does not always repeat its answers, so each repetition keeps its own cache."""
        suffix = f"-rep{repetition}" if repetition else ""
        super().__init__(f"jev-{self.model.replace('/', '_')}{suffix}")

    def about_passage(self, wording: Wording, query: str, passage: str) -> dict:
        return {
            "model": self.model,
            "state": wording.about_passage(query, passage),
            "questions": {
                "answers": {"type": "noul", "instructions": wording.predicate},
                "grade": {"type": "score", "instructions": wording.grade, "criteria": list(wording.levels)},
            },
        }

    def about_list(self, wording: Wording, query: str, passages: dict[str, str]) -> dict:
        return {
            "model": self.model,
            "state": wording.about_list(query, passages),
            "questions": {
                "best": {"type": "choice", "instructions": wording.best, "criteria": dict.fromkeys(passages)},
            },
        }

    def read(self, response: dict, seconds: float) -> dict:
        answers = {}
        for name, answer in response["answers"].items():
            if answer["type"] == "noul":
                answers[name] = {"type": "predicate", "p": answer["noul"]}
                continue
            answers[name] = {
                "type": answer["type"],
                "probs": answer["probabilities"],
                "confidence": answer.get("confidence"),
            }
            if answer["type"] == "score":
                answers[name]["score"] = answer["score"]
        return summary(answers, response, seconds)


def summary(answers: dict, response: dict, seconds: float) -> dict:
    return {
        "answers": answers,
        "input_tokens": response["usage"]["input_tokens"],
        "latency": seconds,
        "model": response.get("model"),
    }
