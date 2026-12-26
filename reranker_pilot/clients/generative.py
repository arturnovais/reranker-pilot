"""Generative models: the relevance judges, the list-wise re-ranker, the yes/no re-ranker and the translator."""

import json
import math
import os
import re

from reranker_pilot.clients.api import ApiModel, UnusableAnswer
from reranker_pilot.prompts import (
    JUDGE,
    LISTWISE,
    PASSAGE_CHARACTERS,
    TRANSLATION,
    YES_OR_NO,
    YES_OR_NO_SYSTEM,
)

YES = {"yes", "Yes", "YES", " yes", " Yes"}
NO = {"no", "No", "NO", " no", " No"}


def first_json_object(text: str) -> dict:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match is None:
        raise UnusableAnswer(text[:200])
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError as error:
        raise UnusableAnswer(text[:200]) from error


def judgement(text: str, usage: dict) -> dict:
    answer = first_json_object(text)
    try:
        return {"grade": int(answer["nota"]), "why": answer.get("justificativa", ""), "usage": usage}
    except (KeyError, TypeError, ValueError) as error:
        raise UnusableAnswer(text[:200]) from error


class Gemini(ApiModel):
    key_variable = "GEMINI_API_KEY"
    model = "gemini-3.5-flash"
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    attempts = 6
    answers_in_json = True

    def credentials(self) -> dict:
        return {"params": {"key": os.environ[self.key_variable]}}

    def body(self, text: str) -> dict:
        settings = {"responseMimeType": "application/json"} if self.answers_in_json else {}
        return {"contents": [{"parts": [{"text": text}]}], "generationConfig": {**settings, "temperature": 0}}

    @staticmethod
    def text(response: dict) -> str:
        try:
            parts = response["candidates"][0]["content"]["parts"]
        except (KeyError, IndexError) as error:
            raise UnusableAnswer(str(response)[:200]) from error
        return "".join(part.get("text", "") for part in parts if not part.get("thought"))


class GeminiJudge(Gemini):
    def __init__(self):
        super().__init__(f"judge-{self.model}")

    def request(self, prompt: str, query: str, passage: str) -> dict:
        return self.body(JUDGE[prompt].about(query, passage))

    def read(self, response: dict, seconds: float) -> dict:
        return judgement(self.text(response), response.get("usageMetadata", {}))


class OpenAIJudge(ApiModel):
    url = "https://api.openai.com/v1/chat/completions"
    key_variable = "OPENAI_API_KEY"
    model = "gpt-5.5"
    attempts = 6

    def __init__(self):
        super().__init__(f"judge-{self.model}")

    def request(self, prompt: str, query: str, passage: str) -> dict:
        return {
            "model": self.model,
            "messages": [{"role": "user", "content": JUDGE[prompt].about(query, passage)}],
            "response_format": {"type": "json_object"},
            "reasoning_effort": "low",
        }

    def read(self, response: dict, seconds: float) -> dict:
        return judgement(response["choices"][0]["message"]["content"], response.get("usage", {}))


class GeminiListwise(Gemini):
    """Reads all the passages of a query at once and writes their order."""

    def __init__(self):
        super().__init__(f"llm-list-{self.model}")

    def request(self, query: str, passages: list[str]) -> dict:
        numbered = "\n\n".join(f"[{i}] {passage[:PASSAGE_CHARACTERS]}" for i, passage in enumerate(passages, 1))
        return self.body(LISTWISE.format(n=len(passages), query=query, passages=numbered))

    def read(self, response: dict, seconds: float) -> dict:
        text = self.text(response)
        try:
            ranking = [int(number) for number in first_json_object(text)["ranking"]]
        except (KeyError, TypeError, ValueError) as error:
            raise UnusableAnswer(text[:200]) from error
        return {"ranking": ranking, "usage": response.get("usageMetadata", {}), "latency": seconds}


class GeminiTranslator(Gemini):
    answers_in_json = False

    def __init__(self):
        super().__init__(f"translate-{self.model}", concurrency=8)

    def request(self, query: str) -> dict:
        return self.body(TRANSLATION.format(query=query))

    def read(self, response: dict, seconds: float) -> str:
        return self.text(response).strip()


class DeepSeekYesNo(ApiModel):
    """A general-purpose model asked the question of the decision models, read from its first token."""

    url = "https://openrouter.ai/api/v1/chat/completions"
    key_variable = "OPENROUTER_API_KEY"
    model = "deepseek/deepseek-v4-flash"
    attempts = 5

    def __init__(self):
        super().__init__(f"openrouter-{self.model.replace('/', '_')}", concurrency=32)

    def request(self, query: str, passage: str) -> dict:
        question = YES_OR_NO.format(query=query, passage=passage[:PASSAGE_CHARACTERS])
        return {
            "model": self.model,
            "messages": [
                {"role": "system", "content": YES_OR_NO_SYSTEM},
                {"role": "user", "content": question},
            ],
            "max_tokens": 5,
            "logprobs": True,
            "top_logprobs": 5,
            "temperature": 0,
            "reasoning": {"enabled": False},
            "provider": {"require_parameters": True},
        }

    def read(self, response: dict, seconds: float) -> dict:
        try:
            likely = response["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
        except (KeyError, IndexError, TypeError) as error:
            raise UnusableAnswer(str(response)[:200]) from error
        return {
            "top": [(token["token"], token["logprob"]) for token in likely],
            "cost": response.get("usage", {}).get("cost", 0),
        }

    @staticmethod
    def probability(answer: dict) -> float:
        """Probability of yes among the yes and no tokens; one half when neither is likely."""
        yes = sum(math.exp(logprob) for token, logprob in answer["top"] if token in YES)
        no = sum(math.exp(logprob) for token, logprob in answer["top"] if token in NO)
        return yes / (yes + no) if yes + no else 0.5
