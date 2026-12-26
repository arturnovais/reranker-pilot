"""The stored answers are found by the hash of the request, so prompts and request formats must never change."""

import pytest

pytest.importorskip("httpx", reason="the model clients need the extra 'experiments'")

from reranker_pilot import cache
from reranker_pilot.cache import request_key
from reranker_pilot.clients.decisions import JevDecisions, OpenAIDecisions
from reranker_pilot.clients.generative import DeepSeekYesNo, GeminiJudge, GeminiListwise, OpenAIJudge
from reranker_pilot.clients.hosted import CohereRerank
from reranker_pilot.prompts import WORDINGS

QUERY, PASSAGE = "Qual é o prazo?", " Art. 1º O prazo é de 30 dias."
LABELLED = {"P1": PASSAGE, "P2": "Art. 2º"}

REQUESTS = {
    "openai": lambda: OpenAIDecisions().about_passage(WORDINGS["en"], QUERY, PASSAGE),
    "openai, portuguese": lambda: OpenAIDecisions().about_passage(WORDINGS["pt"], QUERY, PASSAGE),
    "openai, search": lambda: OpenAIDecisions().about_passage(WORDINGS["enrel"], QUERY, PASSAGE),
    "openai, list": lambda: OpenAIDecisions().about_list(WORDINGS["en"], QUERY, LABELLED),
    "jev": lambda: JevDecisions().about_passage(WORDINGS["en"], QUERY, PASSAGE),
    "jev, list": lambda: JevDecisions().about_list(WORDINGS["en"], QUERY, LABELLED),
    "gemini, list": lambda: GeminiListwise().request(QUERY, [PASSAGE, "Art. 2º"]),
    "gemini, regulatory judge": lambda: GeminiJudge().request("regulatory", QUERY, PASSAGE),
    "gemini, case law judge": lambda: GeminiJudge().request("case_law", QUERY, PASSAGE),
    "gemini, english judge": lambda: GeminiJudge().request("english", QUERY, PASSAGE),
    "gpt, regulatory judge": lambda: OpenAIJudge().request("regulatory", QUERY, PASSAGE),
    "deepseek": lambda: DeepSeekYesNo().request(QUERY, PASSAGE),
    "cohere": lambda: CohereRerank().request(QUERY, [PASSAGE, "Art. 2º"]),
}

KEYS = {
    "openai": "b1ffd10854df7577",
    "openai, portuguese": "1c353d83d83792f6",
    "openai, search": "d937b678710c6796",
    "openai, list": "0f7efaef3d9228af",
    "jev": "19f75131ab6fdb70",
    "jev, list": "e776ff2668d86e8b",
    "gemini, list": "959fc9568092a2b4",
    "gemini, regulatory judge": "c6b9393b18daa94a",
    "gemini, case law judge": "10b03761f7aed6b7",
    "gemini, english judge": "fabfc7e6f2de48ae",
    "gpt, regulatory judge": "b7500f54c3f79f3c",
    "deepseek": "3934a4582603813a",
    "cohere": "63c05789ef0179df",
}


@pytest.mark.parametrize("name", REQUESTS)
def test_the_request_is_the_one_whose_answer_is_stored(name, tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "CACHE", tmp_path)
    assert request_key(REQUESTS[name]()).startswith(KEYS[name])
