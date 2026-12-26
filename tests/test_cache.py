from reranker_pilot import cache
from reranker_pilot.cache import Cache, request_key


def test_the_key_of_a_request_never_changes():
    """The stored answers are found by this key, so another value would make every call paid again."""
    request = {"model": "gpt-6-luna", "input": "Qual é o prazo?", "options": {"b": 1, "a": [0.5, None]}}
    assert request_key(request) == "0d01576dc501d32ae7c17e2c1bc4dc58348ab9b9f6ea6fdf4b6cd2208d14ad7a"
    assert request_key(dict(reversed(request.items()))) == request_key(request)


def test_answers_survive_a_new_connection(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "CACHE", tmp_path)
    Cache("answers").put({"question": 1}, {"p": 0.5})
    assert Cache("answers").get({"question": 1}) == {"p": 0.5}
    assert Cache("answers").get({"question": 2}) is None
