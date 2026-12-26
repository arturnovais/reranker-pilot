"""The part shared by every paid API: cache first, limited concurrency, retries."""

import asyncio
import os
import time

import httpx
from tqdm.asyncio import tqdm_asyncio

from reranker_pilot.cache import Cache

RETRIED_STATUS = {408, 429, 500, 502, 503, 504, 529}


class UnusableAnswer(ValueError):
    """The service answered, but not in the requested format."""


class ApiModel:
    """A subclass says where the service is and how to read its answers; `ask_all` does the rest."""

    url: str
    key_variable: str
    attempts = 8

    def __init__(self, cache: str, concurrency: int = 16):
        self.cache = Cache(cache)
        self.concurrency = concurrency

    def read(self, response: dict, seconds: float):
        """The part of the response that is cached and returned."""
        raise NotImplementedError

    def credentials(self) -> dict:
        return {"headers": {"Authorization": f"Bearer {os.environ[self.key_variable]}"}}

    def ask_all(self, requests: list[dict]) -> list[dict]:
        """One answer per request, in the same order. A call that failed after every attempt gives {"error": ...}."""
        return asyncio.run(self._ask_all(requests))

    async def _ask_all(self, requests: list[dict]) -> list[dict]:
        limit = asyncio.Semaphore(self.concurrency)
        async with httpx.AsyncClient(timeout=300) as http:
            return await tqdm_asyncio.gather(*[self._ask(http, limit, request) for request in requests], mininterval=5)

    async def _ask(self, http: httpx.AsyncClient, limit: asyncio.Semaphore, request: dict) -> dict:
        known = self.cache.get(request)
        if known is not None:
            return {"answer": known, "cached": True}
        async with limit:
            answer, error = await self._call(http, request)
        if error:
            return {"error": error}
        self.cache.put(request, answer)
        return {"answer": answer, "cached": False}

    async def _call(self, http: httpx.AsyncClient, request: dict) -> tuple:
        credentials = self.credentials()
        error = ""
        for attempt in range(self.attempts):
            if attempt:
                await asyncio.sleep(min(2**attempt, 30))
            start = time.perf_counter()
            try:
                response = await http.post(self.url, json=request, **credentials)
                if response.status_code == 200:
                    return self.read(response.json(), time.perf_counter() - start), ""
                error = f"{response.status_code} {response.text[:200]}"
                if response.status_code not in RETRIED_STATUS:
                    break
            except (httpx.HTTPError, UnusableAnswer) as problem:
                error = repr(problem)
        return None, error
