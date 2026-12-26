"""Answers of the paid models, keyed by the hash of the request, so that no call is paid twice."""

import gzip
import hashlib
import json
import shutil
import sqlite3
from pathlib import Path

from reranker_pilot.paths import CACHE


def request_key(request: dict) -> str:
    return hashlib.sha256(json.dumps(request, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def unpack(database: Path) -> None:
    """The repository stores the databases compressed; the first use of one unpacks it next to the archive."""
    archive = database.with_name(f"{database.name}.gz")
    if database.exists() or not archive.exists():
        return
    partial = database.with_suffix(".partial")
    with gzip.open(archive) as source, open(partial, "wb") as target:
        shutil.copyfileobj(source, target)
    partial.rename(database)


class Cache:
    def __init__(self, name: str):
        CACHE.mkdir(parents=True, exist_ok=True)
        path = CACHE / f"{name}.sqlite"
        unpack(path)
        self.database = sqlite3.connect(path)
        self.database.execute("CREATE TABLE IF NOT EXISTS kv (k TEXT PRIMARY KEY, v TEXT)")

    def get(self, request: dict):
        row = self.database.execute("SELECT v FROM kv WHERE k = ?", (request_key(request),)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, request: dict, answer) -> None:
        with self.database:
            self.database.execute("INSERT OR REPLACE INTO kv VALUES (?, ?)", (request_key(request), json.dumps(answer)))
