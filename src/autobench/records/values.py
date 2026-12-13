"""Content-addressed JSON values for published records."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from hashlib import sha256
from pathlib import Path
from typing import Any

from autobench.records.models import RecordingError

CONTENT_PATH = Path("artifacts/asset-content.sqlite3")
INLINE_LIMIT = 256


def _json(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()


class ValueWriter:
    def __init__(self, connection: sqlite3.Connection) -> None:
        self.connection = connection
        self.written: set[str] = set()

    def _store(self, value: Any) -> str:
        payload = _json(value)
        digest = sha256(payload).hexdigest()
        if digest not in self.written:
            self.connection.execute(
                "INSERT OR IGNORE INTO captured_values (sha256, media_type, payload) "
                "VALUES (?, 'application/json', ?)",
                (digest, payload),
            )
            self.written.add(digest)
        return digest

    def value(self, value: Any, *, force: bool = False) -> Any:
        # A blob's root is always literal. Store reference-shaped user mappings
        # there even when tiny, so only the writer can produce an inline $blob.
        store = force or len(_json(value)) >= INLINE_LIMIT
        if isinstance(value, dict):
            store |= value.keys() == {"$blob"}
            value = {key: self.value(item) for key, item in value.items()}
        elif isinstance(value, list):
            if store and value:
                # Non-empty array blobs are cons cells. Appending one message
                # reuses every earlier cell, including across separate runs.
                previous = None
                for item in value:
                    previous = self._store([previous, self.value(item)])
                return {"$blob": previous}
            value = [self.value(item) for item in value]
        return {"$blob": self._store(value)} if store else value


class ValueReader:
    def __init__(self, connection: sqlite3.Connection) -> None:
        self.connection = connection
        self.verified: dict[str, Any] = {}

    def _load(self, digest: str) -> Any:
        if digest not in self.verified:
            row = self.connection.execute(
                "SELECT payload FROM captured_values WHERE sha256=? AND media_type='application/json'",
                (digest,),
            ).fetchone()
            if row is None or not isinstance(row[0], bytes) or sha256(row[0]).hexdigest() != digest:
                raise RecordingError(f"Missing or corrupt captured value: {digest}")
            self.verified[digest] = json.loads(row[0])
        return self.verified[digest]

    def value(self, value: Any, *, force: bool = False) -> Any:
        reference = isinstance(value, dict) and value.keys() == {"$blob"}
        if force and not reference:
            raise RecordingError("Expected a captured value reference.")
        if reference:
            value = self._load(value["$blob"])
            if isinstance(value, list):
                items = []
                while value:
                    previous, item = value
                    items.append(self.value(item))
                    value = self._load(previous) if previous is not None else []
                return items[::-1]
        if isinstance(value, dict):
            return {key: self.value(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self.value(item) for item in value]
        return value


@contextmanager
def write_values(root: Path) -> Iterator[ValueWriter]:
    path = root / CONTENT_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch(mode=0o600, exist_ok=True)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS captured_values ("
            "sha256 TEXT PRIMARY KEY, media_type TEXT NOT NULL, payload BLOB NOT NULL)"
        )
        yield ValueWriter(db)


@contextmanager
def read_values(root: Path | None) -> Iterator[ValueReader]:
    if root is None:
        raise RecordingError("Reading captured values requires the experiment root directory.")
    path = (root / CONTENT_PATH).resolve()
    if not path.is_relative_to(root.resolve()):
        raise RecordingError("Captured values must stay inside the experiment directory.")
    try:
        with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro&immutable=1", uri=True)) as db:
            yield ValueReader(db)
    except sqlite3.Error as exc:
        raise RecordingError(f"Cannot read captured values: {path}") from exc
