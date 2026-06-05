"""Persistence: a `Store` interface + a JSON-file backend.

The interface is intentionally tiny so the backend is swappable:

    upsert(item)   — insert or replace by item.key
    get(key)       — fetch one, or None
    all()          — every item, in insertion order

Backend choice (justify in README): a plain JSON file at data/queue.json.
Zero dependencies, and the reviewer can literally open the file to inspect the
queue. Writes are atomic (temp file + os.replace) so a crash mid-write can never
leave a half-written, unparseable queue.

CRITICAL: `run` upserts, it never clobbers. The store is the source of
truth that survives across `run`/`approve`/`publish` invocations, so re-running
`run` must not destroy in-progress approvals. The skip-if-terminal logic lives
in the run command (review_cli.py); the store just faithfully persists.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Optional, Protocol

from pydantic import TypeAdapter

from .models import WorkItem

_WORKITEMS = TypeAdapter(list[WorkItem])


class Store(Protocol):
    def upsert(self, item: WorkItem) -> None: ...   # by item.key
    def get(self, key: str) -> Optional[WorkItem]: ...
    def all(self) -> list[WorkItem]: ...


class JsonStore:
    """JSON-file-backed Store. Loads the whole file into memory on demand and
    rewrites it atomically on every mutation. Fine for a single-process,
    laptop-scale queue (a handful to a few hundred items)."""

    def __init__(self, path: Path):
        self._path = path

    # ── internal read/write ────────────────────────────────────────────────
    def _read(self) -> list[WorkItem]:
        if not self._path.exists():
            return []
        raw = self._path.read_bytes()
        if not raw.strip():
            return []
        return _WORKITEMS.validate_json(raw)

    def _write(self, items: list[WorkItem]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        payload = _WORKITEMS.dump_json(items, indent=2)
        # Atomic write: temp file in the same dir, then os.replace (atomic on
        # same filesystem, including on Windows).
        fd, tmp_name = tempfile.mkstemp(
            dir=str(self._path.parent), prefix=".queue-", suffix=".tmp"
        )
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(payload)
            os.replace(tmp_name, self._path)
        except BaseException:
            # Clean up the temp file on any failure so we don't leak it.
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    # ── Store interface ─────────────────────────────────────────────────────
    def upsert(self, item: WorkItem) -> None:
        items = self._read()
        for i, existing in enumerate(items):
            if existing.key == item.key:
                items[i] = item
                break
        else:
            items.append(item)
        self._write(items)

    def get(self, key: str) -> Optional[WorkItem]:
        for item in self._read():
            if item.key == key:
                return item
        return None

    def all(self) -> list[WorkItem]:
        return self._read()

    def resolve(self, ref: str) -> Optional[WorkItem]:
        """Resolve a user-supplied reference to a WorkItem (4.7).

        Accepts either a bare `comment_id` (unique in this fixture) or a full
        `post_id:comment_id` key. The bare comment_id is the ergonomic path;
        the full key is the fallback if a comment_id ever repeats across posts.
        """
        # Exact key match first.
        item = self.get(ref)
        if item is not None:
            return item
        # Otherwise match on bare comment id.
        matches = [it for it in self._read() if it.comment.id == ref]
        if len(matches) == 1:
            return matches[0]
        return None
