"""Idempotent mock publish.

This is the seam to the (out-of-scope) publishing agent that would own the real
platform APIs. There is NO real publishing (section 10) — "publishing" means appending
a record to data/published.json and marking the item published in the queue.

IDEMPOTENCY is the explicit requirement here, so the dedup logic lives in this
module and is unit-tested (test_publish_idempotent.py):

  * published.json is a JSON OBJECT keyed by WorkItem.key (post_id:comment_id),
    so the reviewer can open it and each item appears at most once.
  * Each record carries a content_hash of the published text. Re-running publish
    on an already-published item with unchanged text is a NO-OP: it prints
    "skipped (already published)" and does not rewrite the record or touch the
    store. (The hash also lets a *changed* final_text be detected as a genuinely
    new publish rather than silently dropped.)
  * A freshly approved/edited item is written to published.json and its status
    in the queue is set to `published`.

Atomic write (temp file + os.replace), same as the queue store, so a crash
mid-write can never leave published.json half-written.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, TypeAdapter

from .models import Status, WorkItem
from .store import Store

# Items eligible to be published once the human has disposed them.
PUBLISHABLE = {Status.approved, Status.edited}


def _published_text(item: WorkItem) -> str:
    """What actually goes out: the human's final_text, or the draft as a
    fallback (approve keeps the draft as final_text, so this is belt-and-braces)."""
    return item.final_text or item.draft or ""


def _content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class PublishedRecord(BaseModel):
    key: str
    content_hash: str
    text: str
    platform: str
    published_at: str  # ISO timestamp


# published.json is an object: { "<key>": PublishedRecord, ... }
_RECORDS = TypeAdapter(dict[str, PublishedRecord])


class PublishStore:
    """JSON-file ledger of published items, keyed by WorkItem.key."""

    def __init__(self, path: Path):
        self._path = path

    def load(self) -> dict[str, PublishedRecord]:
        if not self._path.exists():
            return {}
        raw = self._path.read_bytes()
        if not raw.strip():
            return {}
        return _RECORDS.validate_json(raw)

    def save(self, records: dict[str, PublishedRecord]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        payload = _RECORDS.dump_json(records, indent=2)
        fd, tmp_name = tempfile.mkstemp(
            dir=str(self._path.parent), prefix=".published-", suffix=".tmp"
        )
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(payload)
            os.replace(tmp_name, self._path)
        except BaseException:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise


class PublishResult(BaseModel):
    """Outcome of a publish run, so callers can report counts without re-deriving."""
    published: list[str] = []  # keys newly written this run
    skipped: list[str] = []    # keys that were already published (no-op)


def publish(store: Store, published_path: Path) -> PublishResult:
    """Publish approved/edited items idempotently.

    For each candidate item (approved/edited, or already published so the skip
    message can fire), compute its content hash and compare against the ledger:
      * already present with the same hash -> print "skipped", no-op.
      * new (or changed text) -> write the record, mark the item published.
    Returns a PublishResult with the keys published vs skipped this run.
    """
    ledger_store = PublishStore(published_path)
    ledger = ledger_store.load()
    result = PublishResult()
    dirty = False

    for item in store.all():
        # Candidates: items the human approved/edited, plus items already marked
        # published in the queue (so a re-run still reports them as skipped).
        if item.status not in PUBLISHABLE and item.status is not Status.published:
            continue

        text = _published_text(item)
        digest = _content_hash(text)
        existing = ledger.get(item.key)

        if existing is not None and existing.content_hash == digest:
            # Already published with identical content -> idempotent no-op.
            print(f"skipped (already published) [{item.key}]")
            result.skipped.append(item.key)
            continue

        # New publish (or the final_text changed since a prior publish).
        ledger[item.key] = PublishedRecord(
            key=item.key,
            content_hash=digest,
            text=text,
            platform=item.comment.platform.value,
            published_at=datetime.now(timezone.utc).isoformat(),
        )
        dirty = True
        print(f"PUBLISHED [{item.key}] {item.comment.platform.value}: {text}")

        if item.status is not Status.published:
            item.status = Status.published
            store.upsert(item)
        result.published.append(item.key)

    if dirty:
        ledger_store.save(ledger)

    return result
