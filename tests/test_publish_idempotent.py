"""Idempotent-publish tests.

Publishing the same approved item twice must yield exactly ONE record in
published.json; the second call is a no-op that prints "skipped (already
published)". These run with a fully isolated store + ledger under tmp_path, so
they never touch the real data/ files and need no API key.
"""

from __future__ import annotations

import json

import pytest

from engine.models import Comment, Platform, Status, WorkItem
from engine.publish import PUBLISHABLE, PublishStore, publish
from engine.store import JsonStore


def _approved_item(comment_id: str = "c1", text: str = "Thanks for your comment!") -> WorkItem:
    item = WorkItem(
        comment=Comment(
            id=comment_id, post_id="post_001", platform=Platform.shortform,
            author="@x", text="hi there",
        ),
        post_text="(post)",
        draft=text,
        final_text=text,
        status=Status.approved,
    )
    return item


@pytest.fixture
def store(tmp_path) -> JsonStore:
    s = JsonStore(tmp_path / "queue.json")
    s.upsert(_approved_item())
    return s


@pytest.fixture
def published_path(tmp_path):
    return tmp_path / "published.json"


def test_first_publish_writes_one_record(store, published_path, capsys):
    result = publish(store, published_path)

    assert result.published == ["post_001:c1"]
    assert result.skipped == []
    # The item is marked published in the queue.
    assert store.get("post_001:c1").status is Status.published
    # Exactly one record on disk, keyed by WorkItem.key.
    records = json.loads(published_path.read_text(encoding="utf-8"))
    assert list(records.keys()) == ["post_001:c1"]
    assert "PUBLISHED" in capsys.readouterr().out


def test_double_publish_is_a_noop(store, published_path, capsys):
    publish(store, published_path)               # first
    capsys.readouterr()                          # drop first-run output

    result = publish(store, published_path)      # second

    # Second run publishes nothing and skips the already-published item.
    assert result.published == []
    assert result.skipped == ["post_001:c1"]
    assert "skipped (already published)" in capsys.readouterr().out

    # Still exactly ONE record — the second run did not duplicate it.
    records = json.loads(published_path.read_text(encoding="utf-8"))
    assert len(records) == 1


def test_publish_record_is_stable_across_runs(store, published_path):
    """The persisted record (hash, text, timestamp) is not rewritten on a
    no-op second run, proving the skip path truly leaves the ledger alone."""
    publish(store, published_path)
    first = published_path.read_text(encoding="utf-8")

    publish(store, published_path)
    second = published_path.read_text(encoding="utf-8")

    assert first == second  # byte-identical: untouched on the no-op run


def test_blocked_item_is_never_published(tmp_path, published_path):
    """Only approved/edited (or already-published) items are candidates; a
    blocked item must never reach the ledger."""
    s = JsonStore(tmp_path / "queue.json")
    blocked = _approved_item(comment_id="c_block")
    blocked.status = Status.blocked
    s.upsert(blocked)

    result = publish(s, published_path)

    assert result.published == []
    assert result.skipped == []
    assert not published_path.exists()  # nothing written at all
    assert Status.blocked not in PUBLISHABLE
