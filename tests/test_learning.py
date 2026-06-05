"""Learning-signal tests.

Confirms:
  * An edit appends {comment, reply} under the correct platform key.
  * The cap of 5 is enforced (oldest dropped when a 6th is added).
  * A plain approval does NOT write to learned_examples.json.
  * (Done-when) a learned example visibly influences the next draft run.

All isolated under tmp_path the real voice/learned_examples.json is never
touched and run with MockLLM only, no API key.
"""

from __future__ import annotations

import json

import pytest

from engine import config, learning, review
from engine.drafter import MockLLM
from engine.models import Comment, Platform, Status, WorkItem
from engine.store import JsonStore
from engine.voice import load_voice


@pytest.fixture
def learned_path(tmp_path, monkeypatch):
    """Redirect the learned-examples sidecar to a tmp file."""
    path = tmp_path / "learned_examples.json"
    monkeypatch.setattr(config, "LEARNED_EXAMPLES_FILE", path)
    return path


def _pending_item(store: JsonStore, comment_id: str, platform: Platform, text: str) -> None:
    item = WorkItem(
        comment=Comment(id=comment_id, post_id="post_001", platform=platform,
                        author="@x", text=text),
        post_text="(post)",
        draft="machine draft",
        status=Status.pending,
    )
    store.upsert(item)


@pytest.fixture
def store(tmp_path) -> JsonStore:
    return JsonStore(tmp_path / "queue.json")


# ── 1. an edit appends to the correct platform ──────────────────────────────
def test_edit_appends_to_correct_platform(store, learned_path):
    _pending_item(store, "c_sf", Platform.shortform, "does it work on mobile?")
    _pending_item(store, "c_pro", Platform.professional, "does it integrate with SAP?")

    review.edit(store, "c_sf", "Yep, fully mobile! Ping us if you hit a snag.")
    review.edit(store, "c_pro", "Yes — we offer a native SAP integration.")

    data = json.loads(learned_path.read_text(encoding="utf-8"))
    assert data["shortform"] == [
        {"comment": "does it work on mobile?", "reply": "Yep, fully mobile! Ping us if you hit a snag."}
    ]
    assert data["professional"] == [
        {"comment": "does it integrate with SAP?", "reply": "Yes — we offer a native SAP integration."}
    ]


# ── 2. cap of 5 enforced; oldest dropped ────────────────────────────────────
def test_cap_of_five_drops_oldest(learned_path):
    for i in range(6):
        learning.record_edit(f"comment {i}", f"reply {i}", Platform.shortform)

    data = json.loads(learned_path.read_text(encoding="utf-8"))
    examples = data["shortform"]
    assert len(examples) == 5
    # The oldest (comment 0) was dropped; comments 1..5 remain, newest last.
    assert [e["comment"] for e in examples] == [f"comment {i}" for i in range(1, 6)]
    assert examples[-1] == {"comment": "comment 5", "reply": "reply 5"}


# ── 3. a plain approval does NOT write to the sidecar ───────────────────────
def test_approve_does_not_learn(store, learned_path):
    _pending_item(store, "c_ok", Platform.shortform, "great launch!")

    review.approve(store, "c_ok")

    # No sidecar file is created, and nothing is learned from an approval.
    assert not learned_path.exists()


# ── 4. done-when: a learned example influences the next draft ───────────────
def test_learned_example_influences_next_draft(store, learned_path):
    comment_text = "Will there be a dark mode option soon?"
    _pending_item(store, "c_dark", Platform.shortform, comment_text)

    # Baseline: the generic template (no learned example yet).
    voice_before = load_voice(Platform.shortform)
    baseline = MockLLM().draft(store.get("post_001:c_dark"), voice_before)

    # A human edits in a specific, human-authored reply -> learned.
    human_reply = "Dark mode ships next month — stay tuned!"
    review.edit(store, "c_dark", human_reply)

    # Re-draft the SAME comment: the learned reply now drives the draft.
    voice_after = load_voice(Platform.shortform)
    after = MockLLM().draft(store.get("post_001:c_dark"), voice_after)

    assert after != baseline
    # The learned human reply (its core text) now appears in the new draft.
    assert "Dark mode ships next month" in after
