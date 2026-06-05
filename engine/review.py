"""Human review service the disposition logic, UI-agnostic.

`approve` / `edit` / `reject` are the human's DISPOSE actions on a queued item.
The rules live here, in one place, so BOTH review surfaces the Typer CLI and
the Streamlit app enforce them identically and the audit trail can never
drift between them:

  * Only ACTIONABLE items can be disposed. An item is actionable iff its status
    is `pending` (which includes safety-flagged items). A `blocked` item is
    visible but NOT human-actionable a human cannot override a safety block
    (only flags are actionable). Already-disposed items (approved/edited/
    rejected/published) are likewise refused.
  * `reject` REQUIRES a non-empty reason.
  * Every action appends an Event to the item's history (actor="reviewer") and
    upserts immediately, so the change survives a restart.

Callers translate `ReviewError` into their own idiom (CLI -> non-zero exit;
Streamlit -> st.error). Untrusted-input note: an edited reply / reject reason is
human-authored and trusted relative to the comment; it is still stored as data
and never interpreted as an instruction.
"""

from __future__ import annotations

from datetime import datetime, timezone

from . import learning
from .models import Event, Status, WorkItem
from .store import Store

# An item is human-actionable only while pending. Flagged items are `pending`
# too (the flag is surfaced via safety.findings), so they remain actionable.
ACTIONABLE = {Status.pending}


class ReviewError(Exception):
    """Raised when a disposition is not permitted (item missing, not actionable,
    or a required reason is absent)."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _require_actionable(store: Store, ref: str, verb: str) -> WorkItem:
    item = store.resolve(ref)
    if item is None:
        raise ReviewError(f"No item found for {ref!r}.")
    if item.status not in ACTIONABLE:
        if item.status is Status.blocked:
            raise ReviewError(
                f"Cannot {verb} {ref!r}: it is BLOCKED by the safety gate and is "
                f"not human-actionable (only flagged items are)."
            )
        raise ReviewError(
            f"Cannot {verb} {ref!r}: status is {item.status.value} (expected pending)."
        )
    return item


def approve(store: Store, ref: str) -> WorkItem:
    """Accept the draft as-is: pending -> approved. final_text becomes the draft."""
    item = _require_actionable(store, ref, "approve")
    item.status = Status.approved
    item.final_text = item.draft
    item.history.append(Event(ts=_now(), actor="reviewer", action="approved"))
    store.upsert(item)
    return item


def edit(store: Store, ref: str, text: str) -> WorkItem:
    """Replace the draft with human-authored text: pending -> edited.

    LEARNING SIGNAL: the edited reply is human-authored and trusted,
    so it is recorded as a few-shot example for the comment's platform. A plain
    `approve` keeps the machine draft and is deliberately NOT learned from."""
    if not text or not text.strip():
        raise ReviewError("Edit requires non-empty replacement text.")
    item = _require_actionable(store, ref, "edit")
    item.status = Status.edited
    item.final_text = text
    item.history.append(Event(ts=_now(), actor="reviewer", action="edited", detail=text))
    store.upsert(item)

    # Feed the trusted, human-authored reply back into the policy. Learn the
    # ORIGINAL comment paired with the human's reply (not the machine draft).
    learning.record_edit(item.comment.text, text, item.comment.platform)
    return item


def reject(store: Store, ref: str, reason: str) -> WorkItem:
    """Drop an item: pending -> rejected. A non-empty reason is required."""
    if not reason or not reason.strip():
        raise ReviewError("Reject requires a non-empty reason.")
    item = _require_actionable(store, ref, "reject")
    item.status = Status.rejected
    item.review_reason = reason
    item.history.append(Event(ts=_now(), actor="reviewer", action="rejected", detail=reason))
    store.upsert(item)
    return item
