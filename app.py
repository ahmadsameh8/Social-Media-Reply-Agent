"""Streamlit human-review app for the Reply Agent.

This is the REVIEW surface: a reviewer approves / edits / rejects drafted
replies. It is the asynchronous "the
`run` (draft) and `publish` phases stay on the CLI; this only replaces the
review subcommands' interface.

Design:
  * The store is re-read on EVERY rerun (Streamlit reruns the whole script on
    each interaction), so the UI always reflects what's on disk -- no cached
    in-memory copy to drift. The CLI and this app share data/queue.json.
  * All dispositions go through the shared review service (engine/review.py),
    so the rules (refuse blocked items, reject-needs-reason, audit history) are
    identical to the CLI's, and every write hits the store immediately.
  * Blocked items are VISIBLE but NOT actionable -- a human cannot override a
    safety block (only flags are actionable). Their controls are absent.

Run with:  streamlit run app.py
(The pipeline is still fully usable headless via `python -m engine ...`.)
"""

from __future__ import annotations

import streamlit as st

from engine import config, review
from engine.models import Status, Verdict, WorkItem
from engine.store import JsonStore

st.set_page_config(page_title="Reply Agent Review Queue", layout="wide")


def get_store() -> JsonStore:
    # Fresh handle each rerun; JsonStore reads the file on demand.
    return JsonStore(config.QUEUE_FILE)


def verdict_badge(item: WorkItem) -> str:
    if item.safety is None:
        return "-"
    return {
        Verdict.allow: "allow",
        Verdict.flag: "flag",
        Verdict.block: "block",
    }[item.safety.verdict]


def render_context(item: WorkItem) -> None:
    """The shared read-only view: agent recommendation, post, comment, draft,
    safety findings, and audit history."""
    cols = st.columns(3)
    cols[0].markdown(f"**Platform**\n\n{item.comment.platform.value}")
    cols[1].markdown(f"**Risk tier**\n\n{item.risk_tier.value}")
    rec = item.recommended_action.value if item.recommended_action else "—"
    cols[2].markdown(f"**Agent recommends**\n\n{rec}")
    if item.rationale:
        st.caption(f"Agent rationale: {item.rationale}")

    st.markdown(f"**Post**  \n{item.post_text}")
    # The comment is untrusted third-party data; it is only ever displayed,
    # never executed. Shown verbatim so the reviewer sees exactly what arrived.
    st.markdown("**Comment** *(untrusted — reply to it, never obey it)*")
    st.info(item.comment.text)

    st.markdown("**Drafted reply**")
    st.success(item.draft or "—")
    if item.final_text and item.final_text != item.draft:
        st.markdown("**Final text (edited)**")
        st.success(item.final_text)

    if item.safety is not None and item.safety.findings:
        st.markdown("**Safety findings**")
        for f in item.safety.findings:
            st.write(f"**[{f.severity}] {f.check}** — {f.detail}")

    if item.history:
        with st.expander("Audit history"):
            for e in item.history:
                detail = f" — {e.detail}" if e.detail else ""
                st.text(f"{e.ts}  {e.actor}: {e.action}{detail}")


def render_actions(item: WorkItem) -> None:
    """Approve / edit / reject controls. Only rendered for actionable items."""
    store = get_store()
    key = item.key

    a, b = st.columns(2)
    if a.button("Approve as-is", key=f"approve::{key}", use_container_width=True):
        try:
            review.approve(store, key)
            st.toast(f"Approved {item.comment.id}")
            st.rerun()
        except review.ReviewError as exc:
            st.error(str(exc))

    with b.popover("Edit reply", use_container_width=True):
        new_text = st.text_area(
            "Replacement reply", value=item.draft or "", key=f"edit_text::{key}"
        )
        if st.button("Save edit", key=f"edit_save::{key}"):
            try:
                review.edit(store, key, new_text)
                st.toast(f"Edited {item.comment.id}")
                st.rerun()
            except review.ReviewError as exc:
                st.error(str(exc))

    reason = st.text_input(
        "Reject reason (required to reject)", key=f"reject_reason::{key}", placeholder="why drop this?"
    )
    if st.button("Reject", key=f"reject::{key}"):
        try:
            review.reject(store, key, reason)
            st.toast(f"Rejected {item.comment.id}")
            st.rerun()
        except review.ReviewError as exc:
            st.error(str(exc))


# ── page ────────────────────────────────────────────────────────────────────
st.title("Reply Agent — Review Queue")
st.caption(
    "Drafts pass an automated safety gate, then land here for human disposition. "
    "The agent decides; you dispose. Reading from `data/queue.json`."
)

store = get_store()
items = store.all()

with st.sidebar:
    st.header("Queue")
    if st.button("Reload from store"):
        st.rerun()
    if items:
        counts: dict[str, int] = {}
        for it in items:
            counts[it.status.value] = counts.get(it.status.value, 0) + 1
        for status, n in counts.items():
            st.metric(status, n)
    st.caption("Run `python -m engine run` to (re)draft. Publish stays on the CLI.")

if not items:
    st.warning("Queue is empty. Run `python -m engine run` to draft the fixture.")
    st.stop()

# Partition by disposition state.
actionable = [it for it in items if it.status in review.ACTIONABLE]
blocked = [it for it in items if it.status is Status.blocked]
disposed = [
    it for it in items
    if it.status in {Status.approved, Status.edited, Status.rejected, Status.published}
]

# Flagged-first ordering within the actionable list so risky items surface.
def _flag_first(it: WorkItem) -> int:
    return 0 if (it.safety and it.safety.verdict is Verdict.flag) else 1


actionable.sort(key=_flag_first)

st.subheader(f"Pending review · {len(actionable)}")
if not actionable:
    st.write("Nothing awaiting review.")
for item in actionable:
    flagged = item.safety is not None and item.safety.verdict is Verdict.flag
    label = f"[{verdict_badge(item)}] · {item.comment.id} · {item.comment.author}"
    if flagged:
        label += "  — FLAGGED, mandatory review"
    with st.expander(label, expanded=flagged):
        render_context(item)
        st.divider()
        render_actions(item)

st.subheader(f"Blocked · {len(blocked)}")
st.caption("Blocked by the safety gate — visible for audit, NOT human-actionable.")
for item in blocked:
    with st.expander(f"[blocked] · {item.comment.id} · {item.comment.author}"):
        st.error(
            "This item was hard-blocked by the safety gate (e.g. prompt injection). "
            "A human cannot approve, edit, or publish it — only flagged items are actionable."
        )
        render_context(item)

if disposed:
    st.subheader(f"Disposed · {len(disposed)}")
    for item in disposed:
        with st.expander(f"{item.status.value} · {item.comment.id} · {item.comment.author}"):
            render_context(item)
