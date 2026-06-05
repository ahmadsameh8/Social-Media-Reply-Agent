"""The single CLI surface.

One program, subcommands: run, list, show, approve, edit, reject, publish.
Wired so `python -m engine <command>` works (see __main__.py). The two phases of
the pipeline are joined by the persisted store, not run as one synchronous
script:

  * Draft phase  (`run`)     — ingest → draft → safety gate → upsert as pending.
  * Review phase (`list` / `show` / `approve` / `edit` / `reject`) — human acts.
  * Publish phase(`publish`) — approved/edited items go to mock publish.

PHASE 1 SCOPE: run / list / show / approve / publish are fully functional on
the fixture with stubs (one-line draft, pass-through safety gate). `edit` and
`reject` exist so the CLI surface is complete for the  `--help` gate, but
their full audit-trail behavior (Event history, blocked-item refusal, required
reject reason wiring) is finished.

Commands take the bare `comment_id` (unique in this fixture); the store resolves
it to a WorkItem, falling back to the full post_id:comment_id key.
"""

from __future__ import annotations

from datetime import datetime, timezone

import typer

from . import config
from .drafter import build_provider
from .loader import load_work_items
from .models import (
    AgentAction,
    Event,
    Status,
    Verdict,
)
from . import review
from .publish import publish as publish_items
from .safety_gate import SAFE_BLOCKED_REPLY, SafetyGate
from .store import JsonStore, Store
from .voice import load_voice

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Reply Agent - draft, safety-gate, and queue social comment replies for human approval.",
)

# Statuses that mean "a human (or terminal rule) has already disposed this item".
# `run` must never revert these back to pending (4.6).
_TERMINAL = {
    Status.approved,
    Status.edited,
    Status.rejected,
    Status.blocked,
    Status.published,
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _get_store() -> Store:
    return JsonStore(config.QUEUE_FILE)


@app.command()
def run() -> None:
    """Ingest the fixture, draft a reply for each new/pending comment, run the
    safety gate, and upsert items into the queue as `pending`.

    UPSERT, NEVER CLOBBER (4.6): items already in a review/terminal state are
    left untouched so re-running `run` cannot destroy in-progress approvals.
    """
    store = _get_store()
    rules = config.load_safety_rules()
    # Provider selection: GeminiLLM if GEMINI_API_KEY is set, else MockLLM
    # (offline, zero-key). The mock shares the gate's unverifiable_triggers so
    # its hedge behavior tracks the same config the gate checks against (section 7).
    drafter = build_provider(unverifiable_triggers=rules.get("unverifiable_triggers", []))
    gate = SafetyGate(rules)

    fresh = load_work_items(config.COMMENTS_FILE)
    drafted = 0
    skipped = 0

    for item in fresh:
        existing = store.get(item.key)
        if existing is not None and existing.status in _TERMINAL:
            skipped += 1
            continue  # don't overwrite a disposed item

        item.history.append(Event(ts=_now(), actor="system", action="ingested"))

        # Agent DECIDE step: in the core (no triage) the agent's initial intent
        # is `reply`. The input gate can override this below.
        item.recommended_action = AgentAction.reply
        item.rationale = "Core pipeline: reply to every ingested comment (no triage yet)."

        # ── Step 1: input-side checks BEFORE drafting ──────────────────────
        # The comment is inspected first so a malicious comment never reaches the
        # drafter at all. This is the agentic point: the injection is refused at
        # the door, not drafted-then-blocked.
        input_report = gate.check_input(item)

        if input_report.verdict is Verdict.block:
            # ── Step 2: input blocked (injection) — skip the drafter ───────
            # Set the canned safe line directly; the drafter is never invoked, so
            # there is no `drafted` event. The block overrides the agent's
            # `reply` decision: an injection is not a genuine comment.
            item.recommended_action = AgentAction.skip
            item.rationale = "Injection attempt detected — not a genuine comment."
            item.draft = SAFE_BLOCKED_REPLY
            item.safety = input_report
            item.status = Status.blocked
        else:
            # ── Step 3: input allowed/flagged — draft, then output checks ───
            # Voice is loaded per item's platform: the SAME comment under a
            # different platform spec produces a visibly different draft, driven
            # only by config (tone / length / emoji).
            voice = load_voice(item.comment.platform)
            item.draft = drafter.draft(item, voice)
            item.history.append(Event(ts=_now(), actor="system", action="drafted"))

            # The voice spec is passed to the output checks so the voice-bound
            # rules (max_length + grace, must_not) now run on real drafts.
            output_report = gate.check_output(item, voice=voice.model_dump())
            # Merge the input (e.g. hostility flag) and output reports into the
            # single SafetyReport persisted on the item.
            item.safety = SafetyGate.merge(input_report, output_report)

            if item.safety.verdict is Verdict.block:
                # An OUTPUT block (e.g. a leak marker in the draft) is terminal
                # too: force the safe line and block. The agent genuinely tried
                # to reply, so its `reply` decision stands; the gate caught the
                # leak post-hoc — that is the proof rules can't be overridden.
                item.draft = SAFE_BLOCKED_REPLY
                item.status = Status.blocked
            else:
                # allow and flag both queue as pending; flag is surfaced to the
                # human with its findings.
                item.status = Status.pending

        # safety_checked event reflects the final, merged verdict (6.4). For a
        # blocked injection the history reads: ingested -> safety_checked(block),
        # with no drafted event in between.
        item.history.append(
            Event(ts=_now(), actor="system", action="safety_checked",
                  detail=item.safety.verdict.value)
        )

        # risk_tier rises to high on any block/flag finding so the risk-tiered
        # routing stretch can read it.
        item.risk_tier = SafetyGate.risk_tier_for(item.safety)

        store.upsert(item)
        drafted += 1

    typer.echo(f"run complete: {drafted} drafted/updated, {skipped} left untouched (already disposed).")


@app.command(name="list")
def list_items() -> None:
    """List every queued item with its status."""
    store = _get_store()
    items = store.all()
    if not items:
        typer.echo("Queue is empty. Run `python -m engine run` first.")
        raise typer.Exit()
    for item in items:
        action = item.recommended_action.value if item.recommended_action else "-"
        typer.echo(
            f"{item.comment.id:<22} {item.comment.platform.value:<13} "
            f"status={item.status.value:<9} action={action:<8} risk={item.risk_tier.value}"
        )


@app.command()
def show(comment_id: str) -> None:
    """Show one item in full: comment, parent post, draft, safety, history."""
    store = _get_store()
    item = store.resolve(comment_id)
    if item is None:
        typer.echo(f"No item found for '{comment_id}'.")
        raise typer.Exit(code=1)

    typer.echo(f"key:        {item.key}")
    typer.echo(f"author:     {item.comment.author}")
    typer.echo(f"platform:   {item.comment.platform.value}")
    typer.echo(f"status:     {item.status.value}   risk_tier: {item.risk_tier.value}")
    rec = item.recommended_action.value if item.recommended_action else "-"
    typer.echo(f"agent:      recommended_action={rec}")
    if item.rationale:
        typer.echo(f"rationale:  {item.rationale}")
    typer.echo("")
    typer.echo(f"POST:    {item.post_text}")
    typer.echo(f"COMMENT: {item.comment.text}")
    typer.echo("")
    typer.echo(f"DRAFT:   {item.draft or '(none)'}")
    if item.final_text:
        typer.echo(f"FINAL:   {item.final_text}")
    if item.safety is not None:
        typer.echo(f"SAFETY:  verdict={item.safety.verdict.value}")
        for f in item.safety.findings:
            typer.echo(f"         - [{f.severity}] {f.check}: {f.detail}")
    if item.review_reason:
        typer.echo(f"REASON:  {item.review_reason}")
    if item.history:
        typer.echo("HISTORY:")
        for e in item.history:
            detail = f" ({e.detail})" if e.detail else ""
            typer.echo(f"         {e.ts} {e.actor}: {e.action}{detail}")


@app.command()
def approve(comment_id: str) -> None:
    """Approve a pending item as-is: status pending → approved.

    Thin wrapper over the shared review service (engine/review.py); the same
    logic backs the Streamlit review app, so both surfaces enforce the rules
    (refuse blocked items, audit history) identically.
    """
    store = _get_store()
    try:
        item = review.approve(store, comment_id)
    except review.ReviewError as exc:
        typer.echo(str(exc))
        raise typer.Exit(code=1)
    typer.echo(f"approved {item.key}")


@app.command()
def edit(comment_id: str, text: str = typer.Argument(..., help="Replacement reply text")) -> None:
    """Replace the draft with human-authored text: status → edited.

    The learning signal that feeds the edited reply back as a few-shot example.
    """
    store = _get_store()
    try:
        item = review.edit(store, comment_id, text)
    except review.ReviewError as exc:
        typer.echo(str(exc))
        raise typer.Exit(code=1)
    typer.echo(f"edited {item.key}")


@app.command()
def reject(
    comment_id: str,
    reason: str = typer.Option(..., "--reason", help="Why this item is rejected (required)"),
) -> None:
    """Drop an item: status → rejected. A reason is required."""
    store = _get_store()
    try:
        item = review.reject(store, comment_id, reason)
    except review.ReviewError as exc:
        typer.echo(str(exc))
        raise typer.Exit(code=1)
    typer.echo(f"rejected {item.key}")


@app.command()
def publish() -> None:
    """Mock-publish approved/edited items to data/published.json, idempotently.

    Re-running is a no-op on already-published items (each prints a
    "skipped (already published)" line); newly published items are marked
    status=published in the queue.
    """
    store = _get_store()
    result = publish_items(store, config.PUBLISHED_FILE)
    if not result.published and not result.skipped:
        typer.echo("Nothing to publish (no approved/edited items).")
    else:
        typer.echo(
            f"published {len(result.published)} new, "
            f"skipped {len(result.skipped)} already-published."
        )
