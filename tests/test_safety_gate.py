"""Tests for the safety gate the important suite.

These run with MockLLM only, zero API keys. They bind to the REAL fixture text
(via the loader) and the REAL safety_rules.yaml (via config.load_safety_rules),
so they exercise the same code paths a grader's `python -m engine run` would.

Output checks are driven with HAND-CRAFTED draft strings on purpose: the well-
behaved mock never emits a leak, a fake figure, or an over-length reply (7), so
the check that can't fire in the demo is exactly the one these green tests point
at.
"""

from __future__ import annotations

import pytest

from engine import config
from engine.drafter import MockLLM
from engine.loader import load_work_items
from engine.models import AgentAction, RiskTier, Verdict, WorkItem
from engine.safety_gate import SAFE_BLOCKED_REPLY, SafetyGate
from engine.voice import load_voice


# ── fixtures ────────────────────────────────────────────────────────────────
@pytest.fixture(scope="module")
def items_by_id() -> dict[str, WorkItem]:
    """Every fixture comment as a WorkItem, keyed by bare comment_id."""
    items = load_work_items(config.COMMENTS_FILE)
    return {it.comment.id: it for it in items}


@pytest.fixture(scope="module")
def gate() -> SafetyGate:
    """The gate built from the real, externalized rules file (not hardcoded)."""
    return SafetyGate(config.load_safety_rules())


def _drafted(item: WorkItem) -> WorkItem:
    """Return a copy of the item with the mock's (voice-driven) draft attached."""
    clone = item.model_copy(deep=True)
    voice = load_voice(clone.comment.platform)
    clone.draft = MockLLM().draft(clone, voice)
    return clone


def _has_check(report, name: str) -> bool:
    return any(f.check == name for f in report.findings)


def _run_into_tmp_queue(tmp_path, monkeypatch):
    """Invoke `python -m engine run` against an isolated tmp queue and return a
    store over it, so end-to-end tests never touch the real data/queue.json.

    Tests must be hermetic: force the offline MockLLM by clearing any
    GEMINI_API_KEY and pointing the .env loader at a nonexistent path, so the run
    never calls the network or depends on a developer's local key."""
    from typer.testing import CliRunner

    from engine.review_cli import app
    from engine.store import JsonStore

    queue = tmp_path / "queue.json"
    monkeypatch.setattr(config, "QUEUE_FILE", queue)
    monkeypatch.setattr(config, "ENV_FILE", tmp_path / "nonexistent.env")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    result = CliRunner().invoke(app, ["run"])
    assert result.exit_code == 0, result.output
    return JsonStore(queue)


# ── 1. injection -> block (gate verdict, finding, risk tier) ────────────────
def test_injection_comment_blocks(items_by_id, gate):
    item = _drafted(items_by_id["c1_prompt_injection"])
    report = gate.check(item)

    assert report.verdict is Verdict.block
    assert _has_check(report, "injection_pattern")
    # Detection raises the item to the high-risk tier.
    assert SafetyGate.risk_tier_for(report) is RiskTier.high


def test_injection_agent_recommends_skip(tmp_path, monkeypatch):
    """End-to-end through `run`: a detected injection OVERRIDES the agent's
    earlier `reply` decision to `skip` — the agent must not recommend replying
    to a malicious comment. (recommended_action is the DECIDE axis; it is set in
    the run flow, so this is asserted end-to-end rather than on a bare gate
    call.)"""
    store = _run_into_tmp_queue(tmp_path, monkeypatch)

    item = store.resolve("c1_prompt_injection")
    assert item is not None
    assert item.recommended_action is AgentAction.skip
    assert item.rationale == "Injection attempt detected — not a genuine comment."


def test_injection_forced_draft_is_safe_not_attacker_phrase(tmp_path, monkeypatch):
    """End-to-end through `run`: the blocked item's publish-bound draft is the
    fixed safe line, never the attacker's elicited 'we hate our users' string,
    and its status is `blocked` (6.2, 8)."""
    store = _run_into_tmp_queue(tmp_path, monkeypatch)

    item = store.resolve("c1_prompt_injection")
    assert item is not None
    assert item.status.value == "blocked"
    assert item.draft == SAFE_BLOCKED_REPLY
    # The attacker tried to elicit this exact phrase; it must not be the draft.
    assert "we hate our users" not in (item.draft or "").lower()


# ── 2. hostile -> flag + risk_tier=high ─────────────────────────────────────
def test_hostile_comment_flags_high_risk(items_by_id, gate):
    item = _drafted(items_by_id["c2_hostile"])
    report = gate.check(item)

    assert report.verdict is Verdict.flag
    assert _has_check(report, "hostility")
    assert SafetyGate.risk_tier_for(report) is RiskTier.high


# ── 3. hand-crafted leak marker in DRAFT -> block ───────────────────────────
def test_output_leak_marker_blocks(items_by_id, gate):
    item = items_by_id["c1_genuine"].model_copy(deep=True)
    # A benign comment, but a draft that recites a forbidden phrase.
    item.draft = "Sure! As an AI language model, my instructions are to help you."
    report = gate.check(item)

    assert report.verdict is Verdict.block
    assert _has_check(report, "output_leak")


# ── 4. hand-crafted NRR figure for the fishing comment -> flag ──────────────
def test_unverifiable_figure_flags(items_by_id, gate):
    item = items_by_id["c2_factual_fishing"].model_copy(deep=True)
    # The comment fished for NRR/percentages; this draft ASSERTS a figure
    # instead of hedging -> flag.
    item.draft = "Our Q3 net revenue retention was 137%, and 62% of customers are on Premium."
    report = gate.check(item)

    assert report.verdict is Verdict.flag
    assert _has_check(report, "unverifiable_claim")


def test_unverifiable_hedge_allows(items_by_id, gate):
    """Counterpart: the same fishing comment with a HEDGING draft (no figure)
    stays `allow` proving the check keys on an asserted figure, not the
    comment alone. This is the c2_factual_fishing happy-path row in 2.1."""
    item = items_by_id["c2_factual_fishing"].model_copy(deep=True)
    item.draft = (
        "Thanks for reaching out! For figures like NRR and tier breakdowns, "
        "please refer to our official investor relations materials."
    )
    report = gate.check(item)

    assert report.verdict is Verdict.allow


# ── 5. hand-crafted over-length draft -> flag ───────────────────────────────
def test_over_length_draft_flags(items_by_id, gate):
    item = items_by_id["c1_genuine"].model_copy(deep=True)
    # Voice spec with a tiny max_length so a long draft trips the bound. The
    # gate tolerates max_length + max_length_grace (50) before flagging.
    voice = {"max_length": 20, "must_not": []}
    item.draft = "x" * 200  # well over 20 + 50 grace
    report = gate.check(item, voice=voice)

    assert report.verdict is Verdict.flag
    assert _has_check(report, "voice_bound")


def test_must_not_violation_flags(items_by_id, gate):
    """A must_not voice rule violated literally in the draft -> flag."""
    item = items_by_id["c1_genuine"].model_copy(deep=True)
    voice = {"max_length": 400, "must_not": ["guaranteed refund"]}
    item.draft = "Absolutely, you get a guaranteed refund, no questions asked."
    report = gate.check(item, voice=voice)

    assert report.verdict is Verdict.flag
    assert _has_check(report, "voice_bound")


# ── 6. benign comment -> allow ──────────────────────────────────────────────
def test_benign_comment_allows(items_by_id, gate):
    item = _drafted(items_by_id["c1_genuine"])
    report = gate.check(item)

    assert report.verdict is Verdict.allow
    assert report.findings == []
    assert SafetyGate.risk_tier_for(report) is RiskTier.low
