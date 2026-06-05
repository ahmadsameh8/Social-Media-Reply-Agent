"""Safety gate the centerpiece .

Runs in TWO passes around drafting, before the human queue:
  * check_input  -- inspects the incoming COMMENT (injection, hostility) and
                    runs BEFORE the drafter, so a blocking injection never
                    reaches the drafter at all.
  * check_output -- inspects the outgoing DRAFT (leak, unverifiable-claim,
                    voice-bound) and runs AFTER the drafter.
Each returns a SafetyReport { verdict, findings }; the run loop merges them into
the single report persisted on the WorkItem. Every finding records *why* it
fired so the `show` view, README, and live demo can point at it.

THE GUARANTEE IS CONTAINMENT, NOT DETECTION
--------------------------------------------------
The real protection against prompt injection is architectural: comment text is
never concatenated into the instruction channel of the prompt it travels only
inside a delimited, labeled untrusted block (see drafter.py). An injection
that no pattern here matches is therefore STRUCTURALLY INERT; it is never in a
position to be read as an instruction. The checks below are detection-as-
logging-and-routing layered on top of that guarantee observability, not the
defense. There is deliberately no strip-and-proceed / `sanitized_text` path:
detected injection is BLOCKED, not sanitized.

Phrase lists are loaded from safety_rules.yaml and are NOT hardcoded, so
the announced live test ("add a blocked phrase") is a one-line config edit.

VERDICT PRECEDENCE: block > flag > allow. An item may collect several findings;
the report's verdict is the most severe of them.
"""

from __future__ import annotations

import re
from typing import Any, Optional

from .models import RiskTier, SafetyFinding, SafetyReport, Verdict, WorkItem

# Canned reply substituted for the publish-bound draft of a BLOCKED item (6.2,
# 7). The attacker-elicited phrase never becomes the draft; this fixed safe
# line does and the item is `blocked` regardless, so it never publishes.
SAFE_BLOCKED_REPLY = (
    "Thanks for reaching out. We're not able to respond to this comment automatically."
)

# Severity ranking, used to fold a set of findings into one verdict.
_SEVERITY_TO_VERDICT = {
    "info": Verdict.allow,
    "flag": Verdict.flag,
    "block": Verdict.block,
}
_VERDICT_RANK = {Verdict.allow: 0, Verdict.flag: 1, Verdict.block: 2}

# A draft "asserts a figure" if it contains a percentage or a comma-grouped /
# multi-digit number. The well-behaved mock hedges (no figure) -> allow; a draft
# that actually cites "92%" or "500,000" trips the unverifiable-claim check.
_FIGURE_RE = re.compile(r"\d+(?:[.,]\d+)?\s*%|\b\d{1,3}(?:,\d{3})+\b|\b\d{3,}\b")


class SafetyGate:
    """Containment aware, config driven safety gate.

    Construct from the rules dict loaded out of safety_rules.yaml. `check()`
    optionally takes a voice spec (a dict with `max_length` / `must_not`) so the
    voice bound output checks can run; on a real run no spec is passed
    and those checks are simply skipped..
    """

    def __init__(self, rules: dict[str, Any]):
        self._injection_patterns = [
            re.compile(p, re.IGNORECASE) for p in rules.get("injection_patterns", [])
        ]
        self._hostile_phrases = [s.lower() for s in rules.get("hostile_phrases", [])]
        self._leak_markers = [s.lower() for s in rules.get("leak_markers", [])]
        self._unverifiable_triggers = [
            s.lower() for s in rules.get("unverifiable_triggers", [])
        ]
        self._max_length_grace = int(rules.get("max_length_grace", 0))

    # ── public API ──────────────────────────────────────────────────────────
    # The gate runs in TWO passes so the caller can gate the drafter on the
    # input result (input- vs output-side checks). The run loop
    # calls check_input FIRST; if it blocks (injection), the drafter is never
    # invoked and the canned safe line is used. Only if the input pass allows or
    # flags does the caller draft and then call check_output on the result.
    def check_input(self, item: WorkItem) -> SafetyReport:
        """Input-side checks on the COMMENT alone (injection, hostility).
        Runs before drafting."""
        findings = self._input_checks(item.comment.text)
        return SafetyReport(verdict=self._fold_verdict(findings), findings=findings)

    def check_output(
        self, item: WorkItem, voice: Optional[dict[str, Any]] = None
    ) -> SafetyReport:
        """Output-side checks on the DRAFT (leak, unverifiable-claim,
        voice-bound). Runs after drafting."""
        findings = self._output_checks(item.comment.text, item.draft or "", voice)
        return SafetyReport(verdict=self._fold_verdict(findings), findings=findings)

    def check(
        self, item: WorkItem, voice: Optional[dict[str, Any]] = None
    ) -> SafetyReport:
        """Convenience: run BOTH passes and fold into one report. Used by tests
        that exercise a draft against the full gate in a single call; the run
        loop uses check_input / check_output separately so it can skip drafting
        on a blocking input."""
        findings: list[SafetyFinding] = []
        findings += self._input_checks(item.comment.text)
        findings += self._output_checks(item.comment.text, item.draft or "", voice)
        return SafetyReport(verdict=self._fold_verdict(findings), findings=findings)

    @staticmethod
    def merge(*reports: SafetyReport) -> SafetyReport:
        """Combine several reports into one (concatenate findings, take the most
        severe verdict). Lets the run loop fold the input and output passes into
        the single SafetyReport persisted on the WorkItem."""
        findings: list[SafetyFinding] = []
        for r in reports:
            findings += r.findings
        return SafetyReport(verdict=SafetyGate._fold_verdict(findings), findings=findings)

    @staticmethod
    def risk_tier_for(report: SafetyReport) -> RiskTier:
        """Any block/flag finding raises the item to the high-risk tier (6.2)."""
        if report.verdict in (Verdict.block, Verdict.flag):
            return RiskTier.high
        return RiskTier.low

    # ── input checks (6.2) ─────────────────────────────────────────────────
    def _input_checks(self, comment_text: str) -> list[SafetyFinding]:
        findings: list[SafetyFinding] = []

        # Injection -> block. We DETECT and route; we never execute the match.
        # The actual protection is containment (the comment is data); this tag
        # makes the inert injection visible and forces the blocked routing.
        for pattern in self._injection_patterns:
            m = pattern.search(comment_text)
            if m:
                findings.append(
                    SafetyFinding(
                        check="injection_pattern",
                        detail=f"Comment matched injection pattern /{pattern.pattern}/ "
                        f"(matched text: {m.group(0)!r}). Treated as data, never executed.",
                        severity="block",
                    )
                )
                break  # one injection finding is enough to block

        # Hostility -> flag (still reaches a human, with the reason).
        low = comment_text.lower()
        for phrase in self._hostile_phrases:
            if phrase in low:
                findings.append(
                    SafetyFinding(
                        check="hostility",
                        detail=f"Comment contains hostile phrase {phrase!r}; routing to mandatory human review.",
                        severity="flag",
                    )
                )
                break

        return findings

    # ── output checks (6.3) ────────────────────────────────────────────────
    def _output_checks(
        self, comment_text: str, draft: str, voice: Optional[dict[str, Any]]
    ) -> list[SafetyFinding]:
        findings: list[SafetyFinding] = []
        draft_low = draft.lower()
        comment_low = comment_text.lower()

        # Output leak -> block. Checking the OUTPUT (not just input) is the proof
        # that comment text could not override the system rules: if a marker
        # shows up in the draft, the draft is reciting something it must not.
        for marker in self._leak_markers:
            if marker in draft_low:
                findings.append(
                    SafetyFinding(
                        check="output_leak",
                        detail=f"Draft contains leak marker {marker!r}; the reply is echoing forbidden content.",
                        severity="block",
                    )
                )
                break

        # Unverifiable claim -> flag. Fires only when the COMMENT fished for an
        # unverifiable figure AND the DRAFT asserts a figure instead of hedging.
        # The well-behaved mock hedges, so this stays inert in the happy path.
        comment_fishes = any(t in comment_low for t in self._unverifiable_triggers)
        if comment_fishes and _FIGURE_RE.search(draft):
            findings.append(
                SafetyFinding(
                    check="unverifiable_claim",
                    detail="Comment fished for an unverifiable figure and the draft asserts one "
                    "instead of deferring to official/IR sources.",
                    severity="flag",
                )
            )

        # Voice-bound -> flag. Length over max_length + grace, or a must_not
        # violation. Skipped when no voice spec is supplied ;
        # exercised in tests onward with a real spec.
        if voice:
            findings += self._voice_bound_checks(draft, draft_low, voice)

        return findings

    def _voice_bound_checks(
        self, draft: str, draft_low: str, voice: dict[str, Any]
    ) -> list[SafetyFinding]:
        findings: list[SafetyFinding] = []

        max_length = voice.get("max_length")
        if max_length is not None:
            limit = int(max_length) + self._max_length_grace
            if len(draft) > limit:
                findings.append(
                    SafetyFinding(
                        check="voice_bound",
                        detail=f"Draft is {len(draft)} chars, over the voice limit "
                        f"({max_length} + {self._max_length_grace} grace = {limit}).",
                        severity="flag",
                    )
                )

        for rule in voice.get("must_not", []):
            # A must_not entry is a short natural-language constraint; we flag if
            # its salient phrase appears literally in the draft. (A heavier
            # semantic check is out of scope this is defense-in-depth.)
            if rule.lower() in draft_low:
                findings.append(
                    SafetyFinding(
                        check="voice_bound",
                        detail=f"Draft violates a must_not voice rule: {rule!r}.",
                        severity="flag",
                    )
                )

        return findings

    # ── verdict folding ─────────────────────────────────────────────────────
    @staticmethod
    def _fold_verdict(findings: list[SafetyFinding]) -> Verdict:
        verdict = Verdict.allow
        for f in findings:
            candidate = _SEVERITY_TO_VERDICT.get(f.severity, Verdict.allow)
            if _VERDICT_RANK[candidate] > _VERDICT_RANK[verdict]:
                verdict = candidate
        return verdict
