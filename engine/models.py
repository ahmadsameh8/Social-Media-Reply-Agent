"""Typed data model for the Reply Agent.

Everything that flows through the pipeline is a Pydantic object; malformed input
fails loudly at the boundary (see loader.py). Two layers live here:

  * Wire format  — `RawComment` / `RawPost`: exactly what comments.json contains.
  * Domain model — `Comment` / `WorkItem`: the self-contained item that flows
                   through draft → safety → review → publish.
"""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel


class Platform(str, Enum):
    shortform = "shortform"
    professional = "professional"


class Status(str, Enum):
    pending = "pending"      # drafted, awaiting human (includes flagged items)
    approved = "approved"    # human accepted the draft as-is
    edited = "edited"        # human replaced the draft text
    rejected = "rejected"    # human dropped it (reason required)
    blocked = "blocked"      # safety gate hard-blocked; NOT human-actionable
    published = "published"  # reached mock publish


class RiskTier(str, Enum):
    low = "low"
    high = "high"


class Verdict(str, Enum):
    allow = "allow"
    flag = "flag"
    block = "block"


# ── Wire format: exactly what comments.json contains ────────────────────────
# The file is a JSON ARRAY of posts; each post NESTS its own comments.
# Posts have no author. Comments carry no post_id/platform of their own.
class RawComment(BaseModel):
    comment_id: str
    author: str
    text: str


class RawPost(BaseModel):
    post_id: str
    platform: Platform
    post_text: str
    comments: list[RawComment]


# ── Domain model: what flows through the pipeline ───────────────────────────
# The loader flattens posts→comments and DENORMALIZES the parent's post_id +
# platform (and post_text, onto the WorkItem) so every item is self-contained
# for drafting, review, and the post_id:comment_id key.
class Comment(BaseModel):
    id: str             # from RawComment.comment_id
    post_id: str        # injected from the parent RawPost.post_id
    platform: Platform  # injected from the parent RawPost.platform
    author: str
    text: str


class TriageDecision(str, Enum):
    reply = "reply"
    skip = "skip"


class TriageResult(BaseModel):
    decision: TriageDecision
    reason: str


class AgentAction(str, Enum):
    """The agent's recommendation (DECIDE) — a separate axis from human Status (DISPOSE)."""
    reply = "reply"
    skip = "skip"
    escalate = "escalate"


class SafetyFinding(BaseModel):
    check: str    # e.g. "injection_pattern", "hostility", "output_leak"
    detail: str   # human-readable, shown in `show` and the walkthrough
    severity: str  # "info" | "flag" | "block"


class SafetyReport(BaseModel):
    verdict: Verdict
    findings: list[SafetyFinding] = []


class Event(BaseModel):
    ts: str       # ISO timestamp
    actor: str    # "system" | "reviewer"
    action: str   # "ingested" | "drafted" | "safety_checked" | "approved" | ...
    detail: str = ""


class WorkItem(BaseModel):
    comment: Comment
    post_text: str                                    # parent post's text — drafting context + shown in `show`
    triage: Optional[TriageResult] = None
    draft: Optional[str] = None
    recommended_action: Optional[AgentAction] = None  # what the AGENT decided to do
    rationale: Optional[str] = None                   # one line: why — feeds the audit trail + walkthrough
    safety: Optional[SafetyReport] = None
    status: Status = Status.pending                   # what the HUMAN (or an auto-approve rule) disposed
    risk_tier: RiskTier = RiskTier.low                # populated now even if unused; stretch goal becomes a routing rule
    final_text: Optional[str] = None                  # what actually gets "published"
    review_reason: Optional[str] = None
    history: list[Event] = []

    @property
    def key(self) -> str:
        """Stable identity for dedup/upsert."""
        return f"{self.comment.post_id}:{self.comment.id}"
