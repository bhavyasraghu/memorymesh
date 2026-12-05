"""Core data structures for MemoryMesh."""
from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from enum import Enum
from typing import Optional


class Status(str, Enum):
    CURRENT = "current"            # believed true right now
    HISTORICAL = "historical"      # was true during [valid_from, valid_to)
    REJECTED = "rejected"          # kept for audit, never used for answers
    NEEDS_REVIEW = "needs_review"  # still active, but something it depends on changed


class Decision(str, Enum):
    NEW = "NEW"              # nothing related exists yet
    REINFORCE = "REINFORCE"  # duplicate: same fact from another source -> confidence up
    REPLACE = "REPLACE"      # new value supersedes the old one in time
    MODIFY = "MODIFY"        # new value refines / adds detail to the old one
    COEXIST = "COEXIST"      # both can be true (different context, multi-valued, or older period)
    REJECT = "REJECT"
    DELETE = "DELETE"        # the user removed a memory (never chosen by the engine)        # new claim is less trustworthy than what we already know


# Attributes that can legitimately hold many values at once ("uses Redis" + "uses Postgres").
MULTI_VALUED_ATTRIBUTES = {"uses", "uses_tool", "dependency", "skill", "member", "tag", "language", "service"}

GLOBAL_CONTEXT = "global"


def today_iso() -> str:
    return date.today().isoformat()


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


@dataclass
class Fact:
    """A structured claim extracted from text, before it becomes a memory."""
    subject: str
    attribute: str
    value: str
    text: str
    context: str = GLOBAL_CONTEXT
    valid_from: Optional[str] = None   # when the claim became true (ISO date)
    negated: bool = False              # "X no longer uses Y"
    multi_valued: Optional[bool] = None
    depends_on_hint: Optional[str] = None  # free text naming something this fact relies on


@dataclass
class Memory:
    subject: str
    attribute: str
    value: str
    text: str
    source: str
    source_reliability: float
    confidence: float
    valid_from: str
    valid_to: Optional[str] = None
    context: str = GLOBAL_CONTEXT
    status: Status = Status.CURRENT
    negated: bool = False
    multi_valued: bool = False
    sources: list = field(default_factory=list)      # provenance: every source that asserted it
    supersedes: list = field(default_factory=list)   # ids of memories this replaced
    refines: list = field(default_factory=list)      # ids of memories this refined (MODIFY)
    superseded_by: Optional[str] = None
    contradicts: list = field(default_factory=list)  # ids of memories it conflicts with
    depends_on: list = field(default_factory=list)   # ids of memories it relies on
    recorded_at: str = field(default_factory=now_iso)
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])

    @property
    def key(self) -> tuple:
        return (self.subject, self.attribute)

    @property
    def is_active(self) -> bool:
        return self.status in (Status.CURRENT, Status.NEEDS_REVIEW)

    def valid_at(self, when: str) -> bool:
        if self.status == Status.REJECTED:
            return False
        if self.valid_from and when < self.valid_from:
            return False
        if self.valid_to and when >= self.valid_to:
            return False
        return True

    def label(self) -> str:
        neg = "NOT " if self.negated else ""
        ctx = "" if self.context == GLOBAL_CONTEXT else f" [{self.context}]"
        return f"{self.subject} · {self.attribute} = {neg}{self.value}{ctx}"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["status"] = self.status.value
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Memory":
        d = dict(d)
        d["status"] = Status(d["status"])
        return cls(**d)


@dataclass
class DecisionRecord:
    """One entry in the audit log: what came in, what we decided, and why."""
    decision: Decision
    reason: str
    new_memory_id: str
    fact_label: str
    source: str
    target_ids: list = field(default_factory=list)
    flagged_ids: list = field(default_factory=list)   # dependents put into needs_review
    engine: str = "rules"                            # "rules", "llm" or "llm+rules"
    at: str = field(default_factory=now_iso)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["decision"] = self.decision.value
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "DecisionRecord":
        d = dict(d)
        d["decision"] = Decision(d["decision"])
        return cls(**d)
