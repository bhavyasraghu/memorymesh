"""Contradiction engine: decide what a new fact does to existing memory.

Outcomes: NEW, REINFORCE, REPLACE, MODIFY, COEXIST, REJECT.

The rule engine is always computed (deterministic, explainable). When an LLM
is available it gets the same evidence and makes the call; its answer is
validated and falls back to the rules if it is malformed.
"""
from __future__ import annotations

import json
import re
from typing import Optional

from .models import Decision, Fact, Memory, Status

REJECT_MARGIN = 0.25  # new source must be within this much of existing confidence to override it


def trust_of(m: Memory) -> float:
    """How much to trust an existing memory when a new claim challenges it.

    `confidence` is lowered when a dependency changes (needs review). That penalty says "go check
    this", not "this source is now unreliable", so it must not make the memory easier to override.
    """
    return max(m.confidence, m.source_reliability)


def refines(old: str, new: str) -> bool:
    """True when `new` is a more specific version of `old` (python 3.12 -> python 3.12.4)."""
    if old == new:
        return False
    if new.startswith(old) and len(new) > len(old) and new[len(old)] in " .,-(/":
        return True
    old_t, new_t = set(re.findall(r"\w+", old)), set(re.findall(r"\w+", new))
    return bool(old_t) and old_t < new_t


def _contradicts_known_past(fact: Fact, related: list[Memory], reliability: float):
    """A claim about an earlier period is only harmless history if nothing more trusted already
    says what was true back then. Returns the memory it contradicts, or None."""
    t = fact.valid_from
    if not t:
        return None
    for m in related:
        covers = m.context == fact.context and m.valid_from and m.valid_from <= t and (not m.valid_to or t < m.valid_to)
        if covers and m.value != fact.value and not m.negated and reliability < trust_of(m) - REJECT_MARGIN:
            return m
    return None


def _reject_past(fact: Fact, m: Memory, reliability: float):
    return Decision.REJECT, [m.id], (
        f"Claims '{fact.value}' for {fact.valid_from}, but '{m.value}' (confidence {trust_of(m):.2f}) is already "
        f"known for that time and this source is much less reliable ({reliability:.2f}). Kept for audit, not used for answers.")


def rule_decide(fact: Fact, related: list[Memory], reliability: float) -> tuple[Decision, list[str], str]:
    """related = non-rejected memories with the same (subject, attribute)."""
    multi = bool(fact.multi_valued)
    active = [m for m in related if m.is_active]
    historical = [m for m in related if m.status == Status.HISTORICAL]
    t = fact.valid_from

    # 1. exact duplicate of something already believed -> reinforce
    for m in active:
        if m.value == fact.value and m.context == fact.context and m.negated == fact.negated:
            return Decision.REINFORCE, [m.id], (
                f"Same fact already in memory (from {', '.join(m.sources)}); "
                f"adding '{fact.text[:40]}' as extra provenance and raising confidence.")

    same_ctx = [m for m in active if m.context == fact.context]
    other_ctx = [m for m in active if m.context != fact.context]

    if not same_ctx:
        # older info about a period we already know ended -> historical backfill
        older = [m for m in historical if m.context == fact.context and t and m.valid_from and t < m.valid_from]
        if older and not multi:
            known = _contradicts_known_past(fact, related, reliability)
            if known:
                return _reject_past(fact, known, reliability)
            return Decision.COEXIST, [min(older, key=lambda m: m.valid_from).id], (
                f"Describes an earlier period ({t}); stored as historical, no conflict with later facts.")
        if other_ctx:
            ctxs = ", ".join(sorted({m.context for m in other_ctx}))
            return Decision.COEXIST, [m.id for m in other_ctx], (
                f"Different context: this is about '{fact.context}', existing memory is about '{ctxs}'. Both stay valid.")
        if historical and fact.negated:
            return Decision.NEW, [], "Negation of a value that is already historical; recorded."
        return Decision.NEW, [], "No existing memory about this subject and attribute."

    # 2. multi-valued attributes hold several values at once
    if multi:
        if fact.negated:
            hits = [m for m in same_ctx if m.value == fact.value and not m.negated]
            if hits:
                strongest = max(hits, key=trust_of)
                if reliability < trust_of(strongest) - REJECT_MARGIN:
                    return Decision.REJECT, [m.id for m in hits], (
                        f"Says '{fact.value}' is no longer true, but it is held with confidence "
                        f"{trust_of(strongest):.2f} and this source is much less reliable ({reliability:.2f}). "
                        f"Kept for audit, not used for answers.")
                return Decision.REPLACE, [m.id for m in hits], (
                    f"'{fact.value}' is explicitly no longer true; closing its validity window.")
            return Decision.NEW, [], "Negation with nothing matching to close; recorded."
        return Decision.COEXIST, [m.id for m in same_ctx], (
            f"'{fact.attribute}' can hold several values at once; '{fact.value}' is added alongside "
            f"{', '.join(repr(m.value) for m in same_ctx)}.")

    # 3. single-valued conflict in the same context
    cur = max(same_ctx, key=lambda m: m.valid_from or "")
    if t and cur.valid_from and t < cur.valid_from:
        known = _contradicts_known_past(fact, related, reliability)
        if known:
            return _reject_past(fact, known, reliability)
        return Decision.COEXIST, [cur.id], (
            f"Describes an earlier period ({t}) than the current value (since {cur.valid_from}); "
            f"stored as historical instead of overwriting.")

    restates_old = any(h.value == fact.value and h.context == fact.context for h in historical)
    cur_trust = trust_of(cur)
    if restates_old and reliability <= cur_trust:
        return Decision.REJECT, [cur.id], (
            f"Restates an outdated value ('{fact.value}') that was already superseded by "
            f"'{cur.value}'; source is not more reliable ({reliability:.2f} ≤ {cur_trust:.2f}).")

    if reliability < cur_trust - REJECT_MARGIN:
        return Decision.REJECT, [cur.id], (
            f"Contradicts '{cur.value}' (confidence {cur_trust:.2f}) but the source is much less "
            f"reliable ({reliability:.2f}). Kept for audit, not used for answers.")

    if fact.negated:
        if cur.value == fact.value:
            return Decision.REPLACE, [cur.id], f"'{fact.value}' is explicitly no longer true."
        return Decision.NEW, [], "Negation of a value that is not current; recorded."

    if refines(cur.value, fact.value):
        return Decision.MODIFY, [cur.id], (
            f"'{fact.value}' is a more specific version of '{cur.value}'; refining rather than contradicting.")

    return Decision.REPLACE, [cur.id], (
        f"Newer information: '{cur.value}' → '{fact.value}'. Old value becomes historically valid "
        f"until {t or 'now'}; new value is current.")


DECIDE_PROMPT = """You are the contradiction engine of a long-term AI memory.

NEW FACT
  subject: {subject}
  attribute: {attribute} ({cardinality})
  value: {value}{neg}
  context: {context}
  valid_from: {valid_from}
  source reliability: {rel:.2f}
  original text: "{text}"

EXISTING MEMORIES with the same subject+attribute:
{existing}

Choose exactly one decision:
- NEW: nothing related exists.
- REINFORCE: same fact (same value and context) already exists; target = that memory.
- REPLACE: new value supersedes an active memory over time (old becomes historical). Also use for an explicit "no longer".
- MODIFY: new value is a refinement / more specific version of an active memory.
- COEXIST: both can be true — different context, multi-valued attribute, or the new fact describes an EARLIER period than the existing one (it will be stored as historical).
- REJECT: the new fact is less trustworthy than what we know (much lower reliability, or restating a value already superseded) — it is kept for audit only.

Trust check (already computed, do not recompute): {trust}
Return JSON: {{"decision": "...", "target_ids": ["ids of the existing memories involved"], "reason": "one sentence"}}"""


def _trust_note(fact: Fact, related: list[Memory], reliability: float) -> str:
    active = [m for m in related if m.is_active and m.context == fact.context]
    if not active:
        return "nothing active in this context to compare against."
    top = trust_of(max(active, key=lambda m: m.valid_from or ""))
    gap = top - reliability
    if gap > REJECT_MARGIN:
        return (f"new source {reliability:.2f} is {gap:.2f} below the existing confidence {top:.2f}, more than "
                f"the {REJECT_MARGIN} margin, so REJECT for low trust is appropriate.")
    return (f"new source {reliability:.2f} vs existing confidence {top:.2f}: within the {REJECT_MARGIN} margin, "
            f"so do NOT reject for low trust.")


def llm_decide(llm, fact: Fact, related: list[Memory], reliability: float) -> Optional[tuple[Decision, list[str], str]]:
    if not related:
        return None  # nothing to judge; rules are exact here
    existing = "\n".join(json.dumps({
        "id": m.id, "value": m.value, "negated": m.negated, "context": m.context, "status": m.status.value,
        "valid_from": m.valid_from, "valid_to": m.valid_to, "confidence": round(m.confidence, 2),
        "sources": m.sources}) for m in related)
    data = llm.json_call(DECIDE_PROMPT.format(
        subject=fact.subject, attribute=fact.attribute,
        cardinality="multi-valued" if fact.multi_valued else "single-valued",
        value=fact.value, neg=" (NEGATED: no longer true)" if fact.negated else "",
        context=fact.context, valid_from=fact.valid_from, rel=reliability,
        text=fact.text.replace('"', "'"), existing=existing, trust=_trust_note(fact, related, reliability)))
    if not isinstance(data, dict):
        return None
    try:
        decision = Decision(str(data["decision"]).upper())
    except (KeyError, ValueError):
        return None
    if decision == Decision.DELETE:
        return None   # only the user can delete
    ids = {m.id for m in related}
    targets = [i for i in data.get("target_ids", []) if i in ids]
    if decision in (Decision.REINFORCE, Decision.REPLACE, Decision.MODIFY, Decision.REJECT) and not targets:
        return None  # decision needs a target; don't trust it
    if decision == Decision.REINFORCE and len(targets) != 1:
        targets = targets[:1]
    return decision, targets, str(data.get("reason", "")).strip() or "Decided by the LLM."
