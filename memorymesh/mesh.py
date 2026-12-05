"""MemoryMesh: the memory graph, temporal reasoning, provenance and retrieval."""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Optional

import networkx as nx
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .engine import llm_decide, rule_decide
from .extractor import explain_unparsed, llm_extract, parse_date, refine_attribute, rule_extract
from .llm import GeminiLLM, OpenAICompatLLM

LLM = GeminiLLM | OpenAICompatLLM
from .models import (GLOBAL_CONTEXT, MULTI_VALUED_ATTRIBUTES, Decision, DecisionRecord, Fact, Memory, Status, today_iso)

# Provenance: how much we trust each kind of source by default (editable in the UI).
DEFAULT_SOURCES = {
    "official changelog": 0.95,
    "monitoring system": 0.90,
    "team lead": 0.85,
    "engineer (slack)": 0.75,
    "user": 0.70,
    "meeting notes": 0.65,
    "forum post (unverified)": 0.35,
    "rumor": 0.30,
}
UNKNOWN_SOURCE_RELIABILITY = 0.60
DEPENDENT_CONFIDENCE_PENALTY = 0.6


# Words people use when asking about an attribute (helps "where does X live?" find `location`).
ATTRIBUTE_SYNONYMS = {
    "location": "where live located based city place",
    "lead": "who leads head manager owner charge",
    "manager": "who manages manager boss",
    "owner": "who owns owner",
    "os": "operating system os run",
    "python_version": "python version",
    "database": "database db",
    "uses": "use tool stack",
    "employer": "work works company job employer",
    "diet": "diet eat food",
    "budget": "budget cost money",
}


def pretty(x) -> str:
    """Display form: first letter capital, single-letter words (the 'A' in Server A) upper-case."""
    words = str(x).replace("_", " ").split(" ")
    words = [w.upper() if len(w) == 1 and w.isalpha() else w for w in words]
    out = " ".join(words)
    return out[:1].upper() + out[1:]


def _tokens(text: str) -> list[str]:
    out = []
    for t in re.findall(r"[a-z0-9][a-z0-9.\-]*", text.lower()):
        t = t.strip(".-")
        if len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
            t = t[:-1]  # crude stemming: leads -> lead, lives -> live
        if t:
            out.append(t)
    return out


# Question filler and generic verbs. "uses"/"runs" appear in nearly every memory sentence, so
# matching on them lets an unrelated fact ("Server A uses Kafka") outrank the attribute the
# question is actually about ("python version").
QUERY_FILLER = {"use", "run", "do", "doe", "did", "what", "which", "is", "are", "the", "in",
                "of", "an", "a", "currently", "now"}


def _attribute_terms(attribute: str) -> set[str]:
    """Words that name an attribute (its own name plus synonyms), minus generic verbs."""
    base = attribute[len("requires_"):] if attribute.startswith("requires_") else attribute
    words = f"{attribute.replace('_', ' ')} {ATTRIBUTE_SYNONYMS.get(base, '')}"
    terms = {t for t in _tokens(words) if t not in QUERY_FILLER and t not in {"who", "where"}}
    if base == "uses":
        terms.add("use")   # "what does X use?" is genuinely asking about the `uses` attribute
    return terms


def memory_document(subject: str, attribute: str, value: str, text: str) -> str:
    base = attribute[len("requires_"):] if attribute.startswith("requires_") else attribute
    return f"{subject} {attribute.replace('_', ' ')} {ATTRIBUTE_SYNONYMS.get(base, '')} {value} {text}"


def text_similarity(query: str, docs: list[str]):
    vec = TfidfVectorizer(tokenizer=_tokens, token_pattern=None, ngram_range=(1, 2)).fit(docs + [query])
    return cosine_similarity(vec.transform([query]), vec.transform(docs))[0]


# ------------------------------------------------------------ dependency matching
# LLMs name requirements in many ways ("requires", "required_python_version", "dependency", value
# "3.10" vs "python 3.10"), so dependencies are matched on meaning, not exact strings.
REQ_ATTR_RE = re.compile(r"^(?:requires?|required|requirement|needs?|depends?(?:_on)?|dependency|"
                         r"compatible(?:_with)?|min(?:imum)?)(?:_|$)")
REQ_VERBS = r"(?:requires?|needs?|depends on|is only compatible with|only works with|is compatible with)"
GENERIC_ATTR_WORDS = {"version", "name", "type", "value", "required", "requires", "min", "minimum"}


def is_requirement(m: Memory) -> bool:
    """True for facts like 'billing-service requires Python 3.10', however the attribute was named."""
    if REQ_ATTR_RE.match(m.attribute) or "require" in m.attribute or "depend" in m.attribute:
        return True
    # attribute named like a plain property, but the sentence says the subject *requires* it
    pattern = rf"{re.escape(m.subject)}\W+(?:\w+\W+){{0,3}}?{REQ_VERBS}\b"
    return bool(re.search(pattern, m.text.lower()))


def _base_attribute(attr: str) -> str:
    return REQ_ATTR_RE.sub("", attr).strip("_")


def _same_value(a: str, b: str) -> bool:
    """'python 3.10' == 'python 3.10' == '3.10' (one may omit the product name)."""
    a, b = a.strip().lower(), b.strip().lower()
    return a == b or a.endswith(" " + b) or b.endswith(" " + a)


def satisfies(provider: Memory, requirement: Memory) -> bool:
    """Does `provider` (e.g. Server A's python_version) fulfil `requirement`?"""
    if provider.subject == requirement.subject or is_requirement(provider):
        return False
    if not _same_value(provider.value, requirement.value):
        return False
    words = set(_base_attribute(requirement.attribute).split("_")) - GENERIC_ATTR_WORDS - {""}
    return not words or bool(words & set(provider.attribute.split("_")))


def _squash(x: str) -> str:
    return re.sub(r"[^a-z0-9]", "", x.lower())


def combine_confidence(a: float, b: float) -> float:
    """Two independent sources agreeing: P(both wrong) = (1-a)(1-b)."""
    return round(min(0.99, 1 - (1 - a) * (1 - b)), 3)


class MemoryMesh:
    def __init__(self, llm: Optional[LLM] = None, sources: Optional[dict] = None):
        self.memories: dict[str, Memory] = {}
        self.log: list[DecisionRecord] = []
        self.unparsed: list[dict] = []   # inputs that yielded no fact; never silently dropped
        self.sources = dict(sources or DEFAULT_SOURCES)
        self.llm = llm

    # ------------------------------------------------------------ provenance
    def reliability(self, source: str) -> float:
        return self.sources.get(source.lower(), UNKNOWN_SOURCE_RELIABILITY)

    @property
    def use_llm(self) -> bool:
        return bool(self.llm and self.llm.available)

    # ------------------------------------------------------------ ingestion
    def ingest(self, text: str, source: str = "user", observed_at: Optional[str] = None,
               context: Optional[str] = None) -> list[DecisionRecord]:
        """Extract facts from text and integrate each one. Returns the decisions made."""
        facts, engine = None, "rules"
        if self.use_llm:
            facts = llm_extract(self.llm, text, self.subjects(), self.attributes(), said_on=observed_at)
            engine = "llm" if facts is not None else "rules"
        if facts is None:
            facts = rule_extract(text, reference=observed_at)
        if not facts:
            self.unparsed.append({"text": text, "source": source, "observed_at": observed_at,
                                  "reason": explain_unparsed(text)})
        records = []
        for f in facts:
            if context and f.context == GLOBAL_CONTEXT:
                f.context = context
            records.append(self.ingest_fact(f, source, observed_at, extraction_engine=engine))
        return records

    def ingest_fact(self, fact: Fact, source: str = "user", observed_at: Optional[str] = None,
                    extraction_engine: str = "rules") -> DecisionRecord:
        fact.subject = self._canonical_subject(fact.subject)
        refined = refine_attribute(fact.attribute, fact.value)   # also covers facts that bypass the extractor
        if refined != fact.attribute:
            fact.attribute, fact.multi_valued = refined, refined in MULTI_VALUED_ATTRIBUTES
        fact.attribute = self._canonical_attribute(fact)
        fact.valid_from = fact.valid_from or observed_at or today_iso()
        if observed_at and fact.valid_from > observed_at:
            # a fact can't have started after the message that reported it ("this week" said in March
            # must not be read as this week in December)
            fact.valid_from = observed_at
        rel = self.reliability(source)
        related = [m for m in self.memories.values()
                   if m.key == (fact.subject, fact.attribute) and m.status != Status.REJECTED]

        rule_result = rule_decide(fact, related, rel)
        decision, targets, reason, engine = *rule_result, "rules"
        if self.use_llm:
            llm_result = llm_decide(self.llm, fact, related, rel)
            if llm_result and (llm_result[0] == Decision.REJECT) != (rule_result[0] == Decision.REJECT):
                # Trust is arithmetic (source reliability vs existing confidence), and LLMs get arithmetic
                # wrong. Whether to reject is therefore always the rule engine's call.
                engine = "llm+rules"
                reason += (f" (The LLM suggested {llm_result[0].value}, but whether to trust a source "
                           f"is decided by the reliability numbers.)")
            elif llm_result:
                decision, targets, reason = llm_result
                if decision == Decision.REJECT:
                    targets = rule_result[1] or targets   # what it contradicts is decided by the rules
                engine = "llm"
                if decision != rule_result[0]:
                    reason += f" (rule engine suggested {rule_result[0].value})"
        if extraction_engine == "llm" and engine == "rules":
            engine = "llm+rules"
        return self._apply(fact, source, rel, decision, targets, reason, engine)

    def _apply(self, fact: Fact, source: str, rel: float, decision: Decision,
               targets: list[str], reason: str, engine: str) -> DecisionRecord:
        tmems = [self.memories[i] for i in targets if i in self.memories]
        flagged: list[str] = []
        label = f"{fact.subject} · {fact.attribute} = {'NOT ' if fact.negated else ''}{fact.value}"

        if decision == Decision.REINFORCE and tmems:
            m = tmems[0]
            if source not in m.sources:
                m.sources.append(source)
            m.confidence = combine_confidence(m.confidence, rel)
            if m.status == Status.NEEDS_REVIEW:
                m.status = Status.CURRENT  # re-confirmed after its dependency changed
            rec = DecisionRecord(decision, reason, m.id, label, source, [m.id], [], engine)
            self.log.append(rec)
            return rec

        new = Memory(subject=fact.subject, attribute=fact.attribute, value=fact.value, text=fact.text,
                     source=source, source_reliability=rel, confidence=rel, valid_from=fact.valid_from,
                     context=fact.context, negated=fact.negated, multi_valued=bool(fact.multi_valued),
                     sources=[source])

        if decision in (Decision.REPLACE, Decision.MODIFY):
            for m in tmems:
                m.status = Status.HISTORICAL
                if not m.valid_to or m.valid_to > new.valid_from:
                    m.valid_to = new.valid_from
                m.superseded_by = new.id
                flagged += self._flag_dependents(m)
            (new.refines if decision == Decision.MODIFY else new.supersedes).extend(m.id for m in tmems)

        elif decision == Decision.COEXIST:
            # Same context + single-valued + earlier date => this is historical backfill.
            is_backfill = any(m.context == new.context and not new.multi_valued
                              and m.valid_from and new.valid_from < m.valid_from for m in tmems)
            if is_backfill:
                # valid until the next known value in the timeline
                nxt = [m.valid_from for m in self.memories.values()
                       if m.key == new.key and m.context == new.context and m.status != Status.REJECTED
                       and m.valid_from and m.valid_from > new.valid_from]
                new.status = Status.HISTORICAL
                new.valid_to = min(nxt)

        elif decision == Decision.REJECT:
            new.status = Status.REJECTED
            new.contradicts = [m.id for m in tmems]
            for m in tmems:
                m.contradicts.append(new.id)

        self.memories[new.id] = new
        self._link_dependencies(new, fact)
        rec = DecisionRecord(decision, reason, new.id, label, source, [m.id for m in tmems], flagged, engine)
        self.log.append(rec)
        return rec

    # ------------------------------------------------------------ dependencies
    def _link_dependencies(self, new: Memory, fact: Fact) -> None:
        if new.status == Status.REJECTED:
            return
        # requirement -> the fact that currently satisfies it
        if is_requirement(new):
            for m in self.memories.values():
                if m.id != new.id and m.is_active and satisfies(m, new) and m.id not in new.depends_on:
                    new.depends_on.append(m.id)
        # new fact satisfies a requirement stated earlier ("needs Python 3.10" came before "Server A uses 3.10")
        else:
            for d in self.memories.values():
                if d.id != new.id and d.is_active and is_requirement(d) and satisfies(new, d) \
                        and new.id not in d.depends_on:
                    d.depends_on.append(new.id)
        if fact.depends_on_hint:
            hint = set(re.findall(r"\w+", fact.depends_on_hint.lower()))
            best, best_score = None, 0.0
            for m in self.memories.values():
                if m.id == new.id or not m.is_active:
                    continue
                toks = set(re.findall(r"\w+", f"{m.subject} {m.attribute.replace('_', ' ')} {m.value}"))
                score = len(hint & toks) / max(1, len(hint))
                if score > best_score:
                    best, best_score = m, score
            if best and best_score >= 0.5 and best.id not in new.depends_on:
                new.depends_on.append(best.id)

    def _flag_dependents(self, changed: Memory) -> list[str]:
        flagged = []
        for d in self.memories.values():
            if d.status != Status.CURRENT or d.id == changed.id:
                continue
            if changed.id not in d.depends_on and is_requirement(d) and satisfies(changed, d):
                d.depends_on.append(changed.id)   # link it now, even if naming differed at ingest time
            if changed.id in d.depends_on:
                d.status = Status.NEEDS_REVIEW
                d.confidence = round(d.confidence * DEPENDENT_CONFIDENCE_PENALTY, 3)
                flagged.append(d.id)
        return flagged

    def delete(self, memory_id: str) -> str:
        """Forget one memory and undo what it did to the others.

        If it had replaced or refined an older fact, that fact becomes current again.
        Links to it (contradictions, dependencies) are removed, and anything that was
        put into 'needs review' only because of it is cleared.
        """
        m = self.memories.pop(memory_id, None)
        if m is None:
            return "Nothing to delete."
        restored = []
        for old_id in m.supersedes + m.refines:
            old = self.memories.get(old_id)
            if old and old.superseded_by == m.id:
                old.status, old.valid_to, old.superseded_by = Status.CURRENT, None, None
                restored.append(old)
                for d in self.memories.values():   # dependents flagged by that change are fine again
                    if old.id in d.depends_on and d.status == Status.NEEDS_REVIEW:
                        self.mark_reviewed(d.id)
        for other in self.memories.values():
            for lst in (other.supersedes, other.refines, other.contradicts, other.depends_on):
                if m.id in lst:
                    lst.remove(m.id)
            if other.superseded_by == m.id:
                other.superseded_by = None
        self.log.append(DecisionRecord(Decision.DELETE, f"Deleted by the user: {m.label()}"
                                       + (f". Restored: {', '.join(r.label() for r in restored)}" if restored else ""),
                                       m.id, f"deleted: {m.label()}", "user", [r.id for r in restored], [], "user"))
        return "Deleted." + (f" Restored: {', '.join(r.label() for r in restored)}." if restored else "")

    def mark_reviewed(self, memory_id: str) -> None:
        m = self.memories[memory_id]
        if m.status == Status.NEEDS_REVIEW:
            m.status = Status.CURRENT
            m.confidence = round(min(0.99, m.confidence / DEPENDENT_CONFIDENCE_PENALTY), 3)

    # ------------------------------------------------------------ vocabulary
    def subjects(self) -> list[str]:
        return sorted({m.subject for m in self.memories.values()})

    def attributes(self) -> list[str]:
        return sorted({m.attribute for m in self.memories.values()})

    def contexts(self) -> list[str]:
        return sorted({m.context for m in self.memories.values()})

    def _canonical_attribute(self, fact: Fact) -> str:
        """Map an attribute onto the name already used for the same property of the same subject.

        An LLM may call the same property `python`, `python_version` or `py_version`. If the new fact
        gets a fresh name it has nothing to be checked against, so it is stored as NEW and a bad claim
        slips past the trust check. Reuse the existing name when it clearly means the same thing.
        """
        known = {m.attribute for m in self.memories.values() if m.subject == fact.subject}
        if fact.attribute in known:
            return fact.attribute
        key = _squash(fact.attribute)
        for a in sorted(known):                       # python-version / python version / pythonversion
            if _squash(a) == key:
                return a
        req = lambda a: bool(REQ_ATTR_RE.match(a)) or "require" in a or "depend" in a
        new_words = set(fact.attribute.split("_")) - GENERIC_ATTR_WORDS - {""}
        for a in sorted(known):
            if req(a) != req(fact.attribute):
                continue                              # never merge a requirement with a plain property
            words = set(a.split("_")) - GENERIC_ATTR_WORDS - {""}
            if words and new_words and (words <= new_words or new_words <= words):
                # same property only if the values are the same kind of thing (python 3.12 vs python 3.10)
                vals = [m.value for m in self.memories.values() if m.subject == fact.subject and m.attribute == a]
                first = lambda v: v.split(" ")[0] if " " in v else ""
                if any(first(v) and first(v) == first(fact.value) for v in vals) or \
                        (not fact.multi_valued and new_words == words):
                    return a
        return fact.attribute

    def _canonical_subject(self, s: str) -> str:
        """Map 'server-a' / 'server a' / 'servera' onto one name."""
        key = _squash(s)
        return next((known for known in self.subjects() if _squash(known) == key), s)

    # ------------------------------------------------------------ temporal views
    def timeline(self, subject: str, attribute: str) -> list[Memory]:
        return sorted([m for m in self.memories.values() if m.key == (subject, attribute)],
                      key=lambda m: (m.valid_from or "", m.recorded_at))

    def state_at(self, when: str, context: Optional[str] = None) -> list[Memory]:
        """Everything believed true at a point in time (optionally for one context)."""
        out = [m for m in self.memories.values() if m.valid_at(when) and not m.negated]
        return self._context_filter(out, context)

    def _context_filter(self, mems: list[Memory], context: Optional[str]) -> list[Memory]:
        if not context or context == GLOBAL_CONTEXT:
            return mems
        mems = [m for m in mems if m.context in (context, GLOBAL_CONTEXT)]
        specific = {m.key for m in mems if m.context == context and not m.multi_valued}
        return [m for m in mems if m.context == context or m.key not in specific]

    # ------------------------------------------------------------ retrieval
    def retrieve(self, query: str, as_of: Optional[str] = None, context: Optional[str] = None,
                 k: int = 5) -> list[tuple[Memory, float]]:
        """Context- and time-aware retrieval.

        Only memories valid at `as_of` (default: today) are candidates, so an outdated
        fact can never be returned as current. Context-specific facts override global
        ones for the same key. Ranking = text similarity x confidence.
        """
        q_date, q_text = parse_date(query)
        when = as_of or q_date or today_iso()
        if not context:
            for c in self.contexts():
                if c != GLOBAL_CONTEXT and re.search(rf"\b{re.escape(c)}\b", query, re.I):
                    context = c
        cands = self._context_filter(
            [m for m in self.memories.values() if m.valid_at(when) and not m.negated], context)
        if not cands:
            return []
        q_tokens = _tokens(q_text)
        content = [t for t in q_tokens if t not in QUERY_FILLER]
        q_clean = " ".join(content) if content else q_text   # keep original if nothing else is left
        sims = text_similarity(q_clean, [memory_document(m.subject, m.attribute, m.value, m.text) for m in cands])
        qset = set(q_tokens)   # unfiltered: filler like 'use' may still name the `uses` attribute
        scored = []
        for m, s in zip(cands, sims):
            if s <= 0:
                continue
            # Attribute match: the question names this memory's attribute (e.g. "python", "version").
            boost = 1.5 if qset & _attribute_terms(m.attribute) else 1.0
            scored.append((m, float(s) * boost * (0.5 + 0.5 * m.confidence)))
        return sorted(scored, key=lambda x: -x[1])[:k]

    def answer(self, query: str, as_of: Optional[str] = None, context: Optional[str] = None) -> dict:
        q_date, _ = parse_date(query)
        when = as_of or q_date or today_iso()
        hits = self.retrieve(query, as_of=when, context=context)
        if not hits:
            return {"answer": "I have no memory that answers this.", "evidence": [], "as_of": when}
        evidence = [self.explain(m) for m, _ in hits]
        text = None
        if self.use_llm:
            facts = "\n".join(f"- {e}" for e in evidence)
            text = self.llm.text_call(
                f"Answer the question using ONLY these memories valid as of {when}. "
                f"Mention confidence and if something changed. If a memory is 'needs review', say so.\n"
                f"Memories:\n{facts}\n\nQuestion: {query}\nAnswer in 1-3 sentences.")
        if not text:
            top = hits[0][0]
            text = f"As of {when}: {pretty(top.subject)} — {top.attribute.replace('_', ' ')} is **{pretty(top.value)}**"
            if top.context != GLOBAL_CONTEXT:
                text += f" (in {top.context})"
            text += f". Confidence {top.confidence:.0%}, from {', '.join(pretty(x) for x in top.sources)}."
            if top.supersedes or top.refines:
                old = self.memories.get((top.supersedes or top.refines)[0])
                if old:
                    text += f" Previously {pretty(old.value)} (until {old.valid_to})."
            if top.status == Status.NEEDS_REVIEW:
                text += " ⚠️ Needs review: something it depends on has changed."
        return {"answer": text, "evidence": evidence, "as_of": when, "memories": [m for m, _ in hits]}

    def explain(self, m: Memory) -> str:
        window = f"valid {m.valid_from} → {m.valid_to or 'now'}"
        ctx = "" if m.context == GLOBAL_CONTEXT else f", context={m.context}"
        return (f"{m.label()} [{m.status.value}, {window}{ctx}, confidence {m.confidence:.2f}, "
                f"sources: {', '.join(m.sources)}]")

    # ------------------------------------------------------------ graph
    def graph(self, include_rejected: bool = True) -> nx.DiGraph:
        g = nx.DiGraph()
        for m in self.memories.values():
            if m.status == Status.REJECTED and not include_rejected:
                continue
            ent = f"entity:{m.subject}"
            g.add_node(ent, kind="entity", label=m.subject)
            g.add_node(m.id, kind="memory", label=m.label(), status=m.status.value, memory=m)
            g.add_edge(ent, m.id, rel=m.attribute)
        for m in self.memories.values():
            if m.id not in g:
                continue
            links = {"supersedes": m.supersedes, "refines": m.refines, "depends_on": m.depends_on,
                     "contradicts": m.contradicts if m.status == Status.REJECTED else []}
            for rel, ids in links.items():
                for o in ids:
                    if o in g:
                        g.add_edge(m.id, o, rel=rel)
        return g

    # ------------------------------------------------------------ persistence
    def to_dict(self) -> dict:
        return {"memories": [m.to_dict() for m in self.memories.values()],
                "log": [r.to_dict() for r in self.log], "sources": self.sources,
                "unparsed": self.unparsed}

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: str | Path, llm: Optional[LLM] = None) -> "MemoryMesh":
        return cls.from_dict(json.loads(Path(path).read_text()), llm=llm)

    @classmethod
    def from_dict(cls, d: dict, llm: Optional[LLM] = None) -> "MemoryMesh":
        mesh = cls(llm=llm, sources=d.get("sources"))
        for md in d["memories"]:
            m = Memory.from_dict(md)
            mesh.memories[m.id] = m
        mesh.log = [DecisionRecord.from_dict(r) for r in d.get("log", [])]
        mesh.unparsed = list(d.get("unparsed", []))
        return mesh

    def stats(self) -> dict:
        return {"memories": len(self.memories),
                "by_status": dict(Counter(m.status.value for m in self.memories.values())),
                "by_decision": dict(Counter(r.decision.value for r in self.log)),
                "unparsed": len(self.unparsed)}
