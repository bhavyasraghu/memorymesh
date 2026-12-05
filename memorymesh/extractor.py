"""Turn free text into structured Facts (subject, attribute, value, context, time).

Two engines:
  * an LLM (Gemini, Groq, OpenAI, ...) - handles arbitrary phrasing and reuses the existing
    vocabulary of subjects/attributes so the same thing gets the same name.
  * Rule-based - regex patterns for common phrasings; works offline.
"""
from __future__ import annotations

import re
from datetime import date, timedelta
from typing import Optional

from .models import GLOBAL_CONTEXT, MULTI_VALUED_ATTRIBUTES, Fact

MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august",
     "september", "october", "november", "december"], start=1)}
MONTHS.update({k[:3]: v for k, v in list(MONTHS.items())})

# value keyword -> (attribute, canonical prefix)
VALUE_ATTRIBUTE_RULES = [
    (r"\bpython\b", "python_version", "python"),
    (r"\bnode(?:\.?js)?\b", "node_version", "node"),
    (r"\bjava\b", "java_version", "java"),
    (r"\b(ubuntu|debian|centos|rhel|alpine|windows server|amazon linux)\b", "os", None),
    (r"\b(postgres(?:ql)?|mysql|mongodb|sqlite|mariadb|dynamodb)\b", "database", None),
    (r"\b(aws|gcp|azure|google cloud|on-prem(?:ise)?)\b", "cloud_provider", None),
    (r"\b(redis|kafka|rabbitmq|nginx|docker|kubernetes|elasticsearch|celery)\b", "uses", None),
]

CONTEXT_WORDS = {
    "staging": "staging", "production": "production", "prod": "production",
    "dev": "development", "development": "development", "test": "testing",
    "testing": "testing", "qa": "testing",
}
CONTEXT_RE = re.compile(
    r",?\s*\b(?:in|on|for)\s+(?:the\s+)?(?P<ctx>staging|production|prod|dev|development|test|testing|qa)\b"
    r"(?:\s+(?:environment|env|cluster))?\s*,?", re.I)

ROLE_VERBS = {"leads": "lead", "heads": "lead", "manages": "manager", "owns": "owner"}


# ----------------------------------------------------------------- helpers
def normalize(s: str) -> str:
    s = s.strip().strip(".,;:!\"'").strip()
    s = re.sub(r"^(the|a|an)\s+", "", s, flags=re.I)
    s = re.sub(r"\s+", " ", s)
    return s.lower()


def normalize_attribute(a: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", a.lower()).strip("_")


def parse_date(text: str) -> tuple[Optional[str], str]:
    """Find a date in text. Returns (iso_date or None, text with the date phrase removed)."""
    prep = r"(?:(?:since|as of|on|in|from|starting|effective|during|back in)\s+)?"
    patterns = [
        (prep + r"(\d{4})-(\d{2})-(\d{2})", lambda m: f"{m[1]}-{m[2]}-{m[3]}"),
        (prep + r"(\d{1,2})\s+([a-z]+)\s+(\d{4})",
         lambda m: _ymd(m[3], MONTHS.get(m[2].lower()[:3]), int(m[1]))),
        (prep + r"([a-z]+)\s+(\d{1,2}),?\s+(\d{4})",
         lambda m: _ymd(m[3], MONTHS.get(m[1].lower()[:3]), int(m[2]))),
        (prep + r"([a-z]+)\s+(\d{4})", lambda m: _ymd(m[2], MONTHS.get(m[1].lower()[:3]), 1)),
        (r"(?:(?:since|as of|in|from|during|back in)\s+)(\d{4})\b", lambda m: _ymd(m[1], 1, 1)),
    ]
    for pat, conv in patterns:
        m = re.search(pat, text, re.I)
        if m:
            iso = conv(m)
            if iso:
                cleaned = (text[:m.start()] + text[m.end():])
                cleaned = re.sub(r"^\s*,\s*|\s*,\s*$", "", cleaned)
                cleaned = re.sub(r"\s+,", ",", cleaned)
                return iso, re.sub(r"\s+", " ", cleaned).strip()
    return None, text


def _ymd(y, mth, d) -> Optional[str]:
    try:
        return date(int(y), int(mth), int(d)).isoformat() if mth else None
    except (TypeError, ValueError):
        return None


def infer_attribute(value: str, default: str) -> tuple[str, str]:
    for pat, attr, _ in VALUE_ATTRIBUTE_RULES:
        if re.search(pat, value, re.I):
            return attr, value
    return default, value


# Attributes an LLM falls back on when it doesn't pick a specific one.
GENERIC_ATTRIBUTES = {"uses", "uses_tool", "state", "tool", "tools", "technology", "tech", "stack", "runs",
                      "running", "version", "software", "dependency", "service"}


def refine_attribute(attribute: str, value: str) -> str:
    """'uses = python 2.7' is a Python version, not one more tool in a list.

    If the LLM filed a value under a generic attribute but the value names a known kind of thing
    (python, node, an OS, a database ...), use the specific attribute. Single-valued attributes are
    where conflicts get detected, so this is what lets a bad claim be compared and rejected.
    """
    if attribute not in GENERIC_ATTRIBUTES:
        return attribute
    for pat, attr, _ in VALUE_ATTRIBUTE_RULES:
        if attr != "uses" and re.search(pat, value, re.I):
            return attr
    return attribute


def _canonical_prefix_for(text: str) -> Optional[tuple[str, str]]:
    for pat, attr, prefix in VALUE_ATTRIBUTE_RULES:
        if prefix and re.search(pat, text, re.I):
            return attr, prefix
    return None



# ----------------------------------------------------------------- free-form helpers
UNIT_DAYS = {"day": 1, "week": 7, "month": 30, "year": 365}
NUMBER_WORDS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6}
RELATIVE_DATE_PATTERNS = [
    (r"\b(?:since\s+)?(\d+|a|an|one|two|three|four|five|six)\s+(day|week|month|year)s?\s+ago\b",
     lambda m: int(NUMBER_WORDS.get(m[1].lower(), m[1])) * UNIT_DAYS[m[2].lower()]),
    (r"\b(?:since\s+)?last\s+(week|month|year)\b", lambda m: UNIT_DAYS[m[1].lower()]),
    (r"\b(?:since\s+)?yesterday\b", lambda m: 1),
    (r"\b(?:since\s+)?today\b", lambda m: 0),
]


def parse_relative_date(text: str, reference: Optional[str]) -> tuple[Optional[str], str]:
    """\"last week\", \"3 days ago\", \"yesterday\" -> a date, relative to when the text was observed."""
    try:
        ref = date.fromisoformat(reference) if reference else date.today()
    except ValueError:
        ref = date.today()
    for pat, days in RELATIVE_DATE_PATTERNS:
        m = re.search(pat, text, re.I)
        if m:
            cleaned = re.sub(r"\s+", " ", (text[:m.start()] + text[m.end():])).strip(" ,")
            return (ref - timedelta(days=days(m))).isoformat(), cleaned
    return None, text


# Conversational filler that carries no fact: "btw we just finally moved ..."
LEADING_FILLER_RE = re.compile(
    r"^(?:so|btw|fyi|ok|okay|hey|hi|well|also|and|just a heads[- ]up|heads[- ]up|looks like|apparently|"
    r"i heard(?: that)?|i think|i believe|turns out(?: that)?|note that|reminder|for the record)\b[,:]?\s+", re.I)
ADVERB_RE = re.compile(r"\b(?:finally|just|recently|also|already|successfully|officially|now|currently|"
                       r"actually|again|too|additionally)\s+", re.I)

# Words that don't name anything: a memory about \"the box\" can't be matched to a real subject.
VAGUE_SUBJECTS = {"it", "this", "that", "they", "them", "box", "server", "machine", "service", "system",
                  "app", "host", "node", "thing", "one", "we", "i", "he", "she"}
BARE_VERSION_RE = re.compile(r"^v?\d+(?:\.\d+)*$")
PRONOUN_START_RE = re.compile(r"^(?:it|this|that|they)\s+", re.I)


def is_vague_subject(subject: str) -> bool:
    return normalize(subject) in VAGUE_SUBJECTS


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z])|;\s+|\n+", text.strip())
    return [p.strip() for p in parts if p and p.strip()]


def explain_unparsed(text: str) -> str:
    """Plain-language reason a text produced no fact, with a way forward."""
    if re.search(r"\b(?:the|that|this) (?:box|server|machine|service|system|app|host|node)\b", text, re.I):
        why = "it refers to something unnamed (like \"the box\")"
    elif re.search(r"\b(?:it|they|this|that)\b", text, re.I):
        why = "it uses a pronoun that can't be tied to a named subject"
    elif re.search(r"\bto v?\d+(?:\.\d+)*\b", text, re.I):
        why = "it gives a version number without saying which product it belongs to"
    else:
        why = "no supported sentence pattern matched"
    return (f"Not stored: {why}. Name the subject and value (e.g. \"Server A migrated to Python 3.12\"), "
            f"or switch to LLM key for free-form phrasing.")


# ----------------------------------------------------------------- rule engine
def rule_extract(text: str, reference: Optional[str] = None) -> list[Fact]:
    """Offline extraction. Handles several sentences per text, simple pronouns (\"It also uses Redis\"),
    filler (\"we finally moved ...\") and relative dates (\"last week\", resolved against `reference`)."""
    facts: list[Fact] = []
    last_subject: Optional[str] = None
    for sentence in split_sentences(text):
        if last_subject and PRONOUN_START_RE.match(sentence):
            sentence = PRONOUN_START_RE.sub(last_subject + " ", sentence, count=1)
        found = _rule_extract_one(sentence, reference)
        if found:
            last_subject = found[-1].subject
        facts.extend(found)
    return facts


def _rule_extract_one(text: str, reference: Optional[str] = None) -> list[Fact]:
    original = text.strip()
    t = re.sub(r"^(update|note|fyi|correction|news)\s*[:\-]\s*", "", original, flags=re.I)
    while LEADING_FILLER_RE.match(t):
        t = LEADING_FILLER_RE.sub("", t, count=1)
    valid_from, t = parse_date(t)
    if valid_from is None:
        valid_from, t = parse_relative_date(t, reference)

    context = GLOBAL_CONTEXT
    m = CONTEXT_RE.search(t)
    if m:
        context = CONTEXT_WORDS[m.group("ctx").lower()]
        t = (t[:m.start()] + " " + t[m.end():]).strip()
    t = ADVERB_RE.sub("", t)
    t = re.sub(r"\s+", " ", t).strip().rstrip(".!")
    t = re.sub(r"^,\s*", "", t)

    facts: list[Fact] = []

    def add(subject, attribute, value, negated=False, multi=None):
        subject, value = normalize(subject), normalize(value)
        attribute = normalize_attribute(attribute)
        if not subject or not value or is_vague_subject(subject):
            return
        if multi is None:
            multi = attribute in MULTI_VALUED_ATTRIBUTES
        facts.append(Fact(subject=subject, attribute=attribute, value=value, text=original,
                          context=context, valid_from=valid_from, negated=negated,
                          multi_valued=multi))

    # 1. negation: "X no longer uses Y"
    m = re.match(r"^(?P<s>.+?) (?:no longer|stopped|doesn't|does not|has stopped) "
                 r"(?:uses?|using|runs?|running|leads?|leading) (?P<v>.+)$", t, re.I)
    if m:
        attr, val = infer_attribute(m["v"], "uses")
        add(m["s"], attr, val, negated=True)
        return facts

    # 2. requirement: "billing-service requires Python 3.10"
    m = re.match(r"^(?P<s>.+?) (?:requires|needs|depends on|is only compatible with|only works with) (?P<v>.+)$", t, re.I)
    if m:
        attr, val = infer_attribute(m["v"], "dependency")
        add(m["s"], "requires_" + attr if attr != "dependency" else attr, val,
            multi=(attr in MULTI_VALUED_ATTRIBUTES or attr == "dependency"))
        return facts

    # 3a. team action: "we (finally) moved Server B off Postgres to MySQL"
    m = re.match(r"^(?:we|they|i|the team|our team|ops|devops)\s+(?:have |had |'ve )?"
                 r"(?P<verb>migrated|upgraded|downgraded|moved|switched|changed|updated|relocated|rolled back)\s+"
                 r"(?P<s>.+?)(?:\s+(?:from|off|away from)\s+(?P<old>.+?))?\s+to\s+(?P<v>.+)$", t, re.I)
    # 3. migration: "X migrated (from A) to B"
    if not m:
        m = re.match(r"^(?P<s>.+?) (?:has |have |was |got )?(?P<verb>migrated|upgraded|downgraded|moved|switched|"
                     r"changed|updated|relocated|rolled back)(?: (?:from|off|away from) (?P<old>.+?))? to (?P<v>.+)$", t, re.I)
    if m:
        value = m["v"]
        if not _canonical_prefix_for(value) and m["old"]:
            hint = _canonical_prefix_for(m["old"])
            if hint and re.match(r"^v?\d", value.strip()):
                value = f"{hint[1]} {value}"   # "from Python 3.10 to 3.12" -> "python 3.12"
        if BARE_VERSION_RE.match(normalize(value)):
            return facts   # "moved it to 3.12": which product? don't store a guess
        default = "location" if m["verb"].lower() in ("moved", "relocated") else "state"
        attr, val = infer_attribute(value, default)
        add(m["s"], attr, val)
        return facts

    # 4. possessive: "Server A's OS is Ubuntu 24.04"
    m = re.match(r"^(?P<s>.+?)'s (?P<a>[a-z0-9 _\-]+?) (?:is|are|was|became|has become|changed to|=) (?P<v>.+)$", t, re.I)
    if m:
        add(m["s"], m["a"], m["v"])
        return facts

    # 5. "The OS of Server A is Ubuntu"
    m = re.match(r"^(?:the )?(?P<a>[a-z0-9 _\-]+?) of (?P<s>.+?) (?:is|was|are) (?P<v>.+)$", t, re.I)
    if m:
        add(m["s"], m["a"], m["v"])
        return facts

    # 6. roles: "Priya leads the payments team" / "payments team is led by Priya"
    m = re.match(r"^(?P<v>.+?) (?:leads|heads|manages|owns|took over) (?P<s>.+)$", t, re.I)
    if m and not re.search(r"\b(uses|runs)\b", t, re.I):
        verb = re.search(r"(leads|heads|manages|owns|took over)", t, re.I).group(1).lower()
        add(m["s"], ROLE_VERBS.get(verb, "lead"), m["v"])
        return facts
    m = re.match(r"^(?P<s>.+?) (?:is|was) (?:led|headed|managed|owned) by (?P<v>.+)$", t, re.I)
    if m:
        add(m["s"], "lead", m["v"])
        return facts

    # 7. location
    m = re.match(r"^(?P<s>.+?) (?:is located in|is based in|lives in|is hosted in|is deployed in|is in) (?P<v>.+)$", t, re.I)
    if m:
        add(m["s"], "location", m["v"])
        return facts

    # 8. usage: "Server A uses Python 3.10" / "runs on Ubuntu"
    m = re.match(r"^(?P<s>.+?) (?:uses|used|is using|was using|runs on|ran on|runs|ran|is running|was running|"
                 r"is on|was on|has|had) (?P<v>.+)$", t, re.I)
    if m:
        attr, val = infer_attribute(m["v"], "uses")
        add(m["s"], attr, val)
        return facts

    # 9. last resort: "X is Y"
    m = re.match(r"^(?P<s>.+?) (?:is|are) (?P<v>.+)$", t, re.I)
    if m:
        add(m["s"], "state", m["v"])
    return facts


# ----------------------------------------------------------------- LLM engine
EXTRACT_PROMPT = """You extract atomic facts for a long-term AI memory system.

Text: "{text}"
Said on: {said_on} (resolve relative dates like "last week" or "this week" against this date)

Known subjects (reuse these exact names when the text refers to the same thing): {subjects}
Known attributes (reuse when they mean the same thing): {attributes}

Return JSON: {{"facts": [ {{
  "subject": "entity the fact is about, lowercase, no articles",
  "attribute": "snake_case property name, e.g. python_version, os, lead, location, uses",
  "value": "the value, lowercase, include the product name (e.g. 'python 3.12' not '3.12')",
  "context": "environment/scope if stated (e.g. staging, production), else 'global'",
  "valid_from": "YYYY-MM-DD if the text states when it became true, else null",
  "negated": true if the text says this is no longer / not true,
  "multi_valued": true if the subject can hold many values for this attribute at once (tools used, skills, members), false for single-valued properties (version, os, owner, location),
  "depends_on": "if this fact relies on another fact (e.g. a requirement), describe that fact briefly, else null"
}} ] }}
For requirements like "X requires Python 3.10" use attribute "requires_python_version".
Put a version of software, an OS, a database or a cloud provider under its own attribute (python_version, node_version, os, database, cloud_provider), never under "uses": "Server A runs Python 2.7" -> attribute python_version, multi_valued false. Use "uses" only for tools in a list (redis, kafka, docker).
Only extract what the text states. Return {{"facts": []}} if there is no fact."""


def llm_extract(llm, text: str, subjects: list[str], attributes: list[str],
                said_on: Optional[str] = None) -> Optional[list[Fact]]:
    data = llm.json_call(EXTRACT_PROMPT.format(
        text=text.replace('"', "'"),
        said_on=said_on or date.today().isoformat(),
        subjects=", ".join(sorted(subjects)[:60]) or "none yet",
        attributes=", ".join(sorted(attributes)[:60]) or "none yet",
    ))
    if not isinstance(data, dict) or not isinstance(data.get("facts"), list):
        return None
    facts = []
    for f in data["facts"]:
        try:
            attr = refine_attribute(normalize_attribute(str(f["attribute"])), normalize(str(f["value"])))
            vf = f.get("valid_from")
            if vf and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(vf)):
                vf = None
            ctx = normalize(str(f.get("context") or GLOBAL_CONTEXT)) or GLOBAL_CONTEXT
            ctx = CONTEXT_WORDS.get(ctx, ctx)
            mv = f.get("multi_valued")
            facts.append(Fact(
                subject=normalize(str(f["subject"])), attribute=attr, value=normalize(str(f["value"])),
                text=text, context=ctx, valid_from=vf, negated=bool(f.get("negated", False)),
                # a refined attribute (python_version, os ...) is single-valued whatever the LLM said
                multi_valued=(attr in MULTI_VALUED_ATTRIBUTES) if attr != normalize_attribute(str(f["attribute"]))
                else (bool(mv) if mv is not None else attr in MULTI_VALUED_ATTRIBUTES),
                depends_on_hint=f.get("depends_on") or None,
            ))
        except (KeyError, TypeError):
            continue
    return [f for f in facts if f.subject and f.value]
