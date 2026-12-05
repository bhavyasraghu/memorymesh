import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from memorymesh.extractor import rule_extract
from memorymesh.mesh import MemoryMesh
from memorymesh.models import Decision, Status


def mesh_with(*steps):
    m = MemoryMesh()
    recs = [m.ingest(t, source=s, observed_at=d)[0] for t, s, d in steps]
    return m, recs


def test_extract_migration_with_bare_version():
    f = rule_extract("Server A migrated from Python 3.10 to 3.12 on 10 March 2025")[0]
    assert (f.subject, f.attribute, f.value, f.valid_from) == ("server a", "python_version", "python 3.12", "2025-03-10")


def test_replace_makes_old_historical_with_closed_window():
    m, recs = mesh_with(("Server A uses Python 3.10", "user", "2024-01-01"),
                        ("Server A migrated to Python 3.12", "official changelog", "2025-03-10"))
    assert recs[1].decision == Decision.REPLACE
    old = m.memories[recs[0].new_memory_id]
    assert old.status == Status.HISTORICAL and old.valid_to == "2025-03-10"
    assert m.answer("What Python version does Server A use?")["memories"][0].value == "python 3.12"
    assert m.answer("What Python version does Server A use?", as_of="2024-06-01")["memories"][0].value == "python 3.10"


def test_unreliable_source_is_rejected_and_never_answered():
    m, recs = mesh_with(("Server A uses Python 3.12", "official changelog", "2025-01-01"),
                        ("Server A runs Python 2.7", "rumor", "2025-02-01"))
    assert recs[1].decision == Decision.REJECT
    assert m.memories[recs[1].new_memory_id].status == Status.REJECTED
    assert all(h.value != "python 2.7" for h, _ in m.retrieve("python server a"))


def test_reinforce_raises_confidence_and_adds_provenance():
    m, recs = mesh_with(("Server A uses Python 3.10", "engineer (slack)", "2024-01-01"),
                        ("Server A runs Python 3.10", "monitoring system", "2024-02-01"))
    mem = m.memories[recs[0].new_memory_id]
    assert recs[1].decision == Decision.REINFORCE
    assert mem.sources == ["engineer (slack)", "monitoring system"] and mem.confidence > 0.9
    assert len(m.memories) == 1


def test_context_coexists_and_overrides_global_in_that_context():
    m, recs = mesh_with(("Server A uses Python 3.12", "team lead", "2025-01-01"),
                        ("In staging, Server A runs Python 3.13", "engineer (slack)", "2025-02-01"))
    assert recs[1].decision == Decision.COEXIST
    assert m.retrieve("Server A python version in staging")[0][0].value == "python 3.13"
    assert m.retrieve("Server A python version")[0][0].value == "python 3.12"


def test_refinement_is_modify():
    _, recs = mesh_with(("Server A uses Python 3.12", "team lead", "2025-01-01"),
                        ("Server A runs Python 3.12.4", "monitoring system", "2025-02-01"))
    assert recs[1].decision == Decision.MODIFY


def test_backfill_older_period_becomes_historical():
    m, recs = mesh_with(("Server A uses Python 3.10", "team lead", "2024-01-15"),
                        ("Back in 2022, Server A used Python 3.8", "engineer (slack)", "2025-05-01"))
    new = m.memories[recs[1].new_memory_id]
    assert recs[1].decision == Decision.COEXIST
    assert new.status == Status.HISTORICAL and new.valid_to == "2024-01-15"
    assert m.memories[recs[0].new_memory_id].status == Status.CURRENT


def test_multi_valued_coexist_and_negation_closes():
    m, recs = mesh_with(("Server A uses Redis", "team lead", "2024-01-01"),
                        ("Server A uses Kafka", "team lead", "2024-02-01"),
                        ("Server A no longer uses Redis", "team lead", "2025-01-01"))
    assert [r.decision for r in recs] == [Decision.NEW, Decision.COEXIST, Decision.REPLACE]
    assert m.memories[recs[0].new_memory_id].status == Status.HISTORICAL
    assert m.memories[recs[1].new_memory_id].status == Status.CURRENT


def test_dependency_flagged_when_dependency_changes():
    m, recs = mesh_with(("Server A uses Python 3.10", "team lead", "2024-01-01"),
                        ("billing-service requires Python 3.10", "team lead", "2024-02-01"),
                        ("Server A migrated to Python 3.12", "official changelog", "2025-01-01"))
    dep = m.memories[recs[1].new_memory_id]
    assert recs[2].flagged_ids == [dep.id] and dep.status == Status.NEEDS_REVIEW
    m.mark_reviewed(dep.id)
    assert dep.status == Status.CURRENT


def test_save_and_load_roundtrip(tmp_path):
    m, _ = mesh_with(("Server A uses Python 3.10", "team lead", "2024-01-01"),
                     ("Server A migrated to Python 3.12", "official changelog", "2025-01-01"))
    p = tmp_path / "mem.json"
    m.save(p)
    m2 = MemoryMesh.load(p)
    assert m2.stats() == m.stats()


class FakeLLM:
    """Stands in for a real LLM to exercise the LLM code path offline."""
    available = True
    api_key = "fake"

    def __init__(self, decision):
        self.decision = decision

    def json_call(self, prompt):
        if "extract atomic facts" in prompt:
            return {"facts": [{"subject": "Server A", "attribute": "python_version", "value": "Python 3.12",
                               "context": "global", "valid_from": "2025-03-10", "negated": False,
                               "multi_valued": False, "depends_on": None}]}
        import re
        ids = re.findall(r'"id": "([0-9a-f]{8})"', prompt)
        return {"decision": self.decision, "target_ids": ids, "reason": "fake model says so"}

    def text_call(self, prompt):
        return None


def test_llm_path_and_guardrail():
    m = MemoryMesh()
    m.ingest("Server A uses Python 3.10", source="team lead", observed_at="2024-01-01")
    m.llm = FakeLLM("REPLACE")
    rec = m.ingest("whatever phrasing", source="official changelog")[0]
    assert rec.decision == Decision.REPLACE and rec.engine == "llm"
    m.llm = FakeLLM("NOT_A_DECISION")  # malformed output -> rules take over
    rec = m.ingest("whatever phrasing", source="official changelog")[0]
    assert rec.engine == "llm+rules" and rec.decision == Decision.REINFORCE


def test_benchmark_all_correct():
    import eval as bench
    r = bench.run()
    assert r["decision_accuracy"] == 1.0
    assert r["qa_accuracy"]["MemoryMesh"] == 1.0


def test_generic_verb_does_not_hijack_retrieval():
    """Regression: 'uses' in the question must not rank 'Server A uses Kafka' above python_version."""
    from memorymesh.scenario import DEMO_STEPS
    mesh = MemoryMesh()
    for text, source, observed, _ in DEMO_STEPS:
        mesh.ingest(text, source=source, observed_at=observed)
    top = mesh.retrieve("What Python version does Server A use?")[0][0]
    assert top.attribute == "python_version" and top.value == "python 3.12.4"


# ---- free-form phrasing / unparsed input -------------------------------------------------
def test_freeform_off_to_migration_replaces_old_value():
    m = MemoryMesh()
    m.ingest("Server B uses Postgres 14.", "engineer (slack)", "2024-01-01")
    m.ingest("we finally moved server b off postgres to mysql", "engineer (slack)", "2025-04-01")
    cur = [x for x in m.memories.values() if x.status.value == "current"]
    old = [x for x in m.memories.values() if x.status.value == "historical"]
    assert [x.value for x in cur] == ["mysql"] and [x.value for x in old] == ["postgres 14"]


def test_relative_dates_and_pronoun_across_sentences():
    m = MemoryMesh()
    m.ingest("btw Server C moved to Python 3.12 last week. It also uses Redis.", "engineer (slack)", "2025-06-15")
    got = {(x.attribute, x.value): x.valid_from for x in m.memories.values() if x.subject == "server c"}
    assert got[("python_version", "python 3.12")] == "2025-06-08"
    assert ("uses", "redis") in got


def test_unparseable_input_is_recorded_not_dropped(tmp_path):
    m = MemoryMesh()
    assert m.ingest("we moved the box to 3.12", "user", "2025-06-16") == []
    assert m.ingest("lol nice weather today", "user", "2025-06-16") == []
    assert len(m.memories) == 0 and len(m.unparsed) == 2
    assert "unnamed" in m.unparsed[0]["reason"]
    m.save(tmp_path / "m.json")
    assert len(MemoryMesh.load(tmp_path / "m.json").unparsed) == 2


# ---- any LLM provider ---------------------------------------------------------------------
def test_detect_provider_from_key_prefix():
    from memorymesh.llm import detect_provider
    assert detect_provider("AIzaSyXXXX") == "gemini"
    assert detect_provider("gsk_abc") == "groq"
    assert detect_provider("sk-or-v1-abc") == "openrouter"
    assert detect_provider("sk-ant-api03-abc") == "anthropic"
    assert detect_provider("sk-proj-abc") == "openai"
    assert detect_provider("  'sk-proj-abc'  ".strip().strip("'")) == "openai"
    assert detect_provider("random") is None


def _fake_openai_server(handler_fn):
    """Start a tiny local server that answers /chat/completions like an OpenAI-compatible API."""
    import json as _json
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            body = _json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            code, payload = handler_fn(body, dict(self.headers))
            data = _json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_port}/v1"


def _reply(text):
    return {"choices": [{"message": {"role": "assistant", "content": text}}]}


def test_openai_compatible_provider_end_to_end():
    from memorymesh.llm import make_llm
    seen = {}

    def handler(body, headers):
        seen["auth"] = headers.get("Authorization")
        prompt = body["messages"][0]["content"]
        if "response_format" in body:       # this server doesn't support JSON mode
            return 400, {"error": {"message": "response_format is not supported"}}
        if "extract atomic facts" in prompt:
            return 200, _reply('Sure! {"facts": [{"subject": "server a", "attribute": "python_version", '
                               '"value": "python 3.12", "context": "global", "valid_from": "2025-03-10", '
                               '"negated": false, "multi_valued": false, "depends_on": null}]}')
        import re as _re
        ids = _re.findall(r'"id": "([0-9a-f]{8})"', prompt)
        return 200, _reply('```json\n{"decision": "REPLACE", "target_ids": %s, "reason": "newer"}\n```'
                           % str(ids).replace("'", '"'))

    srv, base = _fake_openai_server(handler)
    try:
        llm = make_llm("test-key", provider="custom", model="my-model", base_url=base)
        assert llm.available and llm.provider_name == "Custom"
        m = MemoryMesh()
        m.ingest("Server A uses Python 3.10", source="team lead", observed_at="2024-01-01")
        m.llm = llm
        rec = m.ingest("we bumped the interpreter on server a", source="official changelog")[0]
        assert rec.decision == Decision.REPLACE and rec.engine == "llm"
        assert seen["auth"] == "Bearer test-key" and llm.model_in_use == "my-model"
        assert m.retrieve("python version server a")[0][0].value == "python 3.12"
    finally:
        srv.shutdown()


def test_bad_key_falls_back_to_rules():
    from memorymesh.llm import make_llm
    srv, base = _fake_openai_server(lambda b, h: (401, {"error": {"message": "invalid api key"}}))
    try:
        m = MemoryMesh(llm=make_llm("wrong", provider="custom", model="x", base_url=base))
        rec = m.ingest("Server A uses Python 3.10", source="team lead")[0]
        assert rec.decision == Decision.NEW and rec.engine == "rules"
        assert "rejected the key" in m.llm.last_error
    finally:
        srv.shutdown()


# ---- dependencies survive LLM naming variations ---------------------------------------------
class _VariantLLM:
    available = True; api_key = "x"; provider_name = "Fake"; model_in_use = "fake"; last_error = None

    def __init__(self, req_attr, req_value):
        self.req = (req_attr, req_value)

    def json_call(self, prompt):
        if "extract atomic facts" in prompt:
            t = prompt.split('Text: "')[1].split('"')[0]
            if "requires" in t:
                return {"facts": [{"subject": "billing-service", "attribute": self.req[0], "value": self.req[1],
                                   "negated": False, "multi_valued": False, "depends_on": None}]}
            v = "python 3.12" if "3.12" in t else "python 3.10"
            return {"facts": [{"subject": "server a", "attribute": "python_version", "value": v,
                               "negated": False, "multi_valued": False, "depends_on": None}]}
        return {"decision": "???"}   # rule engine decides

    def text_call(self, p):
        return None


import pytest


@pytest.mark.parametrize("attr,value", [("requires_python_version", "python 3.10"), ("requires", "python 3.10"),
                                        ("required_python_version", "3.10"), ("python_version", "python 3.10")])
def test_dependency_flagged_whatever_the_llm_calls_it(attr, value):
    m = MemoryMesh(llm=_VariantLLM(attr, value))
    m.ingest("Server A uses Python 3.10", "team lead", "2024-01-01")
    m.ingest("billing-service requires Python 3.10", "team lead", "2024-02-01")
    rec = m.ingest("Server A migrated to Python 3.12", "official changelog", "2025-01-01")[0]
    assert len(rec.flagged_ids) == 1


def test_requirement_stated_before_the_fact_it_relies_on():
    m, recs = mesh_with(("billing-service requires Python 3.10", "team lead", "2024-01-01"),
                        ("Server A uses Python 3.10", "team lead", "2024-02-01"),
                        ("Server A migrated to Python 3.12", "official changelog", "2025-01-01"))
    assert recs[2].flagged_ids == [recs[0].new_memory_id]


def test_unrelated_requirement_is_not_flagged():
    m, recs = mesh_with(("Server A uses Python 3.10", "team lead", "2024-01-01"),
                        ("billing-service requires Node 18", "team lead", "2024-02-01"),
                        ("Server A migrated to Python 3.12", "official changelog", "2025-01-01"))
    assert recs[2].flagged_ids == []


# ---- trust decisions are never left to LLM arithmetic -----------------------------------------
class _RejectingLLM:
    """Replays the real bug: the LLM rejected a 0.70 source vs 0.85 confidence (gap 0.15 < 0.25)."""
    available = True; api_key = "x"; provider_name = "Fake"; model_in_use = "fake"; last_error = None

    def __init__(self, decision):
        self.decision = decision
        self.prompts = []

    def json_call(self, prompt):
        self.prompts.append(prompt)
        if "extract atomic facts" in prompt:
            return None          # extraction falls back to rules
        import re as _re
        ids = _re.findall(r'"id": "([0-9a-f]{8})"', prompt)
        return {"decision": self.decision, "target_ids": ids, "reason": "llm reason"}

    def text_call(self, p):
        return None


def test_llm_cannot_reject_a_source_within_the_trust_margin():
    m = MemoryMesh()
    m.ingest("Arjun took over the payments team in June 2025.", "team lead", "2025-06-02")   # conf 0.85
    m.llm = _RejectingLLM("REJECT")
    rec = m.ingest("Kavya took over the payments team", "user", "2026-12-04")[0]          # rel 0.70
    assert rec.decision == Decision.REPLACE and rec.engine == "llm+rules"
    assert "within the 0.25 margin" in m.llm.prompts[-1]
    assert m.answer("Who leads the payments team?")["memories"][0].value == "kavya"


def test_llm_cannot_accept_a_much_less_trusted_source():
    m = MemoryMesh()
    m.ingest("Server A uses Python 3.12", "official changelog", "2025-01-01")             # conf 0.95
    m.llm = _RejectingLLM("REPLACE")
    rec = m.ingest("Server A runs Python 2.7", "rumor", "2025-02-01")[0]                   # rel 0.30
    assert rec.decision == Decision.REJECT


# ---- deleting a fact ----------------------------------------------------------------------------
def test_delete_restores_what_it_replaced_and_clears_review():
    m, recs = mesh_with(("Server A uses Python 3.10", "team lead", "2024-01-01"),
                        ("billing-service requires Python 3.10", "team lead", "2024-02-01"),
                        ("Server A runs Python 2.9", "user", "2025-01-01"))      # a mistake: replaces 3.10
    old, dep, wrong = (m.memories[r.new_memory_id] for r in recs)
    assert old.status == Status.HISTORICAL and dep.status == Status.NEEDS_REVIEW
    m.delete(wrong.id)
    assert wrong.id not in m.memories
    assert old.status == Status.CURRENT and old.valid_to is None
    assert dep.status == Status.CURRENT
    assert m.answer("What Python version does Server A use?")["memories"][0].value == "python 3.10"
    assert m.log[-1].decision == Decision.DELETE


def test_delete_removes_links_and_survives_save(tmp_path):
    m, recs = mesh_with(("Server A uses Python 3.12", "official changelog", "2025-01-01"),
                        ("Server A runs Python 2.7", "rumor", "2025-02-01"))     # rejected, linked as contradiction
    rejected = recs[1].new_memory_id
    m.delete(rejected)
    assert all(rejected not in x.contradicts for x in m.memories.values())
    m.save(tmp_path / "m.json")
    assert len(MemoryMesh.load(tmp_path / "m.json").memories) == 1


def test_gemini_busy_model_falls_back_and_clears_error(monkeypatch):
    import memorymesh.llm as L
    monkeypatch.setattr(L.time, "sleep", lambda s: None)

    class R:
        text = '{"ok": true}'

    class Models:
        def generate_content(self, model, contents, config):
            if model == "busy":
                raise Exception("503 UNAVAILABLE. This model is currently experiencing high demand.")
            return R()

    class Client:
        models = Models()

    g = L.GeminiLLM.__new__(L.GeminiLLM)
    g.models, g.model_in_use, g.last_error, g._client = ["busy", "backup"], "busy", "old error", Client()
    assert g.json_call("x") == {"ok": True}
    assert g.model_in_use == "backup" and g.last_error is None


# ---- dates from the LLM ---------------------------------------------------------------------------
class _FutureDateLLM:
    """Reads 'this week' as the real current week, the way an LLM without the message date might."""
    provider_name, available, model_in_use, last_error = "fake", True, "x", None

    def json_call(self, prompt):
        if prompt.startswith("You extract") and "moved over" in prompt:
            return {"facts": [{"subject": "server a", "attribute": "python_version", "value": "python 3.12",
                               "context": "global", "valid_from": "2026-12-01", "negated": False,
                               "multi_valued": False, "depends_on": None}]}
        return None

    def text_call(self, prompt):
        return None


def test_fact_cannot_start_after_the_message_that_reported_it():
    m = MemoryMesh(llm=_FutureDateLLM())
    m.ingest("Server A uses Python 3.10.", source="engineer (slack)", observed_at="2024-01-15")
    r = m.ingest("we got Server A moved over to Python 3.12 this week", source="official changelog",
                 observed_at="2025-03-10")[0]
    assert m.memories[r.new_memory_id].valid_from == "2025-03-10"
    assert m.ingest("Server A runs Python 2.7.", source="forum post (unverified)",
                    observed_at="2025-03-20")[0].decision == Decision.REJECT


def test_weak_claim_about_a_known_past_period_is_rejected():
    m, _ = mesh_with(("Server A uses Python 3.10.", "monitoring system", "2024-01-01"),
                     ("Server A migrated to Python 3.12.", "official changelog", "2025-03-01"))
    # claims something different for a period monitoring already covered
    r = m.ingest("Server A runs Python 2.7.", source="rumor", observed_at="2024-06-01")[0]
    assert r.decision == Decision.REJECT
    # but genuinely new history (before anything we know) is still kept
    r = m.ingest("Back in 2022, Server A used Python 3.8.", source="engineer (slack)", observed_at="2025-04-01")[0]
    assert r.decision == Decision.COEXIST


# ---- rejection gaps found in LLM mode ------------------------------------------------------------
class _AcceptingLLM(_RejectingLLM):
    """An LLM that waves everything through (REPLACE) and names attributes its own way."""
    def __init__(self):
        super().__init__("REPLACE")


def test_weak_source_cannot_close_a_trusted_multivalued_fact():
    m = MemoryMesh()
    m.ingest("Server A uses Redis", "monitoring system", "2025-01-01")
    rec = m.ingest("Server A no longer uses Redis", "rumor", "2025-02-01")[0]
    assert rec.decision == Decision.REJECT
    assert [x.value for x in m.memories.values() if x.is_active] == ["redis"]


def test_needs_review_penalty_does_not_make_a_fact_easy_to_override():
    m = MemoryMesh()
    m.ingest("Server A uses Python 3.10", "team lead", "2024-01-01")
    m.ingest("billing-service requires Python 3.10", "official changelog", "2024-02-01")   # 0.95
    m.ingest("Server A migrated to Python 3.12", "official changelog", "2025-01-01")        # flags billing
    billing = next(x for x in m.memories.values() if x.subject == "billing-service")
    assert billing.status == Status.NEEDS_REVIEW and billing.confidence < 0.6
    rec = m.ingest("billing-service requires Python 2.7", "rumor", "2025-02-01")[0]        # 0.30
    assert rec.decision == Decision.REJECT


def test_llm_attribute_drift_still_hits_the_trust_check():
    m = MemoryMesh()
    m.ingest("Server A uses Python 3.12", "official changelog", "2025-01-01")
    from memorymesh.models import Fact
    drifted = Fact(subject="server a", attribute="python", value="python 2.7", text="rumor says 2.7")
    rec = m.ingest_fact(drifted, "rumor", "2025-02-01")
    assert rec.decision == Decision.REJECT


def test_llm_trust_note_only_compares_the_same_context():
    from memorymesh.engine import _trust_note
    from memorymesh.models import Fact
    m = MemoryMesh()
    m.ingest("Server A uses Python 3.12", "official changelog", "2025-01-01")           # global, 0.95
    m.ingest("Server A uses Python 3.13 in staging", "engineer (slack)", "2025-03-01")  # staging, 0.75
    rel = [x for x in m.memories.values()]
    f = Fact(subject="server a", attribute="python_version", value="python 3.14", text="x", context="staging")
    assert "within the" in _trust_note(f, rel, 0.60)    # 0.75 vs 0.60, not 0.95 vs 0.60


def test_python_version_filed_under_uses_is_still_compared_and_rejected():
    """The screenshot bug: an LLM files every Python version under multi-valued 'uses'."""
    from memorymesh.models import Fact
    m = MemoryMesh()
    def f(v): return Fact(subject="server a", attribute="uses", value=v, text=v, multi_valued=True)
    m.ingest_fact(f("python 3.12"), "official changelog", "2025-01-01")
    rec = m.ingest_fact(f("python 2.7"), "forum post (unverified)", "2025-02-01")
    assert rec.decision == Decision.REJECT
    cur = [x.value for x in m.memories.values() if x.is_active]
    assert cur == ["python 3.12"]
    assert all(x.attribute == "python_version" for x in m.memories.values())
    m.ingest_fact(f("redis"), "team lead", "2025-03-01")       # genuine tools stay under 'uses'
    assert any(x.attribute == "uses" for x in m.memories.values())
