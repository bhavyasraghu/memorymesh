"""MemoryMesh — Streamlit UI.   Run:  streamlit run app.py"""
import html as html_lib
import json
import tempfile
from datetime import date

import altair as alt
import networkx as nx
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from pyvis.network import Network

from memorymesh.llm import PROVIDERS, detect_provider, make_llm
from memorymesh.mesh import MemoryMesh, pretty
from memorymesh.models import GLOBAL_CONTEXT, Status
from memorymesh.scenario import DEMO_STEPS

st.set_page_config(page_title="MemoryMesh", page_icon="🧠", layout="wide")

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Nunito+Sans:wght@400;600;700&display=swap');
html, body, [class*="css"], .stApp { font-family: 'Nunito Sans', sans-serif; }
.block-container { max-width: 1150px; padding-top: 2.2rem; }
h1, h2, h3, h4 { letter-spacing: -0.01em; }
[data-testid="stMetric"] { background:#fff; border:1px solid #e3e8e5; border-radius:12px; padding:14px 18px; }
[data-testid="stMetricLabel"] p { font-size:0.9rem; color:#5d6b68; }
.stTabs [data-baseweb="tab-list"] { gap: 6px; }
.stTabs [data-baseweb="tab"] { padding: 8px 14px; }
.mm-card { background:#fff; border:1px solid #e3e8e5; border-left:5px solid var(--c); border-radius:10px;
           padding:14px 18px; margin-bottom:12px; }
.mm-tag { font-weight:700; color:var(--c); }
.mm-muted { color:#6b7876; font-size:0.9rem; }
</style>""", unsafe_allow_html=True)

STATUS_COLOR = {"current": "#2e9e5b", "historical": "#8a94a6", "rejected": "#d64545", "needs_review": "#e8a33d"}
EDGE_COLOR = {"supersedes": "#5b6cf0", "refines": "#9b59d0", "depends_on": "#e8a33d", "contradicts": "#d64545"}
PLAIN = {"NEW": ("Saved as new", "#1f7a6d"), "REINFORCE": ("Confirmed", "#2e9e5b"),
         "REPLACE": ("Updated", "#4a5fd0"), "MODIFY": ("Made more specific", "#8a52c4"),
         "COEXIST": ("Kept alongside", "#2b8aa8"), "REJECT": ("Not trusted", "#d64545"),
         "DELETE": ("Deleted", "#6b7876")}
STATUS_WORD = {"current": "current", "historical": "no longer true", "rejected": "rejected",
               "needs_review": "needs a check"}
EDGE_WORD = {"supersedes": "replaces", "refines": "refines", "depends_on": "depends on",
             "contradicts": "disagrees with"}
ICON = {"NEW": "🆕", "REINFORCE": "➕", "REPLACE": "🔁", "MODIFY": "✏️", "COEXIST": "🤝", "REJECT": "⛔", "DELETE": "🗑"}


def esc(x) -> str:
    """Escape user text before it goes into HTML, so "<3.12" or "<b>" can't break the page."""
    return html_lib.escape(str(x))


def nice(mm) -> str:
    """Human label for a memory: 'Server A: python version = Python 3.12'."""
    neg = "not " if mm.negated else ""
    ctx = "" if mm.context == GLOBAL_CONTEXT else f" (in {mm.context})"
    return f"{pretty(mm.subject)}: {mm.attribute.replace('_', ' ')} = {neg}{pretty(mm.value)}{ctx}"


# ------------------------------------------------------------------ state
if "mesh" not in st.session_state:
    st.session_state.mesh = MemoryMesh()
    st.session_state.demo_i = 0
    st.session_state.last = []
if "undo" not in st.session_state:
    st.session_state.undo = []   # snapshots taken before each change, newest last
mesh: MemoryMesh = st.session_state.mesh


def snapshot(label: str) -> None:
    """Remember the current memory so the next change can be undone."""
    st.session_state.undo.append((label, json.dumps(mesh.to_dict()), st.session_state.demo_i))
    st.session_state.undo = st.session_state.undo[-20:]


def undo_last() -> None:
    label, data, demo_i = st.session_state.undo.pop()
    st.session_state.mesh = MemoryMesh.from_dict(json.loads(data), llm=st.session_state.mesh.llm)
    st.session_state.demo_i = demo_i
    st.session_state.last = []
    st.session_state.flash = f"Undone: {label}"

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.title("🧠 MemoryMesh")
    st.caption("Conflict-aware long-term AI memory")

    engine = st.radio("How should it think?", ["Backup (no internet)", "LLM key"],
                      help="LLM key: paste a key from Gemini, Groq, OpenRouter, Claude or OpenAI, or use a "
                           "local Ollama model; understands any phrasing. Backup: built-in rules, no key or internet needed.")
    if engine == "LLM key":
        prov_opts = ["auto"] + list(PROVIDERS)
        prov = st.selectbox("Provider", prov_opts, format_func=lambda p: "Detect from key" if p == "auto"
                            else PROVIDERS[p]["name"] + (" (OpenAI-compatible)" if p == "custom" else ""),
                            help="Gemini, Groq and OpenRouter have free tiers. Ollama runs models on your own machine.")
        key = ""
        if prov != "ollama":
            # A plain text box with the characters masked by CSS. A real password box
            # (type="password") makes browsers and password managers offer to save the key.
            key = st.text_input("API key", key="api_key", autocomplete="off", placeholder="paste your key",
                                help="Free keys: aistudio.google.com/apikey (Gemini) · console.groq.com/keys (Groq) · "
                                     "openrouter.ai/keys (OpenRouter). Leave empty to use LLM_API_KEY from a .env file.")
            if not st.checkbox("Show key", key="show_key"):
                st.markdown("<style>.st-key-api_key input{-webkit-text-security:disc;text-security:disc;}</style>",
                            unsafe_allow_html=True)
        with st.expander("Model settings (optional)", expanded=prov in ("custom", "ollama")):
            model = st.text_input("Model name", placeholder="leave empty for the default",
                                  help="e.g. gemini-flash-latest, llama-3.3-70b-versatile, gpt-4o-mini, gemma3")
            base_url = ""
            if prov in ("custom", "ollama"):
                base_url = st.text_input("Base URL", value="" if prov == "custom" else PROVIDERS["ollama"]["base"],
                                         placeholder="https://your-endpoint/v1")
        provider = None if prov == "auto" else prov
        signature = (provider, key.strip(), model.strip(), base_url.strip())
        if mesh.llm is None or st.session_state.get("llm_sig") != signature:
            mesh.llm = make_llm(key or None, provider=provider, model=model.strip() or None,
                                base_url=base_url.strip() or None)   # falls back to env vars if left empty
            st.session_state.llm_sig = signature
        if mesh.llm.available and mesh.llm.model_in_use and not mesh.llm.last_error:
            st.success(f"{mesh.llm.provider_name} working · {mesh.llm.model_in_use}")
        elif mesh.llm.available and mesh.llm.model_in_use:
            st.warning(f"{mesh.llm.provider_name} was busy on the last request, so the backup rules handled it. "
                       f"It will try again on the next one.")
        elif mesh.llm.available and mesh.llm.last_error:
            st.error(f"{mesh.llm.provider_name} didn't answer, so the backup rules are being used. "
                     f"See Technical details below.")
        elif mesh.llm.available:
            st.info(f"{mesh.llm.provider_name} key entered. It's confirmed (with the model name) "
                    f"after the first answer.")
        elif prov == "auto" and key and not detect_provider(key):
            st.warning("Couldn't tell which provider this key belongs to. Pick it from the list.")
        else:
            st.warning("No key yet: using the backup rules for now.")
        if mesh.llm.last_error:
            with st.expander("Technical details"):
                st.caption(mesh.llm.last_error[:300])
    else:
        mesh.llm = None

    st.divider()
    st.subheader("Walk through the demo")
    st.caption("Feeds in facts that disagree with each other, one at a time.")
    i = st.session_state.demo_i
    c1, c2 = st.columns(2)
    if c1.button("Next step", disabled=i >= len(DEMO_STEPS), width="stretch"):
        text, src, obs, _ = DEMO_STEPS[i]
        snapshot(f"“{text}”")
        st.session_state.last = [(text, src, obs, mesh.ingest(text, source=src, observed_at=obs))]
        st.session_state.demo_i += 1
        st.rerun()
    if c2.button("Run all", disabled=i >= len(DEMO_STEPS), width="stretch"):
        snapshot("Run all")
        out = []
        for text, src, obs, _ in DEMO_STEPS[i:]:
            out.append((text, src, obs, mesh.ingest(text, source=src, observed_at=obs)))
        st.session_state.last = out
        st.session_state.demo_i = len(DEMO_STEPS)
        st.rerun()
    st.progress(i / len(DEMO_STEPS), text=f"{i} of {len(DEMO_STEPS)} facts added")
    if i < len(DEMO_STEPS):
        st.caption(f"Up next: “{DEMO_STEPS[i][0]}” (from {pretty(DEMO_STEPS[i][1])})")
    if st.button("Start over", width="stretch"):
        llm = mesh.llm
        st.session_state.mesh = MemoryMesh(llm=llm)
        st.session_state.demo_i = 0
        st.session_state.last = []
        st.session_state.undo = []
        st.rerun()

    st.divider()
    with st.expander("How much do we trust each source?"):
        for s in list(mesh.sources):
            mesh.sources[s] = st.slider(pretty(s), 0.0, 1.0, float(mesh.sources[s]), 0.05, key=f"src_{s}")
    st.download_button("Download memory", data=json.dumps(mesh.to_dict(), indent=2),
                       file_name="memorymesh.json", width="stretch")
    up = st.file_uploader("Load saved memory", type="json")
    if up is not None and st.button("Load file"):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            f.write(up.getvalue().decode())
        st.session_state.mesh = MemoryMesh.load(f.name, llm=mesh.llm)
        st.rerun()

# ------------------------------------------------------------------ header metrics
st.markdown("# MemoryMesh")
st.markdown("A memory that notices when new information disagrees with what it already knows, "
            "and decides what to keep, update or ignore.")
counts = mesh.stats()["by_status"]
m = st.columns(5)
m[0].metric("Facts remembered", len(mesh.memories))
m[1].metric("Up to date", counts.get("current", 0))
m[2].metric("Out of date", counts.get("historical", 0))
m[3].metric("Not trusted", counts.get("rejected", 0))
m[4].metric("Needs a check", counts.get("needs_review", 0))


def decision_card(text, src, obs, recs):
    for r in recs:
        label, color = PLAIN[r.decision.value]
        extra = ""
        for tid in r.target_ids:
            if tid in mesh.memories and tid != r.new_memory_id:
                t = mesh.memories[tid]
                extra += (f"<br><span class='mm-muted'>Earlier fact “{esc(pretty(t.value))}” "
                          f"{'stays' if r.decision.value == 'REJECT' else 'is now'} "
                          f"{STATUS_WORD[t.status.value]} (true {t.valid_from} to {t.valid_to or 'now'}).</span>")
        st.markdown(f"<div class='mm-card' style='--c:{color}'><span class='mm-tag'>{label}</span><br>"
                    f"You said: “{esc(text)}” <span class='mm-muted'>({esc(pretty(src))}, {obs or 'today'})</span><br>"
                    f"<b>Why:</b> {esc(r.reason)}{extra}</div>", unsafe_allow_html=True)
        for fid in r.flagged_ids:
            st.warning(f"Worth a second look: “{nice(mesh.memories[fid])}” depended on something that just changed.")
    if not recs:
        u = next((u for u in reversed(mesh.unparsed) if u["text"] == text), None)
        st.info(u["reason"] if u else f"Couldn't find a fact in “{text}”. Try rephrasing it, or switch to LLM key.")


tab_ingest, tab_graph, tab_time, tab_ask, tab_audit = st.tabs(
    ["Add a fact", "Map", "History", "Ask", "Review"])

# ------------------------------------------------------------------ ingest
with tab_ingest:
    left, right = st.columns([1, 1.2])
    with left:
        with st.form("ingest", clear_on_submit=True):
            text = st.text_area("What did you learn?", placeholder="e.g. Server A migrated to Python 3.12 on 10 March 2025.")
            src_opts = list(mesh.sources) + ["other…"]
            src = st.selectbox("Source", src_opts, index=src_opts.index("user") if "user" in src_opts else 0, format_func=pretty)
            custom = st.text_input("Name of the source (if you chose other)")
            c1, c2 = st.columns(2)
            obs = c1.date_input("When did you learn it?", value=date.today())
            ctx = c2.text_input("Where does it apply? (optional)", placeholder="staging / production …")
            go = st.form_submit_button("Add to memory", type="primary", width="stretch")
        if go and text.strip():
            source = custom.strip().lower() if src == "other…" and custom.strip() else src
            snapshot(f"“{text.strip()}”")
            recs = mesh.ingest(text, source=source, observed_at=obs.isoformat(), context=ctx.strip().lower() or None)
            st.session_state.last = [(text, source, obs.isoformat(), recs)]
            st.rerun()
        st.caption("Try “Server A runs Python 2.7” with the source set to rumor, or "
                   "“On production, Server A runs Python 3.13”.")
    with right:
        h1, h2 = st.columns([3, 1.3])
        h1.markdown("##### What happened")
        if st.session_state.undo:
            h2.button("↩ Undo", on_click=undo_last, width="stretch",
                      help=f"Takes back: {st.session_state.undo[-1][0]}")
        if st.session_state.get("flash"):
            st.success(st.session_state.pop("flash"))
        if not st.session_state.last and not st.session_state.undo:
            st.info("Add a fact on the left, or press **Next step** in the sidebar to watch the demo.")
        for text, src, obs, recs in reversed(st.session_state.last[-6:]):
            decision_card(text, src, obs, recs)

# ------------------------------------------------------------------ graph
with tab_graph:
    c1, c2 = st.columns([1, 2])
    show_rej = c1.toggle("Show facts we rejected", value=True)
    subj_list = mesh.subjects()
    busiest = max(subj_list, key=lambda s: sum(m.subject == s for m in mesh.memories.values())) if subj_list else None
    opts = ["(all)"] + subj_list
    focus = c2.selectbox("Focus on subject", opts, index=opts.index(busiest) if busiest else 0,
                         label_visibility="collapsed", format_func=lambda s: "Show everything" if s == "(all)" else pretty(s))
    g = mesh.graph(include_rejected=show_rej)
    if focus != "(all)" and f"entity:{focus}" in g:
        keep = {n for n in nx.node_connected_component(g.to_undirected(), f"entity:{focus}")}
        g = g.subgraph(keep).copy()
    if g.number_of_nodes() == 0:
        st.info("Memory is empty.")
    else:
        net = Network(height="620px", width="100%", directed=True, bgcolor="#ffffff", font_color="#222",
                      cdn_resources="in_line")
        net.toggle_physics(False)  # deterministic layout computed below; nodes stay draggable
        pos, x_off = {}, 0.0
        ug = g.to_undirected()
        for comp in sorted(nx.connected_components(ug), key=len, reverse=True):
            sub = ug.subgraph(comp)
            scale = 110 + 150 * len(comp) ** 0.5
            lay = nx.kamada_kawai_layout(sub) if len(comp) > 2 else nx.spring_layout(sub, seed=1)
            for n, (x, y) in lay.items():
                pos[n] = (x_off + float(x) * scale, float(y) * scale)
            x_off += 2.1 * scale
        for n, d in g.nodes(data=True):
            x, y = pos[n]
            if d["kind"] == "entity":
                net.add_node(n, label=pretty(d["label"]), shape="box", color="#cfe0ff", x=x, y=y,
                             font={"size": 18, "face": "arial", "bold": True})
            else:
                mm = d["memory"]
                net.add_node(n, label=f"{'not ' if mm.negated else ''}{pretty(mm.value)}", title=mesh.explain(mm), shape="dot",
                             size=20, font={"size": 15, "face": "Nunito Sans, arial"}, color=STATUS_COLOR[mm.status.value], x=x, y=y)
        for u, v, d in g.edges(data=True):
            rel = d["rel"]
            net.add_edge(u, v, label=EDGE_WORD.get(rel, ""), title=EDGE_WORD.get(rel, rel), color=EDGE_COLOR.get(rel, "#c5cad3"),
                         dashes=rel in ("contradicts", "depends_on"), arrows="to", font={"size": 13, "color": "#5d6b68", "strokeWidth": 4, "strokeColor": "#ffffff"})
        # the iframe may have zero width when vis initialises; re-fit once it has a real size
        html = net.generate_html().replace(
            "return network;",
            "setTimeout(function(){network.redraw(); network.fit();}, 400);\n"
            "                  window.addEventListener('resize', function(){network.fit();});\n"
            "                  return network;")
        if hasattr(st, "iframe"):
            st.iframe(html, height=640)
        else:
            components.html(html, height=640)
        st.caption("Green: up to date. Grey: no longer true. Red: not trusted. Orange: needs a check. "
                   "Blue arrows mean “replaces”, purple “made more specific”, dashed orange “depends on”, "
                   "dashed red “disagrees with”. Hover over a dot to see where it came from.")

# ------------------------------------------------------------------ timeline
with tab_time:
    if not mesh.memories:
        st.info("Memory is empty.")
    else:
        c1, c2 = st.columns(2)
        # open on the most eventful timeline (the one with the most versions)
        count = lambda s, a=None: sum(mm.subject == s and (a is None or mm.attribute == a) for mm in mesh.memories.values())
        subjs = mesh.subjects()
        subj = c1.selectbox("Subject", subjs, index=subjs.index(max(subjs, key=count)), format_func=pretty)
        attrs = sorted({mm.attribute for mm in mesh.memories.values() if mm.subject == subj})
        attr = c2.selectbox("Attribute", attrs, index=attrs.index(max(attrs, key=lambda a: count(subj, a))),
                            format_func=pretty)
        tl = mesh.timeline(subj, attr)
        today = date.today().isoformat()
        rows = [{"value": ("Not " if mm.negated else "") + pretty(mm.value), "context": pretty(mm.context),
                 "start": mm.valid_from, "end": mm.valid_to or today, "status": mm.status.value,
                 "confidence": mm.confidence, "sources": ", ".join(pretty(x) for x in mm.sources), "id": mm.id} for mm in tl]
        df = pd.DataFrame(rows)
        chart = alt.Chart(df).mark_bar(cornerRadius=4, height=22).encode(
            x=alt.X("start:T", title="validity"), x2="end:T",
            y=alt.Y("value:N", sort=None, title=None),
            color=alt.Color("status:N", scale=alt.Scale(domain=list(STATUS_COLOR), range=list(STATUS_COLOR.values()))),
            tooltip=["value", "context", "start", "end", "status", "confidence", "sources"],
        ).properties(height=max(120, 40 * len(df)))
        st.altair_chart(chart, width="stretch")
        st.dataframe(df.drop(columns=["id"]).assign(end=[mm.valid_to or "now" for mm in tl]).rename(columns={"start": "from", "end": "until"}).assign(status=lambda d: d["status"].map(pretty)),
                     width="stretch", hide_index=True, column_config={"confidence": st.column_config.ProgressColumn("confidence", min_value=0, max_value=1, format="percent")})

        st.markdown("##### Pick a day: what did the memory believe then?")
        c1, c2 = st.columns(2)
        when = c1.date_input("As of", value=date.today(), key="state_at")
        ctx_opts = ["(all)"] + [c for c in mesh.contexts() if c != GLOBAL_CONTEXT]
        ctx_sel = c2.selectbox("Context", ctx_opts, format_func=pretty)
        state = mesh.state_at(when.isoformat(), None if ctx_sel == "(all)" else ctx_sel)
        st.dataframe(pd.DataFrame([{"subject": pretty(s.subject), "attribute": pretty(s.attribute), "value": pretty(s.value),
                                    "context": pretty(s.context), "status": pretty(s.status.value),
                                    "confidence": s.confidence} for s in state]),
                     width="stretch", hide_index=True, column_config={"confidence": st.column_config.ProgressColumn("confidence", min_value=0, max_value=1, format="percent")})

# ------------------------------------------------------------------ ask
with tab_ask:
    def _use_example(text):
        st.session_state.ask_q = text

    q = st.text_input("Ask a question", key="ask_q", placeholder="e.g. What Python version does Server A use?")
    examples = [e for e, subj in [("What Python version does Server A use?", "server a"),
                                  ("Who leads the payments team?", "payments team"),
                                  ("What does billing-service require?", "billing-service")]
                if subj in mesh.subjects()]
    if examples:
        st.caption("Or try one of these:")
        cols = st.columns(len(examples))
        for col, ex in zip(cols, examples):
            col.button(ex, key=f"ex_{ex}", on_click=_use_example, args=(ex,), width="stretch")
    c1, c2, c3 = st.columns(3)
    use_date = c1.checkbox("Ask about an earlier date")
    as_of = c2.date_input("As of", value=date(2024, 6, 1), disabled=not use_date)
    ctx_opts = ["(auto)"] + [c for c in mesh.contexts() if c != GLOBAL_CONTEXT]
    actx = c3.selectbox("Context", ctx_opts, key="ask_ctx", format_func=pretty)
    asked = st.button("Ask", type="primary")
    if asked and not mesh.memories:
        st.info("The memory is empty. Add a fact, or press Next step in the sidebar first.")
    elif asked and not q.strip():
        st.info("Type a question first, or click one of the examples.")
    elif asked:
        res = mesh.answer(q, as_of=as_of.isoformat() if use_date else None,
                          context=None if actx == "(auto)" else actx)
        st.success(res["answer"])
        st.markdown("**What this is based on**")
        st.caption("Only facts that were true on that date are used. Rejected facts are never used.")
        for mm in res.get("memories", [])[:3]:
            st.markdown(f"- {pretty(mm.subject)}: {mm.attribute.replace('_', ' ')} is **{pretty(mm.value)}** "
                        f"({STATUS_WORD[mm.status.value]}, since {mm.valid_from}, "
                        f"{mm.confidence:.0%} sure, from {', '.join(pretty(x) for x in mm.sources)})")

# ------------------------------------------------------------------ audit
with tab_audit:
    review = [mm for mm in mesh.memories.values() if mm.status == Status.NEEDS_REVIEW]
    if review:
        st.markdown("##### Needs a check")
        for mm in review:
            deps = [mesh.memories[d] for d in mm.depends_on if d in mesh.memories]
            c1, c2 = st.columns([4, 1])
            c1.markdown(f"“{nice(mm)}” relied on " + ", ".join(
                f"“{nice(d)}” (now {STATUS_WORD[d.status.value]})" for d in deps) + ".")
            if c2.button("Mark as checked", key=f"rev_{mm.id}"):
                mesh.mark_reviewed(mm.id)
                st.rerun()
    if mesh.unparsed:
        st.markdown("##### Couldn't understand (not stored)")
        for u in reversed(mesh.unparsed):
            st.markdown(f"“{esc(u['text'])}” <span class='mm-muted'>({esc(pretty(u['source']))}, {u['observed_at'] or 'today'})</span><br>{esc(u['reason'])}", unsafe_allow_html=True)
    if mesh.memories:
        with st.expander("Delete a fact"):
            st.caption("Removes the fact completely. If it had replaced an older fact, the older one "
                       "becomes current again. You can undo this on the Add a fact tab.")
            ordered = sorted(mesh.memories.values(), key=lambda x: x.recorded_at, reverse=True)
            pick = st.selectbox("Which fact?", [x.id for x in ordered], key="del_pick",
                                format_func=lambda i: f"{nice(mesh.memories[i])} · {STATUS_WORD[mesh.memories[i].status.value]}"
                                                      f" · from {pretty(mesh.memories[i].source)}")
            if st.button("Delete this fact", key="del_btn"):
                gone = nice(mesh.memories[pick])
                snapshot(f"deleting “{gone}”")
                msg = mesh.delete(pick)
                restored = msg.split("Restored: ", 1)[1] if "Restored: " in msg else ""
                st.session_state.del_flash = f"Deleted “{gone}”." + (
                    " The fact it had replaced is current again." if restored else "")
                st.rerun()
        if st.session_state.get("del_flash"):
            st.success(st.session_state.pop("del_flash"))
    st.markdown("##### Every decision, newest first")
    if mesh.log:
        st.dataframe(pd.DataFrame([{
            "decision": PLAIN[r.decision.value][0], "fact": pretty(r.fact_label),
            "source": pretty(r.source), "reason": r.reason} for r in reversed(mesh.log)]),
            width="stretch", hide_index=True, column_config={"reason": st.column_config.TextColumn("reason", width="large")})
    st.markdown("##### Everything stored")
    if mesh.memories:
        st.dataframe(pd.DataFrame([{k: (pretty(v) if k in ("subject", "attribute", "value", "source", "context", "status") and isinstance(v, str) else v)
                                    for k, v in mm.to_dict().items() if k != "text"} | {"text": mm.text}
                                   for mm in mesh.memories.values()]), width="stretch", hide_index=True)
