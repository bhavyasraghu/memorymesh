"""Builds MemoryMesh_demo.ipynb (run once; the notebook is committed with outputs)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
nb.cells = [
    md("# 🧠 MemoryMesh — conflict-aware long-term AI memory\n"
       "**SNH-AI-03.** A memory system that decides whether new information should **replace, modify, coexist with, "
       "reinforce, or be rejected by** what it already knows, while tracking temporal validity, provenance, "
       "confidence, contradictions, context and dependencies.\n\n"
       "This notebook runs fully offline. To use an LLM, add a Kaggle secret named `LLM_API_KEY` "
       "(a free Gemini or Groq key works) and set `USE_LLM = True`."),
    md("## 1 · Setup\nOn Kaggle: upload the `memorymesh` project folder as a Dataset (or `git clone` your repo), "
       "then point `PROJECT_DIR` at it."),
    code("import os, sys\n"
         "PROJECT_DIR = '.'   # e.g. '/kaggle/input/memorymesh' or '/kaggle/working/memorymesh'\n"
         "sys.path.insert(0, PROJECT_DIR)\n"
         "# !pip install -q google-genai   # only needed for Gemini; Kaggle already has networkx + sklearn\n"
         "USE_LLM = False\n"
         "if USE_LLM:\n"
         "    try:\n"
         "        from kaggle_secrets import UserSecretsClient\n"
         "        os.environ['LLM_API_KEY'] = UserSecretsClient().get_secret('LLM_API_KEY')\n"
         "    except Exception as e:\n"
         "        print('No Kaggle secret found:', e)\n"
         "\n"
         "from memorymesh.mesh import MemoryMesh\n"
         "from memorymesh.llm import make_llm\n"
         "from memorymesh.scenario import DEMO_STEPS\n"
         "mesh = MemoryMesh(llm=make_llm() if USE_LLM else None)\n"
         "print('Engine:', mesh.llm.provider_name if mesh.use_llm else 'offline rules')"),
    md("## 2 · Feed it intentionally conflicting information\nEach line is a new piece of information with its "
       "source and the date it was observed. Watch the decision and the reason."),
    code("ICON = {'NEW':'🆕','REINFORCE':'➕','REPLACE':'🔁','MODIFY':'✏️','COEXIST':'🤝','REJECT':'⛔','DELETE':'🗑'}\n"
         "for text, source, observed, _ in DEMO_STEPS:\n"
         "    for r in mesh.ingest(text, source=source, observed_at=observed):\n"
         "        print(f\"{ICON[r.decision.value]} {r.decision.value:<9} ← {text!r}  [{source}, {observed}]\")\n"
         "        print(f\"   {r.reason}\")\n"
         "        for fid in r.flagged_ids:\n"
         "            print(f\"   ⚠️ dependent memory needs review: {mesh.memories[fid].label()}\")"),
    md("## 3 · Temporal reasoning: the full history is kept, not overwritten"),
    code("import pandas as pd\n"
         "pd.DataFrame([{'value': m.value, 'context': m.context, 'valid_from': m.valid_from,\n"
         "               'valid_to': m.valid_to or 'now', 'status': m.status.value,\n"
         "               'confidence': m.confidence, 'sources': ', '.join(m.sources)}\n"
         "              for m in mesh.timeline('server a', 'python_version')])"),
    code("import matplotlib.pyplot as plt, matplotlib.dates as mdates\n"
         "from datetime import date\n"
         "COLORS = {'current':'#2e9e5b','historical':'#8a94a6','rejected':'#d64545','needs_review':'#e8a33d'}\n"
         "tl = mesh.timeline('server a', 'python_version')\n"
         "fig, ax = plt.subplots(figsize=(10, 3.2))\n"
         "for i, m in enumerate(tl):\n"
         "    s = pd.Timestamp(m.valid_from); e = pd.Timestamp(m.valid_to or date.today())\n"
         "    ax.barh(i, (e - s).days, left=s, color=COLORS[m.status.value], height=0.6)\n"
         "    ax.text(s, i, f' {m.value} [{m.context}]', va='center', fontsize=8, color='white' if m.status.value!='historical' else 'black')\n"
         "ax.set_yticks([]); ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))\n"
         "ax.set_title('server a · python_version — validity windows (green=current, grey=historical, red=rejected)')\n"
         "plt.tight_layout(); plt.show()"),
    md("## 4 · Context-aware, time-aware retrieval\nOnly memories valid at the asked time (and in the asked context) "
       "can be used. Rejected memories never are."),
    code("for q, as_of in [('What Python version does Server A use?', None),\n"
         "                 ('What Python version does Server A use?', '2024-06-01'),\n"
         "                 ('What Python version did Server A use in 2022?', None),\n"
         "                 ('What Python version does Server A use in staging?', None),\n"
         "                 ('Who leads the payments team?', None),\n"
         "                 ('Who leads the payments team?', '2025-01-01'),\n"
         "                 ('What does billing-service require?', None)]:\n"
         "    res = mesh.answer(q, as_of=as_of)\n"
         "    print('Q:', q, f'(as of {as_of})' if as_of else '')\n"
         "    print('A:', res['answer'].replace('**',''), '\\n')"),
    md("## 5 · The memory graph\nEntities → facts, plus `supersedes`, `refines`, `depends_on` and `contradicts` edges."),
    code("import networkx as nx\n"
         "g = mesh.graph()\n"
         "pos = nx.kamada_kawai_layout(g.to_undirected())\n"
         "node_colors = ['#cfe0ff' if d['kind']=='entity' else COLORS[d['status']] for _, d in g.nodes(data=True)]\n"
         "labels = {n: d['label'] if d['kind']=='entity' else (('NOT ' if d['memory'].negated else '') + d['memory'].value)\n"
         "          for n, d in g.nodes(data=True)}\n"
         "ECOL = {'supersedes':'#5b6cf0','refines':'#9b59d0','depends_on':'#e8a33d','contradicts':'#d64545'}\n"
         "plt.figure(figsize=(12, 8))\n"
         "nx.draw_networkx_nodes(g, pos, node_color=node_colors, node_size=700)\n"
         "nx.draw_networkx_edges(g, pos, edge_color=[ECOL.get(d['rel'], '#c5cad3') for *_, d in g.edges(data=True)], arrows=True)\n"
         "nx.draw_networkx_labels(g, pos, labels, font_size=8)\n"
         "nx.draw_networkx_edge_labels(g, pos, {(u, v): d['rel'] for u, v, d in g.edges(data=True) if d['rel'] in ECOL}, font_size=7)\n"
         "plt.axis('off'); plt.title('MemoryMesh graph'); plt.show()"),
    md("## 6 · Benchmark vs. common memory designs\nSame extractor and retriever for everyone, so the only "
       "difference is how memory is managed. Three streams with 36 labelled conflict decisions and 17 questions "
       "(current state, context, time travel)."),
    code("import eval as bench\n"
         "r = bench.run(use_llm=USE_LLM)\n"
         "print(f\"Conflict decisions: {r['decisions_correct']}/{r['decisions_total']} correct\")\n"
         "acc = pd.Series(r['qa_accuracy']).sort_values()\n"
         "ax = acc.plot.barh(figsize=(8, 3), color=['#8a94a6']*(len(acc)-1) + ['#2e9e5b'])\n"
         "ax.set_xlim(0, 1); ax.set_title('Question-answering accuracy (17 questions)')\n"
         "for i, v in enumerate(acc): ax.text(v + 0.01, i, f'{v:.0%}', va='center')\n"
         "plt.tight_layout(); plt.show()"),
    code("pd.DataFrame(r['qa_rows'])"),
    md("## 7 · Try your own\nAdd a fact and see what the memory decides."),
    code("for r in mesh.ingest('Server A runs Python 3.13', source='official changelog', observed_at='2026-01-15'):\n"
         "    print(r.decision.value, '—', r.reason)\n"
         "print(mesh.answer('What Python version does Server A use?')['answer'])"),
]
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "MemoryMesh_demo.ipynb")
print("wrote MemoryMesh_demo.ipynb")
