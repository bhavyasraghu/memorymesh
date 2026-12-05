# MemoryMesh

Conflict-aware long-term memory for AI agents. Built for **SNH-AI-03** (SpectoV National Hackathon, AI track).

Most agent memory is a pile of text chunks: store everything, retrieve whatever looks similar, and hope the model sorts it out. That breaks as soon as facts change. Ask a vector store "what Python version does Server A run?" after a migration and it will happily return the old version, because the old sentence matches the question just as well as the new one.

MemoryMesh treats every new piece of information as a claim to be checked against what it already knows. Before anything is stored, it decides what the new fact means for the old ones.

![The app after running the demo](docs/app.png)

## What it decides

| Decision | When it happens | Example from the demo |
|---|---|---|
| NEW | Nothing about this subject and attribute yet | "Server A uses Python 3.10" |
| REINFORCE | Another source says the same thing. Confidence goes up and the source is added. | Monitoring also reports 3.10 |
| REPLACE | A newer value takes over. The old one is kept as history with an end date. | "Server A migrated to Python 3.12" |
| MODIFY | The new value is a more specific version of the old one | 3.12 becomes 3.12.4 |
| COEXIST | Both can be true: different context, an attribute that holds several values, or a fact about an earlier period | Staging runs 3.13 while production runs 3.12 |
| REJECT | The source is much less reliable than what we already have, or it repeats a value that was already replaced | An unverified forum post says 2.7 |

Rejected facts aren't thrown away. They stay in the store, linked to the fact they disagreed with, so you can see what was ignored and why. They are never used to answer a question.

You can also delete a fact yourself (Review tab). If that fact had replaced an older one, the older one becomes current again.

## What each memory keeps track of

- **When it was true.** Every fact has `valid_from` and `valid_to`. Replacing a fact closes its window instead of deleting it, so you can ask what was true on any date.
- **Where it came from.** All the sources that asserted it, with a reliability score per source (editable in the sidebar).
- **How sure we are.** Starts at the source's reliability. When two independent sources agree, they combine as `1 − (1−a)(1−b)`, so monitoring confirming a Slack message takes 75% to 97.5%.
- **What it contradicts.** Rejected claims are linked to the memory they disagreed with.
- **Where it applies.** A fact can be tied to a context like `staging`. Inside that context it overrides the global fact; outside it, it doesn't.
- **What depends on it.** "billing-service requires Python 3.10" is linked to "Server A runs Python 3.10". When Server A moves to 3.12, billing-service is flagged **needs review** and its confidence drops until someone checks it.

## The demo

The built-in scenario feeds 14 messages about a server, a team and a service into an empty memory. They come from sources of different quality and several of them disagree on purpose:

1. Python 3.10 is recorded, then confirmed by monitoring (REINFORCE, 75% → 97.5%)
2. The changelog says it migrated to 3.12 (REPLACE). 3.10 becomes history, and billing-service gets flagged because it needed 3.10.
3. Someone on Slack says staging runs 3.13 (COEXIST, different context)
4. A forum post claims 2.7 (REJECT, unreliable source)
5. Old meeting notes still say 3.10 (REJECT, that value was already replaced)
6. Monitoring reports 3.12.4 (MODIFY)
7. "Back in 2022 it was 3.8" (COEXIST, stored as history without touching the current value)
8. Redis is dropped, and Arjun takes over the payments team from Priya (REPLACE)

Then you can ask questions:

| Question | Answer |
|---|---|
| What Python version does Server A use? | 3.12.4, from monitoring (previously 3.12) |
| ...as of 2024-06-01? | 3.10 |
| ...in 2022? | 3.8 |
| ...in staging? | 3.13 |
| Who leads the payments team? | Arjun. As of January 2025 it was Priya. |
| What does billing-service require? | Python 3.10, needs review because Server A changed |

The Map tab shows all of this as a graph, and the History tab shows each value's validity window on a timeline.

| Map | History |
|---|---|
| ![Memory graph](docs/map.png) | ![Timeline](docs/history.png) |

## Results

`python eval.py` runs three streams of messages (the infra demo, a personal profile and a project) with 36 labelled decisions and 17 questions covering current state, context and time travel. It compares MemoryMesh with three common ways of building memory. All four use the same fact extractor and the same retriever, so the only thing that differs is how memory is managed.

| System | Questions answered correctly |
|---|---|
| **MemoryMesh** | **17 / 17 (100%)** |
| Vector store (append everything, return the most similar) | 9 / 17 (53%) |
| Vector store + recency boost | 8 / 17 (47%) |
| Key-value store, last write wins | 8 / 17 (47%) |

MemoryMesh also gets all 36 conflict decisions right.

A word of caution about these numbers: I wrote the labels while building the engine, so this shows the behaviour works as designed. It isn't an independent benchmark. What's more useful is looking at where the baselines go wrong (the per-question table is printed by `eval.py`). The vector stores return outdated facts. Last-write-wins gets overwritten by a late "back in 2022..." message, can't tell staging from production, and has no idea what was true last year.

## How it works

```
message ─► extract facts ─► decide (NEW / REPLACE / ...) ─► update graph ─► answer questions
           LLM or rules     LLM, checked by rules           networkx        filtered by date and context,
                                                                             ranked by similarity × confidence
```

Each message is turned into facts of the form `(subject, attribute, value, context, date)`. For each fact, the engine looks at existing memories with the same subject and attribute and picks one of the decisions above. Then the graph is updated: old facts get their end date, links are added, dependents are flagged, and the decision is written to an audit log with a plain-language reason.

When answering a question, only facts that were valid at the asked time and in the asked context are candidates. That's the main reason the stale-answer problem goes away: an outdated fact never gets the chance to compete.

### Where the LLM fits in

There are two modes, switchable in the sidebar.

**LLM key.** An LLM extracts facts from free-form text ("we finally moved the box to 3.12 last week"), makes the conflict decision, and writes the final answer. It works with Gemini, Groq, OpenRouter, Claude, OpenAI, a local Ollama model, or any OpenAI-compatible endpoint. The provider is detected from the key.

**Backup (no internet).** A rule-based extractor and decision engine. It handles common phrasings (uses, runs, migrated to, leads, took over, lives in, no longer uses, requires), dates like "on 10 March 2025", "back in 2022" or "3 days ago", contexts like "in staging", and several sentences per message.

The rules also run in LLM mode, as a safety net:

- If the LLM returns something malformed, or points at a memory that doesn't exist, the rule decision is used instead.
- Whether to trust a source is always decided by the numbers, not the LLM. A source more than 0.25 below the current confidence is rejected, and anything within that margin isn't. In testing, models sometimes rejected a perfectly fine source because they did the subtraction wrong, so they don't get the final say on that.
- If the provider is busy (a 503) or down, the call is retried once, then tried on a backup model, then handed to the rules. The app keeps working either way.
- Every decision in the audit log says which engine made it: `rules`, `llm`, or `llm+rules`.

Anything that can't be turned into a fact is never silently dropped. It's listed in the Review tab with the reason.

## Running it

Needs Python 3.10 or newer.

```bash
git clone https://github.com/bhavyasraghu/memorymesh.git
cd memorymesh
pip install -r requirements.txt

streamlit run app.py     # the app
python demo.py           # the same scenario in the terminal
python eval.py           # the benchmark
pytest -q                # 32 tests
```

The app works without a key. To use an LLM, pick **LLM key** in the sidebar and paste one. Gemini and Groq both have free keys:

| Provider | Key starts with | Get one |
|---|---|---|
| Gemini (free) | `AIza` | https://aistudio.google.com/apikey |
| Groq (free) | `gsk_` | https://console.groq.com/keys |
| OpenRouter (free models available) | `sk-or-` | https://openrouter.ai/keys |
| Claude | `sk-ant-` | https://console.anthropic.com |
| OpenAI | `sk-` | https://platform.openai.com/api-keys |
| Ollama | no key | runs locally, e.g. `ollama pull gemma3` |

You can also put the key in a `.env` file (copy `.env.example`) or set `LLM_API_KEY` in your environment, then run `python demo.py --llm` or `python eval.py --llm`. To pin a specific model, use **Model settings** in the sidebar or set `LLM_MODEL`.

There's also a notebook, `MemoryMesh_demo.ipynb`, that runs the demo and the benchmark with saved outputs, so you can see the results on GitHub without running anything. It works locally, on Colab or on Kaggle.

## Using the app

- **Add a fact.** Type something, choose who said it and when, and see what the memory decided and why. **↩ Undo** takes back the last change.
- **Map.** The memory graph. Green is current, grey is history, red was rejected, orange needs review. Edges show what replaced, refined, contradicts or depends on what.
- **History.** The timeline for one subject and attribute, plus a date picker that shows everything the memory believed on that day.
- **Ask.** Ask a question, optionally as of an earlier date or for a specific context. The facts used for the answer are shown underneath.
- **Review.** Facts that need checking, things that couldn't be understood, the full decision log, and deleting a fact.

The sidebar has the guided demo (**Next step** / **Run all**), source reliability settings, and download/upload of the memory as JSON.

## Project layout

```
memorymesh/
  models.py      Memory, Fact, Decision, Status, DecisionRecord
  extractor.py   text → facts (LLM, or rules offline)
  engine.py      the conflict decision: rules, plus the LLM decider and its checks
  mesh.py        the memory graph, temporal queries, dependencies, retrieval, save/load
  llm.py         LLM clients (Gemini SDK and any OpenAI-compatible API), retries and fallback
  scenario.py    the demo messages
  benchmark.py   labelled streams and questions for eval.py
app.py           Streamlit app
demo.py          terminal demo
eval.py          benchmark against the three baselines
tests/           pytest suite, including the LLM path against a fake model server
```

## Limitations

- The offline extractor is pattern-based. It's fine for the demo and for short factual statements, but real conversations need the LLM mode. When it isn't sure what a sentence is about, it refuses to guess rather than store something wrong.
- Source reliability is a fixed table. A better version would learn it from how often each source ends up being contradicted.
- Retrieval uses TF-IDF. Swapping in sentence embeddings would only mean changing `text_similarity` in `mesh.py`.
- Memory is saved as a JSON file. For anything bigger, a graph database like Neo4j would be the obvious next step.
