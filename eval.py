"""Benchmark MemoryMesh against three common memory designs.

    python eval.py            # offline rule engine
    python eval.py --llm      # use an LLM (set LLM_API_KEY, GEMINI_API_KEY, GROQ_API_KEY, ...)

Baselines (all use the same extractor and the same retriever, so the only
difference is how memory is *managed*):
  1. Vector store       - append every fact, answer with the most similar one
  2. Vector + recency   - top-3 most similar, answer with the most recently observed
  3. Key-value (LWW)    - one slot per subject+attribute, last write wins
"""
import argparse
import json
from pathlib import Path

from memorymesh.benchmark import DECISION_STREAMS, QUESTIONS
from memorymesh.extractor import rule_extract
from memorymesh.llm import make_llm
from memorymesh.mesh import MemoryMesh, memory_document, text_similarity


class VectorStore:
    def __init__(self, recency=False):
        self.items, self.recency = [], recency

    def ingest(self, text, source, observed):
        for f in rule_extract(text):
            if not f.negated:
                self.items.append((f, observed or f.valid_from))

    def ask(self, q, as_of=None):  # baselines have no notion of time
        if not self.items:
            return None
        sims = text_similarity(q, [memory_document(f.subject, f.attribute, f.value, f.text) for f, _ in self.items])
        ranked = sorted(zip(sims, range(len(self.items))), reverse=True)
        if self.recency:
            top = [self.items[i] for s, i in ranked[:3] if s > 0]
            return max(top, key=lambda x: x[1])[0].value if top else None
        return self.items[ranked[0][1]][0].value if ranked[0][0] > 0 else None


class KeyValueLWW:
    def __init__(self):
        self.slots = {}

    def ingest(self, text, source, observed):
        for f in rule_extract(text):
            key = (f.subject, f.attribute)
            if f.negated:
                self.slots.pop(key, None)
            else:
                self.slots[key] = f   # last write wins

    def ask(self, q, as_of=None):
        if not self.slots:
            return None
        fs = list(self.slots.values())
        sims = text_similarity(q, [memory_document(f.subject, f.attribute, f.value, f.text) for f in fs])
        best = max(range(len(fs)), key=lambda i: sims[i])
        return fs[best].value if sims[best] > 0 else None


def run(use_llm=False):
    llm = make_llm() if use_llm else None
    mesh = MemoryMesh(llm=llm)
    systems = {"Vector store": VectorStore(), "Vector + recency": VectorStore(recency=True),
               "Key-value (last write wins)": KeyValueLWW()}

    # ---- decision accuracy
    decision_rows, correct, total = [], 0, 0
    for stream, steps in DECISION_STREAMS.items():
        for text, src, obs, expected in steps:
            recs = mesh.ingest(text, source=src, observed_at=obs)
            got = recs[0].decision.value if recs else "NONE"
            ok = got == expected
            correct += ok
            total += 1
            decision_rows.append({"stream": stream, "input": text, "source": src,
                                  "expected": expected, "got": got, "ok": ok})
            for s in systems.values():
                s.ingest(text, src, obs)

    # ---- question answering
    qa = {name: 0 for name in ["MemoryMesh", *systems]}
    qa_rows = []
    for q, as_of, expected in QUESTIONS:
        hits = mesh.retrieve(q, as_of=as_of)
        row = {"question": q + (f" (as of {as_of})" if as_of else ""), "expected": expected,
               "MemoryMesh": hits[0][0].value if hits else None}
        for name, s in systems.items():
            row[name] = s.ask(q, as_of)
        for name in qa:
            qa[name] += row[name] == expected
        qa_rows.append(row)

    return {"decision_accuracy": correct / total, "decisions_correct": correct, "decisions_total": total,
            "qa_accuracy": {k: v / len(QUESTIONS) for k, v in qa.items()}, "qa_total": len(QUESTIONS),
            "decision_rows": decision_rows, "qa_rows": qa_rows,
            "engine": "llm" if mesh.use_llm else "rules"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", action="store_true")
    args = ap.parse_args()
    r = run(args.llm)

    print(f"\nEngine: {r['engine']}")
    print(f"\nCONFLICT DECISIONS: {r['decisions_correct']}/{r['decisions_total']} "
          f"correct ({r['decision_accuracy']:.0%})")
    for row in r["decision_rows"]:
        if not row["ok"]:
            print(f"  ✗ {row['input']!r}: expected {row['expected']}, got {row['got']}")

    print(f"\nQUESTION ANSWERING ({r['qa_total']} questions: current, context, time-travel)")
    for name, acc in sorted(r["qa_accuracy"].items(), key=lambda x: -x[1]):
        print(f"  {name:<28} {acc:6.0%}  {'█' * round(acc * 30)}")

    print("\nPer question:")
    names = list(r["qa_accuracy"])
    for row in r["qa_rows"]:
        marks = " ".join("✓" if row[n] == row["expected"] else "✗" for n in names)
        print(f"  {marks}  {row['question']}  → {row['expected']}")
    print("  (columns: " + ", ".join(names) + ")")

    Path("data").mkdir(exist_ok=True)
    Path("data/benchmark_results.json").write_text(json.dumps(r, indent=2))
    print("\nSaved data/benchmark_results.json")


if __name__ == "__main__":
    main()
