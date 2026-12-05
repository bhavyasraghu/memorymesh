"""Run the MemoryMesh demo in the terminal.

    python demo.py            # offline rule engine
    LLM_API_KEY=... python demo.py --llm      # any supported provider
"""
import argparse

from memorymesh.llm import make_llm
from memorymesh.mesh import MemoryMesh
from memorymesh.scenario import DEMO_QUERIES, DEMO_STEPS

ICON = {"NEW": "🆕", "REINFORCE": "➕", "REPLACE": "🔁", "MODIFY": "✏️", "COEXIST": "🤝", "REJECT": "⛔", "DELETE": "🗑"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", action="store_true", help="use an LLM (set LLM_API_KEY)")
    ap.add_argument("--save", default="data/demo_memory.json")
    args = ap.parse_args()

    llm = make_llm() if args.llm else None
    if args.llm and not llm.available:
        print("No LLM key found; running with the offline rule engine.\n")
    mesh = MemoryMesh(llm=llm)

    print("=" * 78 + "\nINGESTING CONFLICTING INFORMATION\n" + "=" * 78)
    for text, source, observed, _expected in DEMO_STEPS:
        recs = mesh.ingest(text, source=source, observed_at=observed)
        if not recs:
            print(f"\n❓ NOT STORED ← \"{text}\"  [{source}, {observed}]\n   {mesh.unparsed[-1]['reason']}")
        for r in recs:
            print(f"\n{ICON[r.decision.value]} {r.decision.value:<9} ← \"{text}\"  [{source}, {observed}]")
            print(f"   {r.reason}")
            if r.flagged_ids:
                for fid in r.flagged_ids:
                    print(f"   ⚠️  dependent memory needs review: {mesh.memories[fid].label()}")

    print("\n" + "=" * 78 + "\nTIMELINE: server a · python_version\n" + "=" * 78)
    for m in mesh.timeline("server a", "python_version"):
        print(f"  {m.value:<14} {m.context:<8} {m.valid_from} → {m.valid_to or 'now':<10} "
              f"{m.status.value:<12} conf={m.confidence:.2f}  ({', '.join(m.sources)})")

    print("\n" + "=" * 78 + "\nQUESTIONS\n" + "=" * 78)
    for q, as_of, ctx in DEMO_QUERIES:
        res = mesh.answer(q, as_of=as_of, context=ctx)
        print(f"\nQ: {q}" + (f"   (as of {as_of})" if as_of else ""))
        print(f"A: {res['answer'].replace('**', '')}")

    print("\n", mesh.stats())
    mesh.save(args.save)
    print(f"Saved memory to {args.save}")


if __name__ == "__main__":
    main()
