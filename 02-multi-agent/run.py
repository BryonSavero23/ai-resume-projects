"""Run the multi-agent pipeline and watch each agent work.

    python 02-multi-agent/run.py "I'm pregnant, my boss wants me to work Sundays and hasn't paid overtime"
    python 02-multi-agent/run.py            # interactive
    python 02-multi-agent/run.py --graph    # print the graph as Mermaid
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from graph import app  # noqa: E402


def run(question: str) -> dict:
    t0, final = time.time(), {"question": question}
    print(f"\nQuestion: {question}\n")
    # stream_mode="updates" yields {node_name: update} as each node finishes
    for step in app.stream({"question": question}, stream_mode="updates"):
        for node, update in step.items():
            for line in (update or {}).get("trace", []):
                print("  " + line)
            for k, v in (update or {}).items():
                final[k] = final.get(k, []) + v if k in ("findings", "trace") else v
    v = final.get("verdict", {})
    print("\n" + "=" * 70)
    print(final.get("draft", "(no answer)"))
    if not v.get("pass", True):
        print(f"\n⚠ Reviewer still had concerns: {v.get('issues')}")
    cited = sorted({s for f in final.get("findings", []) for s in f["sections"]})
    print(f"\n[{time.time() - t0:.0f}s total | {len(final.get('findings', []))} workers | "
          f"{final.get('attempts', 0)} draft(s) | sections searched: {', '.join(cited)}]")
    return final


if __name__ == "__main__":
    if "--graph" in sys.argv:
        print(app.get_graph().draw_mermaid())
        sys.exit()
    qs = sys.argv[1:] or iter(lambda: input("\nQuestion (blank to quit): ").strip(), "")
    for q in qs:
        run(q)
