"""Run the listing pipeline on a product file.

Usage:
    python run.py examples/silver_crescent_ring.json
    python run.py examples/silver_crescent_ring.json --chaos 0.3   # simulate failures
    python run.py --graph                                         # print the graph (Mermaid)
"""
import argparse
import json
import os
import time
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("product", nargs="?", default="examples/silver_crescent_ring.json")
    parser.add_argument("--chaos", type=float, default=0.0,
                        help="share of model calls to fail on purpose (0-1)")
    parser.add_argument("--graph", action="store_true", help="print the graph and exit")
    args = parser.parse_args()

    os.environ["CHAOS_RATE"] = str(args.chaos)  # read when agents.llm is imported
    from agents.graph import build_graph

    app = build_graph()
    if args.graph:
        print(app.get_graph().draw_mermaid())
        return

    product = json.loads(Path(args.product).read_text(encoding="utf-8"))
    print(f"Product: {product['name']}  (chaos={args.chaos})\n")

    start = time.time()
    final_state = {}
    # stream() shows each node as it finishes, so you can watch the agents work.
    for step in app.stream({"product": product}, stream_mode="updates"):
        for node, update in step.items():
            if node == "planner":
                print(f"[planner] round {update['round']} angles: {update['plan']['angles']}")
            elif node == "writer":
                for d in update.get("drafts", []):
                    status = "ok" if not d["problems"] else f"{len(d['problems'])} problems"
                    print(f"[writer]  '{d['angle']}' -> {status} after {d['attempts']} attempt(s)")
            elif node == "judge" and update.get("best"):
                b = update["best"]
                print(f"[judge]   best: '{b['angle']}' scored {b['score']}/10")
            for f in update.get("failures", []) or []:
                print(f"  ! {f['node']} failed: {f['error'][:80]} -> {f['action']}")
            if node == "finalize":
                final_state = update["result"]

    elapsed = time.time() - start
    print(f"\nStatus: {final_state['status']}  ·  rounds: {final_state['rounds']}  ·  "
          f"failures handled: {len(final_state['failures'])}  ·  {elapsed:.1f}s")
    best = final_state.get("best")
    if best:
        print(f"\nTITLE: {best['listing']['title']}\n")
        print(best["listing"]["description"])
        print(f"\nTAGS: {', '.join(best['listing']['tags'])}")

    out = Path("output") / f"{Path(args.product).stem}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(final_state, indent=2), encoding="utf-8")
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
