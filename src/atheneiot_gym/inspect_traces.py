"""Read agent traces episode by episode.

    python -m atheneiot_gym.inspect_traces results/traces_scripted.jsonl
    python -m atheneiot_gym.inspect_traces results/traces_scripted.jsonl --seed 7
    python -m atheneiot_gym.inspect_traces results/traces_scripted.jsonl --worst 5
"""
from __future__ import annotations

import argparse
import json

from .evaluate import failure_labels


def line(rec) -> str:
    r, sub = rec["result"], rec["submission"] or {}
    cv = [(e["args"].get("method"), e["result"].get("cv_score")) for e in rec["trace"]
          if e["type"] == "tool" and e["name"] == "cross_validate"]
    top = sorted([c for c in cv if c[1] is not None], key=lambda c: -c[1])[:3]
    return (f"seed {rec['seed']:4d} {rec['regime']:13s} day {rec['hidden_day']:g}  reward {r['reward']:.3f} "
            f"(state {r.get('state', 0):.2f}, mass {r.get('mass', 0):.2f})  submitted {sub.get('method')} {sub.get('params')}  "
            f"top cv {top}  labels {failure_labels(rec) or ['ok']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("traces")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--worst", type=int)
    a = ap.parse_args()
    recs = [json.loads(l) for l in open(a.traces)]
    if a.seed is not None:
        rec = next(r for r in recs if r["seed"] == a.seed)
        print(line(rec), "\n")
        for e in rec["trace"]:
            print(json.dumps(e, indent=1)[:1500])
        return
    if a.worst:
        recs = sorted(recs, key=lambda r: r["result"]["reward"])[: a.worst]
    for r in recs:
        print(line(r))


if __name__ == "__main__":
    main()
