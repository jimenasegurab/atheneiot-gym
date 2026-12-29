"""Evaluate fixed methods and agents, with confidence intervals and failure attribution.

    python -m atheneiot_gym.evaluate --seeds 0-99 --out results/
    python -m atheneiot_gym.evaluate --models --traces results/traces_scripted.jsonl --out results/

Fixed methods use their default parameters and geometric mass interpolation.
`best_in_hindsight` picks, per course, the grid configuration with the highest true
state score: the ceiling for any policy that selects among these methods.

Failure labels per episode:
    wrong_geometry   state score below 0.6
    mass_error       predicted mass off by more than 10%
    oversmoothed     predicted spread more than 1.3x the true spread
    undersmoothed    predicted spread less than 0.75x the true spread
    selection_regret state score more than 0.1 below best_in_hindsight (needs it in the run)
"""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .agent import geometric_mass, parse_seeds
from .env import Episode
from .methods import DEFAULTS, GRIDS
from .scoring import score
from .sim import REGIMES

FIXED = list(DEFAULTS)


def _eval_one(args):
    name, seed = args
    ep = Episode(seed)
    m = geometric_mass(ep)
    if name == "best_in_hindsight":
        best = None
        for method, grid in GRIDS.items():
            for params in grid:
                r = score({"method": method, "params": params, "mass": m}, ep.course)
                if best is None or r["state"] > best[0]["state"]:
                    best = (r, {"method": method, "params": params, "mass": m})
        res, sub = best
    else:
        sub = {"method": name, "params": {}, "mass": m}
        res = score(sub, ep.course)
    return {"agent": name, "seed": seed, "regime": ep.course.regime, "hidden_day": ep.course.hidden_day,
            "truth_mass": ep.course.truth_mass, "submission": sub, "result": res}


def failure_labels(rec, hindsight=None) -> list[str]:
    r = rec["result"]
    if not r.get("valid"):
        return ["invalid"]
    labels = []
    if r["state"] < 0.6:
        labels.append("wrong_geometry")
    if abs(r["log_mass_error"]) > np.log(1.1):
        labels.append("mass_error")
    if r["spread_ratio"] > 1.3:
        labels.append("oversmoothed")
    if r["spread_ratio"] < 0.75:
        labels.append("undersmoothed")
    if hindsight is not None and r["state"] < hindsight - 0.1:
        labels.append("selection_regret")
    return labels


def ci95(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return (float(x.mean()) if len(x) else float("nan")), 0.0
    b = np.random.default_rng(0).choice(x, size=(2000, len(x))).mean(1)
    return float(x.mean()), float((np.quantile(b, 0.975) - np.quantile(b, 0.025)) / 2)


def report(records, path):
    by = defaultdict(list)
    for r in records:
        by[r["agent"]].append(r)
    hind = {r["seed"]: r["result"]["state"] for r in by.get("best_in_hindsight", [])}
    agents = sorted(by, key=lambda a: -np.mean([r["result"]["reward"] for r in by[a]]))
    L = ["# AtheneiOT-Gym evaluation", "",
         f"{len({r['seed'] for r in records})} time courses, {len(REGIMES)} regimes, reward in [0, 1] (mean ± 95% bootstrap CI).", "",
         "## Reward by regime", "", "| agent | all | " + " | ".join(REGIMES) + " |", "|---|---|" + "---|" * len(REGIMES)]
    for a in agents:
        cells = ["%.3f ± %.3f" % ci95([r["result"]["reward"] for r in by[a]])]
        cells += ["%.3f ± %.3f" % ci95([r["result"]["reward"] for r in by[a] if r["regime"] == g]) for g in REGIMES]
        L.append(f"| {a} | " + " | ".join(cells) + " |")
    L += ["", "## State score by regime (exp(-S/S_hold); 0.37 = no better than not moving)", "",
          "| agent | " + " | ".join(REGIMES) + " |", "|---|" + "---|" * len(REGIMES)]
    for a in agents:
        cells = []
        for g in REGIMES:
            v = [r["result"]["state"] for r in by[a] if r["regime"] == g and r["result"].get("valid")]
            cells.append(f"{np.mean(v):.3f}" if v else "–")
        L.append(f"| {a} | " + " | ".join(cells) + " |")
    L += ["", "## Failures", "", "Share of episodes with each label.", "",
          "| agent | wrong_geometry | mass_error | oversmoothed | undersmoothed | selection_regret |", "|---|---|---|---|---|---|"]
    for a in agents:
        labs = [failure_labels(r, hind.get(r["seed"])) for r in by[a]]
        L.append(f"| {a} | " + " | ".join(f"{np.mean([k in l for l in labs]):.0%}" for k in
                                        ("wrong_geometry", "mass_error", "oversmoothed", "undersmoothed", "selection_regret")) + " |")
    chosen = [r for a in agents if a.startswith("scripted") or a not in FIXED + ["best_in_hindsight"] for r in by[a]]
    if chosen:
        L += ["", "## Methods chosen by agents, by regime", "", "| agent | regime | choices |", "|---|---|---|"]
        for a in agents:
            if a in FIXED or a == "best_in_hindsight":
                continue
            for g in REGIMES:
                ch = defaultdict(int)
                for r in by[a]:
                    if r["regime"] == g and r["submission"]:
                        ch[r["submission"]["method"]] += 1
                L.append(f"| {a} | {g} | " + ", ".join(f"{k} {v}" for k, v in sorted(ch.items(), key=lambda kv: -kv[1])) + " |")
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description="Evaluate AtheneiOT-Gym methods and agent traces")
    ap.add_argument("--seeds", default="0-99")
    ap.add_argument("--models", nargs="*", default=FIXED + ["best_in_hindsight"])
    ap.add_argument("--traces", nargs="*", default=[])
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cache = os.path.join(a.out, "baselines.jsonl")
    records = []
    if a.models:
        jobs = [(m, s) for m in a.models for s in parse_seeds(a.seeds)]
        with ProcessPoolExecutor(a.workers) as ex, open(cache, "w") as f:
            for rec in ex.map(_eval_one, jobs, chunksize=1):
                records.append(rec)
                f.write(json.dumps(rec) + "\n"); f.flush()
    elif os.path.exists(cache):
        records = [json.loads(l) for l in open(cache)]
    for t in a.traces:
        records += [json.loads(l) for l in open(t)]
    print(report(records, os.path.join(a.out, "report.md")))


if __name__ == "__main__":
    main()
