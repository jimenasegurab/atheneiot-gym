"""The agent environment: reconstruct a hidden day of a cell-population time course.

An episode is one time course with one interior day hidden. The agent inspects the
observed snapshots, may cross-validate interpolation methods on observed days, and
must call `submit` once with a method, its parameters and the predicted total mass.
Every call is recorded in the episode trace.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field

import numpy as np

from .methods import DEFAULTS, divergence
from .scoring import predict, score, validate
from .sim import Course, make_course

SYSTEM_PROMPT = """You are a computational biologist reconstructing a cell population on a day that
was not measured. Cells live in a 2-D cell-state space and are measured destructively
on the other days (a snapshot of cells plus a total-mass count). Populations move,
spread, split into branches, and divide or die at rates that can differ between
subpopulations.

Interpolation methods (all optimal-transport based except the first three):
  hold        the earlier snapshot, unchanged
  mean_shift  the earlier snapshot translated toward the later one
  gaussian    Bures-Wasserstein geodesic between Gaussian fits (one mode only)
  ot          balanced entropic OT displacement interpolation       params: eps
  uot         unbalanced entropic OT, mass can be created/destroyed  params: eps, rho
  bridge      Schrodinger bridge (OT plus Brownian noise)            params: sigma

Use cross_validate to score a method on observed days, without seeing the hidden one.
Then call submit exactly once with method, params and mass (total mass on the hidden day).
"""

TOOLS = [
    {"name": "get_overview", "description": "Observed days, the hidden day, cells per snapshot.",
     "parameters": {"type": "object", "properties": {}}},
    {"name": "get_snapshot", "description": "Summary of one observed day: total mass, mean, covariance, per-feature percentiles and a bimodality coefficient per feature (above 0.555 suggests two modes).",
     "parameters": {"type": "object", "properties": {"day": {"type": "number"}}, "required": ["day"]}},
    {"name": "cross_validate", "description": "Hide each usable observed interior day in turn, reconstruct it with the method from its neighbours, and report the score exp(-S/S_hold) (1 = exact, 0.37 = no better than not moving).",
     "parameters": {"type": "object", "properties": {
         "method": {"type": "string", "enum": list(DEFAULTS)},
         "params": {"type": "object", "description": "eps (ot, uot), rho (uot), sigma (bridge)"}},
         "required": ["method"]}},
    {"name": "submit", "description": "Submit the reconstruction of the hidden day. Ends the episode.",
     "parameters": {"type": "object", "properties": {
         "method": {"type": "string", "enum": list(DEFAULTS)},
         "params": {"type": "object"}, "mass": {"type": "number"}, "rationale": {"type": "string"}},
         "required": ["method", "mass"]}},
]


def _bimodality(v):
    v = np.asarray(v, float)
    n = len(v)
    m = v - v.mean()
    s2 = (m**2).mean()
    g = (m**3).mean() / s2**1.5
    k = (m**4).mean() / s2**2 - 3
    return float((g**2 + 1) / (k + 3 * (n - 1) ** 2 / ((n - 2) * (n - 3))))


def cv_folds(course: Course) -> list[float]:
    """Observed interior days that still have observed neighbours on both sides
    once the hidden day is excluded."""
    obs = course.observed_days
    return [d for d in obs if any(o < d for o in obs) and any(o > d for o in obs)]


_FOLD_REF: dict = {}


def cross_validation(course: Course, method: str, params: dict | None) -> dict:
    folds = []
    for d in cv_folds(course):
        obs = [o for o in course.observed_days if o != d]
        t0 = max(o for o in obs if o < d)
        pred = predict(course, method, params, day=d)
        S = divergence(pred, course.snapshots[d])
        key = (course.seed, course.hidden_day, d)
        if key not in _FOLD_REF:
            _FOLD_REF[key] = max(divergence(course.snapshots[t0], course.snapshots[d]), 1e-9)
        S_ref = _FOLD_REF[key]
        folds.append({"day": d, "score": round(math.exp(-S / S_ref), 4)})
    return {"method": method, "params": params or {}, "folds": folds,
            "cv_score": round(float(np.mean([f["score"] for f in folds])), 4)}


@dataclass
class Episode:
    seed: int
    regime: str | None = None
    max_calls: int = 14
    course: Course = field(init=False)
    trace: list = field(default_factory=list, init=False)
    done: bool = field(default=False, init=False)
    result: dict | None = field(default=None, init=False)

    def __post_init__(self):
        self.course = make_course(self.seed, self.regime)

    @property
    def prompt(self) -> str:
        return (f"Time course {self.seed:04d}: day {self.course.hidden_day:g} was not measured. "
                "Reconstruct the population on that day.")

    def get_overview(self):
        c = self.course
        return {"observed_days": c.observed_days, "hidden_day": c.hidden_day,
                "cells_per_snapshot": len(next(iter(c.snapshots.values()))),
                "cross_validation_days": cv_folds(c)}

    def get_snapshot(self, day):
        c = self.course
        d = min(c.observed_days, key=lambda o: abs(o - float(day)))
        x = c.snapshots[d]
        pct = np.percentile(x, [10, 50, 90], axis=0)
        return {"day": d, "mass": round(c.masses[d], 4),
                "mean": np.round(x.mean(0), 3).tolist(), "cov": np.round(np.cov(x.T), 4).tolist(),
                "p10": np.round(pct[0], 3).tolist(), "p50": np.round(pct[1], 3).tolist(),
                "p90": np.round(pct[2], 3).tolist(),
                "bimodality": [round(_bimodality(x[:, k]), 3) for k in range(x.shape[1])]}

    def cross_validate(self, method, params=None):
        if method not in DEFAULTS:
            return {"error": f"unknown method {method!r}; choose from {list(DEFAULTS)}"}
        err = validate({"method": method, "params": params or {}, "mass": 1.0})
        if err:
            return {"error": err}
        return cross_validation(self.course, method, params)

    def submit(self, method, mass, params=None, rationale=""):
        sub = {"method": method, "params": params or {}, "mass": mass}
        err = validate(sub)
        if err:
            return {"error": err}
        self.done = True
        self.result = score(sub, self.course)
        return {"accepted": True}

    def call(self, name: str, args: dict | None = None) -> dict:
        args = args or {}
        t0 = time.time()
        if self.done:
            out = {"error": "episode is over"}
        elif len([e for e in self.trace if e["type"] == "tool"]) >= self.max_calls and name != "submit":
            out = {"error": f"tool budget of {self.max_calls} calls used; call submit"}
        elif name not in {t["name"] for t in TOOLS}:
            out = {"error": f"unknown tool {name!r}"}
        else:
            try:
                out = getattr(self, name)(**args)
            except TypeError as e:
                out = {"error": f"bad arguments: {e}"}
        self.trace.append({"type": "tool", "name": name, "args": args, "result": out,
                           "seconds": round(time.time() - t0, 3)})
        return out

    def record(self, **entry):
        self.trace.append({"type": "note", **entry})

    def summary(self) -> dict:
        sub = next((e["args"] for e in reversed(self.trace)
                    if e["type"] == "tool" and e["name"] == "submit" and e["result"].get("accepted")), None)
        return {"seed": self.seed, "regime": self.course.regime, "hidden_day": self.course.hidden_day,
                "truth_mass": self.course.truth_mass, "submission": sub,
                "result": self.result or {"reward": 0.0, "valid": False, "error": "no submission"},
                "n_calls": len([e for e in self.trace if e["type"] == "tool"]), "trace": self.trace}


def dumps(obj) -> str:
    return json.dumps(obj, default=lambda o: float(o) if isinstance(o, np.floating) else str(o))
