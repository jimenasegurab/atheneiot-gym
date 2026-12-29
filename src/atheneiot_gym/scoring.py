"""Verifiable reward for a held-out-day reconstruction.

A submission names a method and its parameters, plus the predicted total mass.
The environment runs the method between the two snapshots around the hidden day
and compares the predicted cells with a large sample of the true population.

    reward = 0.7 * state + 0.3 * mass
    state  = exp(-S(pred, truth) / S_ref)
    mass   = exp(-|log(mass_pred / mass_true)| / 0.1)

S is the energy distance (the large-eps limit of the Sinkhorn divergence) and S_ref the divergence of the
no-movement baseline (the earlier snapshot) from the truth, so state = e^-1 ≈ 0.37
means "no better than not moving" and 1 means exact.
"""
from __future__ import annotations

import math

import numpy as np

from .methods import DEFAULTS, divergence, interpolate
from .sim import Course

W_STATE, W_MASS = 0.7, 0.3


def neighbours(course: Course, day: float):
    obs = course.observed_days
    t0 = max(d for d in obs if d < day)
    t1 = min(d for d in obs if d > day)
    return t0, t1


def predict(course: Course, method: str, params: dict | None, day: float | None = None,
            exclude: float | None = None, n: int = 500):
    """Predicted cells on `day` (default: the hidden day) from its observed neighbours.
    `exclude` drops one more observed day, for cross-validation."""
    day = course.hidden_day if day is None else day
    obs = [d for d in course.observed_days if d != exclude and d != day]
    t0, t1 = max(d for d in obs if d < day), min(d for d in obs if d > day)
    s = (day - t0) / (t1 - t0)
    return interpolate(method, course.snapshots[t0], course.snapshots[t1], s, params,
                       course.masses[t0], course.masses[t1], n=n, rng=course.seed, dt=t1 - t0)


def validate(sub: dict) -> str | None:
    if sub.get("method") not in DEFAULTS:
        return f"method must be one of {list(DEFAULTS)}"
    try:
        m = float(sub["mass"])
    except (KeyError, TypeError, ValueError):
        return "mass must be a number"
    if not m > 0:
        return "mass must be positive"
    params = sub.get("params") or {}
    if not isinstance(params, dict) or any(k not in DEFAULTS[sub["method"]] for k in params):
        return f"params for {sub.get('method')} may only set {list(DEFAULTS.get(sub.get('method'), {}))}"
    try:
        if any(float(v) <= 0 for v in params.values()):
            return "parameters must be positive"
    except (TypeError, ValueError):
        return "parameters must be numbers"
    return None


_REF: dict = {}


def _ref(course: Course) -> float:
    """Divergence of the no-movement baseline from the truth (cached per course)."""
    key = (course.seed, course.regime, course.hidden_day)
    if key not in _REF:
        t0, _ = neighbours(course, course.hidden_day)
        _REF[key] = divergence(course.snapshots[t0], course.truth_cells)
    return _REF[key]


def score(sub: dict, course: Course) -> dict:
    err = validate(sub)
    if err:
        return {"reward": 0.0, "valid": False, "error": err}
    pred = predict(course, sub["method"], sub.get("params"))
    t0, _ = neighbours(course, course.hidden_day)
    S = divergence(pred, course.truth_cells)
    S_ref = max(_ref(course), 1e-6)
    state = math.exp(-S / S_ref)
    log_mass_err = math.log(float(sub["mass"]) / course.truth_mass)
    mass = math.exp(-abs(log_mass_err) / 0.1)
    spread = float(np.trace(np.cov(pred.T)) / np.trace(np.cov(course.truth_cells.T)))
    return {"reward": W_STATE * state + W_MASS * mass, "valid": True, "state": state, "mass": mass,
            "divergence": S, "divergence_ref": S_ref, "log_mass_error": log_mass_err, "spread_ratio": spread}
