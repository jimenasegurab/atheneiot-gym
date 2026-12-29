"""Procedural time courses of cell populations with a held-out day.

A population of weighted particles evolves in a 2-D cell-state space by a
drift-diffusion-growth process,

    dX = b(X, t) dt + sigma dW,       d log w = g(X, t) dt,

and is observed on days 0-4 through destructive snapshots (n cells resampled by
weight) and a noisy total-mass count. One interior day is hidden; the task is to
reconstruct the population on that day: its distribution over cell states and its
total mass. Four regimes, hidden from the agent:

    drift          one population moving along a curved path; mass roughly constant
    proliferation  two subpopulations, one dividing much faster than the other
    bifurcation    one population splitting into two branches
    diffusive      a population spreading out under strong noise
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

REGIMES = ("drift", "proliferation", "bifurcation", "diffusive")
DAYS = (0.0, 1.0, 2.0, 3.0, 4.0)
DT = 0.02
N_PARTICLES = 4000


@dataclass
class Course:
    seed: int
    regime: str
    params: dict
    days: tuple
    hidden_day: float
    snapshots: dict          # day -> (n, 2) observed cells (hidden day absent)
    masses: dict             # day -> observed total mass (hidden day absent)
    truth_cells: np.ndarray  # (n_truth, 2) sample of the hidden day
    truth_mass: float

    @property
    def observed_days(self):
        return [d for d in self.days if d != self.hidden_day]


def _drift(regime, p, X, t):
    x, y = X[:, 0], X[:, 1]
    if regime == "drift":
        # rotation around a centre plus slow radial pull: a curved path
        cx, cy, w = p["cx"], p["cy"], p["omega"]
        return np.stack([-w * (y - cy) + 0.1 * (cx - x), w * (x - cx) + 0.1 * (cy - y)], 1)
    if regime == "bifurcation":
        # move right; past x0, a pitchfork pushes cells away from y = 0
        gate = 1 / (1 + np.exp(-(x - p["x0"]) / 0.1))
        return np.stack([np.full_like(x, p["v"]), gate * p["k"] * np.tanh(y / 0.05) - (1 - gate) * y], 1)
    return np.zeros_like(X)


def _growth(regime, p, X):
    if regime == "proliferation":
        fast = X[:, 0] > 0
        return np.where(fast, p["g_fast"], p["g_slow"])
    return np.full(len(X), p.get("g", 0.0))


def make_course(seed: int, regime: str | None = None, n_cells: int = 200, n_truth: int = 1000) -> Course:
    rng = np.random.default_rng(seed)
    regime = regime or REGIMES[seed % len(REGIMES)]
    if regime not in REGIMES:
        raise ValueError(f"unknown regime {regime!r}")
    u = lambda lo, hi: float(rng.uniform(lo, hi))
    if regime == "drift":
        p = {"cx": 0.0, "cy": 0.0, "omega": u(0.3, 0.5), "sigma": u(0.03, 0.06), "g": u(0.0, 0.1)}
        X = rng.normal([1.0, 0.0], 0.15, size=(N_PARTICLES, 2))
    elif regime == "proliferation":
        p = {"g_fast": u(0.4, 0.7), "g_slow": u(-0.1, 0.1), "sigma": u(0.03, 0.06)}
        X = np.where((rng.random(N_PARTICLES) < 0.5)[:, None],
                     rng.normal([0.6, 0.0], 0.15, size=(N_PARTICLES, 2)),
                     rng.normal([-0.6, 0.0], 0.15, size=(N_PARTICLES, 2)))
    elif regime == "bifurcation":
        p = {"v": u(0.35, 0.5), "x0": u(0.3, 0.6), "k": u(0.3, 0.5), "sigma": u(0.03, 0.05), "g": u(0.05, 0.2)}
        X = rng.normal([0.0, 0.0], 0.1, size=(N_PARTICLES, 2))
    else:
        p = {"sigma": u(0.2, 0.3), "g": u(0.0, 0.2)}
        X = rng.normal([0.0, 0.0], 0.1, size=(N_PARTICLES, 2))
    w = np.full(N_PARTICLES, u(0.5, 1.5) / N_PARTICLES)

    hidden = float(rng.choice([1.0, 2.0, 3.0]))
    snaps, masses = {}, {}
    t, k = 0.0, 0
    truth_cells, truth_mass = None, None
    for day in DAYS:
        while t < day - 1e-9:
            X = X + _drift(regime, p, X, t) * DT + p["sigma"] * np.sqrt(DT) * rng.normal(size=X.shape)
            w = w * np.exp(_growth(regime, p, X) * DT)
            t += DT
        idx = lambda n: rng.choice(N_PARTICLES, size=n, p=w / w.sum())
        if day == hidden:
            truth_cells = X[idx(n_truth)] + rng.normal(0, 0.005, size=(n_truth, 2))
            truth_mass = float(w.sum())
        else:
            snaps[day] = X[idx(n_cells)] + rng.normal(0, 0.005, size=(n_cells, 2))
            masses[day] = float(w.sum() * np.exp(rng.normal(0, 0.03)))
    return Course(seed, regime, p, DAYS, hidden, snaps, masses, truth_cells, truth_mass)
