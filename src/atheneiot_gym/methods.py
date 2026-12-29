"""Interpolation methods: predict the population on a day between two snapshots.

Each method takes the snapshots before and after the target day (x at t0, y at t1)
and the fraction s = (t - t0) / (t1 - t0), and returns predicted cells. All of
them are built on atheneiot.

    hold        the earlier snapshot, unchanged (no-movement baseline)
    mean_shift  the earlier snapshot translated by s times the change in mean
    gaussian    Bures-Wasserstein geodesic between Gaussian fits (one mode only)
    ot          balanced entropic OT, McCann displacement interpolation    [eps]
    uot         unbalanced entropic OT: mass may be created or destroyed     [eps, rho]
    bridge      Schrodinger bridge: entropic OT coupling plus Brownian-bridge
                noise of volatility sigma                                     [sigma]

Mass on the target day is interpolated geometrically from the two neighbours
unless the caller gives it.
"""
from __future__ import annotations

import numpy as np
import atheneiot as aot

DEFAULTS = {
    "hold": {}, "mean_shift": {}, "gaussian": {},
    "ot": {"eps": 0.01}, "uot": {"eps": 0.01, "rho": 1.0}, "bridge": {"sigma": 0.1},
}
GRIDS = {
    "hold": [{}], "mean_shift": [{}], "gaussian": [{}],
    "ot": [{"eps": e} for e in (0.005, 0.02)],
    "uot": [{"eps": 0.01, "rho": r} for r in (0.3, 1.0, 5.0)],
    "bridge": [{"sigma": s} for s in (0.05, 0.15, 0.3)],
}


def _sample_plan(x, y, P, s, n, rng, noise=0.0, dt=1.0):
    flat = P.ravel() / P.sum()
    k = rng.choice(flat.size, size=n, p=flat)
    i, j = np.unravel_index(k, P.shape)
    pts = (1 - s) * x[i] + s * y[j]
    if noise > 0:
        pts = pts + noise * np.sqrt(s * (1 - s) * dt) * rng.normal(size=pts.shape)
    return pts


def interpolate(method: str, x, y, s: float, params: dict | None = None,
                mx: float = 1.0, my: float = 1.0, n: int = 500, rng=0, dt: float = 1.0):
    """Predicted cells (n, d) at fraction s between snapshots x and y.
    mx, my: total masses of the two snapshots (used by uot)."""
    rng = np.random.default_rng(rng)
    p = {**DEFAULTS[method], **(params or {})}
    x, y = np.asarray(x, float), np.asarray(y, float)
    if method == "hold":
        return x[rng.choice(len(x), n)]
    if method == "mean_shift":
        return x[rng.choice(len(x), n)] + s * (y.mean(0) - x.mean(0))
    if method == "gaussian":
        mt = (1 - s) * x.mean(0) + s * y.mean(0)
        Sx, Sy = np.cov(x.T), np.cov(y.T)
        A, _ = aot.gaussian_map(x.mean(0), Sx, y.mean(0), Sy)
        At = (1 - s) * np.eye(len(A)) + s * A
        St = At @ Sx @ At.T
        return rng.multivariate_normal(mt, St, size=n)
    M = aot.sqeuclidean(x, y)
    scale = float(np.median(M)) or 1.0
    a, b = aot.uniform(len(x)), aot.uniform(len(y))
    if method == "ot":
        P = aot.sinkhorn(a, b, M / scale, float(p["eps"]), max_iter=800, tol=1e-6).plan
        return _sample_plan(x, y, P, s, n, rng)
    if method == "uot":
        P = aot.sinkhorn_unbalanced(a * mx, b * my, M / scale, float(p["eps"]), float(p["rho"]),
                                    max_iter=800, tol=1e-6).plan
        return _sample_plan(x, y, P, s, n, rng)
    if method == "bridge":
        sig = float(p["sigma"])
        eps = max(sig**2 * dt, 1e-4) / scale * 2  # entropic OT with cost |x-y|^2/2 and eps = sigma^2 dt
        P = aot.sinkhorn(a, b, M / scale, eps, max_iter=800, tol=1e-6).plan
        return _sample_plan(x, y, P, s, n, rng, noise=sig, dt=dt)
    raise ValueError(f"unknown method {method!r}")


def divergence(pred, truth, n: int = 500) -> float:
    """Energy distance between two point clouds (both subsampled to n):

        E(P, Q) = 2 E|X - Y| - E|X - X'| - E|Y - Y'|,

    a metric on distributions and the large-eps limit of the Sinkhorn divergence
    (Feydy et al. 2019). Closed form, so scoring and cross-validation stay cheap."""
    r = np.random.default_rng(0)
    pred = np.asarray(pred, float)[r.choice(len(pred), min(n, len(pred)), replace=False)]
    truth = np.asarray(truth, float)[r.choice(len(truth), min(n, len(truth)), replace=False)]
    xy = aot.euclidean(pred, truth).mean()
    xx = aot.euclidean(pred, pred).mean()
    yy = aot.euclidean(truth, truth).mean()
    return max(0.0, float(2 * xy - xx - yy))
