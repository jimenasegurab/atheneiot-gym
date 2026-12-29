import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from atheneiot_gym import Episode, make_course, score
from atheneiot_gym.agent import LLMAgent, geometric_mass
from atheneiot_gym.env import cv_folds
from atheneiot_gym.methods import DEFAULTS, divergence, interpolate


# --- simulator ---------------------------------------------------------------

def test_courses_are_deterministic():
    a, b = make_course(5), make_course(5)
    assert a.hidden_day == b.hidden_day and np.array_equal(a.truth_cells, b.truth_cells)


def test_hidden_day_is_interior_and_unobserved():
    for s in range(12):
        c = make_course(s)
        assert c.hidden_day in (1.0, 2.0, 3.0) and c.hidden_day not in c.snapshots
        assert len(cv_folds(c)) >= 1


def test_proliferation_grows_one_subpopulation():
    c = next(make_course(s) for s in range(40) if make_course(s).regime == "proliferation")
    first, last = c.snapshots[min(c.snapshots)], c.snapshots[max(c.snapshots)]
    assert np.mean(last[:, 0] > 0) > np.mean(first[:, 0] > 0) + 0.1


# --- methods and divergence --------------------------------------------------

def test_energy_distance_properties():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(300, 2))
    assert divergence(x, x) == pytest.approx(0.0, abs=1e-12)
    assert divergence(x, x + 1.0) > divergence(x, x + 0.2) > 0


def test_ot_interpolates_a_translation():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(150, 2)) * 0.1
    y = x + [2.0, 0.0]
    for m in ("mean_shift", "gaussian", "ot", "bridge"):
        p = interpolate(m, x, y, 0.5, {"sigma": 0.01} if m == "bridge" else None, rng=0)
        assert np.allclose(p.mean(0), [1.0, 0.0], atol=0.05), m


# --- scoring -----------------------------------------------------------------

def test_hold_scores_e_minus_one_on_state():
    c = make_course(2)
    r = score({"method": "hold", "params": {}, "mass": c.truth_mass}, c)
    assert r["state"] == pytest.approx(math.exp(-1), rel=0.05) and r["mass"] == pytest.approx(1.0)


def test_invalid_submissions():
    c = make_course(2)
    assert score({"method": "magic", "mass": 1.0}, c)["reward"] == 0.0
    assert score({"method": "ot", "params": {"rho": 1.0}, "mass": 1.0}, c)["reward"] == 0.0
    assert score({"method": "ot", "mass": -1.0}, c)["reward"] == 0.0


# --- environment ---------------------------------------------------------------

def test_episode_flow_and_budget():
    ep = Episode(0, max_calls=2)
    assert ep.call("get_overview")["hidden_day"] == ep.course.hidden_day
    assert "cv_score" in ep.call("cross_validate", {"method": "mean_shift"})
    assert "error" in ep.call("get_snapshot", {"day": 0})
    assert ep.call("submit", {"method": "ot", "mass": geometric_mass(ep)})["accepted"]
    assert ep.summary()["result"]["valid"] and "error" in ep.call("get_overview")


def test_llm_agent_with_fake_client():
    steps = iter([
        [("get_overview", {})],
        [("cross_validate", {"method": "ot", "params": {"eps": 0.02}})],
        [("submit", {"method": "ot", "params": {"eps": 0.02}, "mass": 1.0})],
    ])

    def create(**kw):
        tcs = [SimpleNamespace(id=f"c{i}", function=SimpleNamespace(name=n, arguments=json.dumps(a)))
               for i, (n, a) in enumerate(next(steps))]
        msg = SimpleNamespace(content=None, tool_calls=tcs,
                              model_dump=lambda **_: {"role": "assistant", "tool_calls": []})
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])

    agent = LLMAgent.__new__(LLMAgent)
    agent.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    agent.model, agent.temperature, agent.max_turns, agent.name = "fake", 0.0, 5, "fake"
    rec = agent.run(Episode(3))
    assert [e["name"] for e in rec["trace"] if e["type"] == "tool"] == ["get_overview", "cross_validate", "submit"]
    assert rec["result"]["valid"]


def test_every_method_runs():
    c = make_course(1)
    for m in DEFAULTS:
        assert score({"method": m, "params": {}, "mass": 1.0}, c)["valid"]
