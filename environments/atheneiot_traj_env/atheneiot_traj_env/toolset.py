"""MCP tool server for the AtheneiOT trajectory-inference environment.

Same tools as atheneiot_gym.env, bound to the rollout's time course through the
shared rollout state (seed in, submission out)."""
from __future__ import annotations

from functools import lru_cache

from verifiers.v1.mcp import Toolset, ToolsetConfig
from verifiers.v1.state import State
from verifiers.v1.utils.decorators import tool

from atheneiot_gym.env import Episode
from atheneiot_gym.scoring import validate


class TrajState(State):
    seed: int = 0
    n_calls: int = 0
    submission: dict | None = None


@lru_cache(maxsize=256)
def _episode(seed: int) -> Episode:
    return Episode(seed)


class AtheneiOTToolset(Toolset[ToolsetConfig, TrajState]):
    def _ep(self) -> Episode:
        self.state.n_calls += 1
        return _episode(self.state.seed)

    @tool
    async def get_overview(self) -> dict:
        """Observed days, the hidden day, cells per snapshot, cross-validation days."""
        return self._ep().get_overview()

    @tool
    async def get_snapshot(self, day: float) -> dict:
        """Summary of one observed day: mass, mean, covariance, percentiles, bimodality."""
        return self._ep().get_snapshot(day)

    @tool
    async def cross_validate(self, method: str, params: dict | None = None) -> dict:
        """Score an interpolation method (hold, mean_shift, gaussian, ot, uot, bridge)
        by reconstructing observed interior days from their neighbours."""
        return self._ep().cross_validate(method, params)

    @tool
    async def submit(self, method: str, mass: float, params: dict | None = None, rationale: str = "") -> dict:
        """Submit the reconstruction of the hidden day: method, params and total mass."""
        sub = {"method": method, "params": params or {}, "mass": mass}
        err = validate(sub)
        if err:
            return {"error": err}
        if self.state.submission is not None:
            return {"error": "already submitted"}
        self.state.submission = sub
        return {"accepted": True}


if __name__ == "__main__":
    AtheneiOTToolset.run()
