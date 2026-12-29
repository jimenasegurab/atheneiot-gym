"""verifiers (v1) taskset for AtheneiOT-Gym: one time course with a hidden day per task."""
from __future__ import annotations

import itertools
from collections.abc import Iterator

import verifiers.v1 as vf
from verifiers.v1.mcp import ToolsetConfig
from verifiers.v1.utils.decorators import metric, reward

from atheneiot_gym.env import SYSTEM_PROMPT, Episode
from atheneiot_gym.scoring import score
from atheneiot_gym.sim import make_course

from .toolset import AtheneiOTToolset, TrajState


class TrajConfig(vf.TasksetConfig):
    tools: ToolsetConfig = ToolsetConfig()


class TrajData(vf.TaskData):
    seed: int


class TrajTask(vf.Task[TrajData, TrajState, vf.TaskConfig]):
    async def setup(self, trace, runtime) -> None:
        trace.state.seed = self.data.seed

    def _result(self, trace) -> dict:
        sub = trace.state.submission
        if sub is None:
            return {"reward": 0.0, "valid": False}
        course = make_course(self.data.seed)
        trace.info["regime"] = course.regime
        return score(sub, course)

    async def validate(self, runtime, trace) -> bool:
        """Gold check: the best grid configuration in hindsight, with the true mass,
        must clearly beat the no-movement baseline."""
        from atheneiot_gym.methods import GRIDS
        course = make_course(self.data.seed)
        best = max(({"method": m, "params": p, "mass": course.truth_mass}
                    for m, grid in GRIDS.items() for p in grid),
                   key=lambda s: score(s, course)["reward"])
        trace.state.submission = best
        return score(best, course)["state"] > 0.5

    @reward(weight=1.0)
    async def reconstruction_reward(self, trace) -> float:
        return float(self._result(trace)["reward"])

    @metric
    async def state_score(self, trace) -> float:
        return float(self._result(trace).get("state", 0.0))

    @metric
    async def tool_calls(self, trace) -> float:
        return float(trace.state.n_calls)


class TrajTaskset(vf.Taskset[TrajTask, TrajConfig]):
    INFINITE = True

    @classmethod
    def toolsets(cls, config: TrajConfig) -> list:
        return [AtheneiOTToolset(config.tools)]

    def load(self) -> Iterator[TrajTask]:
        for seed in itertools.count():
            yield TrajTask(
                TrajData(name=f"course-{seed:05d}", seed=seed,
                         prompt=Episode(seed).prompt, system_prompt=SYSTEM_PROMPT),
                self.config.task,
            )
