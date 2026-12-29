"""Agents that act in the environment.

LLMAgent talks to any OpenAI-compatible chat API with tool calling. ScriptedAgent
is a fixed policy: cross-validate every method on a small parameter grid and submit
the best one, which is the honest model-selection baseline an agent has to beat.

    python -m atheneiot_gym.agent --model scripted --seeds 0-99 --out results/traces_scripted.jsonl
    python -m atheneiot_gym.agent --model gpt-4.1-mini --seeds 0-19 --out results/traces_llm.jsonl
"""
from __future__ import annotations

import argparse
import json
import os

from .env import SYSTEM_PROMPT, TOOLS, Episode, dumps
from .methods import GRIDS


def geometric_mass(ep: Episode) -> float:
    c = ep.course
    obs = c.observed_days
    t0 = max(d for d in obs if d < c.hidden_day)
    t1 = min(d for d in obs if d > c.hidden_day)
    s = (c.hidden_day - t0) / (t1 - t0)
    return c.masses[t0] ** (1 - s) * c.masses[t1] ** s


class ScriptedAgent:
    name = "scripted_cv"

    def run(self, ep: Episode) -> dict:
        ep.max_calls = 64
        ep.call("get_overview")
        best = None
        for method, grid in GRIDS.items():
            for params in grid:
                r = ep.call("cross_validate", {"method": method, "params": params})
                if "cv_score" in r and (best is None or r["cv_score"] > best[0]):
                    best = (r["cv_score"], method, params)
        _, method, params = best
        ep.call("submit", {"method": method, "params": params, "mass": geometric_mass(ep),
                           "rationale": f"best cross-validation score {best[0]:.3f}"})
        return ep.summary()


class LLMAgent:
    def __init__(self, model: str, base_url: str | None = None, temperature: float = 0.7, max_turns: int = 18):
        from openai import OpenAI
        # free tiers rate-limit hard: retry 429s and timeouts with backoff
        self.client = OpenAI(base_url=base_url or os.environ.get("OPENAI_BASE_URL"), max_retries=8, timeout=180)
        self.model, self.temperature, self.max_turns, self.name = model, temperature, max_turns, model

    def run(self, ep: Episode) -> dict:
        tools = [{"type": "function", "function": t} for t in TOOLS]
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": ep.prompt}]
        for _ in range(self.max_turns):
            resp = self.client.chat.completions.create(
                model=self.model, messages=messages, tools=tools, temperature=self.temperature)
            msg = resp.choices[0].message
            messages.append(msg.model_dump(exclude_none=True))
            if msg.content:
                ep.record(assistant=msg.content)
            if not msg.tool_calls:
                messages.append({"role": "user", "content": "Call a tool; finish with submit."})
                continue
            for tc in msg.tool_calls:
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    args, out = {}, {"error": "arguments were not valid JSON"}
                else:
                    out = ep.call(tc.function.name, args)
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": dumps(out)})
            if ep.done:
                break
        return ep.summary()


def parse_seeds(spec: str) -> list[int]:
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


def _run_scripted(seed):
    rec = ScriptedAgent().run(Episode(seed))
    rec["agent"] = ScriptedAgent.name
    return rec


def main():
    ap = argparse.ArgumentParser(description="Run an agent on AtheneiOT-Gym episodes")
    ap.add_argument("--model", default="scripted", help="'scripted' or a chat model name")
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--seeds", default="0-19")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", default="results/traces.jsonl")
    ap.add_argument("--resume", action="store_true", help="LLM runs: keep episodes already in --out, run only missing seeds")
    ap.add_argument("--pause", type=float, default=0.0, help="LLM runs: seconds between episodes (rate-limited APIs)")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    seeds = parse_seeds(a.seeds)
    done = set()
    if a.resume and os.path.exists(a.out):
        done = {json.loads(l)["seed"] for l in open(a.out) if l.strip()}
    with open(a.out, "a" if a.resume else "w") as f:
        if a.model == "scripted":
            from concurrent.futures import ProcessPoolExecutor
            with ProcessPoolExecutor(a.workers) as ex:
                recs = ex.map(_run_scripted, seeds)
                for rec in recs:
                    f.write(dumps(rec) + "\n"); f.flush()
                    print(f"seed {rec['seed']:4d} {rec['regime']:13s} reward {rec['result']['reward']:.3f}")
        else:
            import time
            agent = LLMAgent(a.model, a.base_url)
            for s in seeds:
                if s in done:
                    continue
                try:
                    rec = agent.run(Episode(s))
                except Exception as e:  # a failed episode is logged, not scored
                    print(f"seed {s:4d} failed: {type(e).__name__}: {str(e)[:200]}")
                    continue
                rec["agent"] = agent.name
                f.write(dumps(rec) + "\n"); f.flush()
                print(f"seed {s:4d} {rec['regime']:13s} reward {rec['result']['reward']:.3f}")
                if a.pause:
                    time.sleep(a.pause)


if __name__ == "__main__":
    main()
