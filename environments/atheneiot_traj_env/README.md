# atheneiot-traj-env

A verifiers (v1) environment from [AtheneiOT-Gym](https://github.com/jimenasegurab/atheneiot-gym). Each task is a simulated cell-population time course (days 0–4) with one interior day hidden. The agent inspects snapshots, cross-validates interpolation methods on observed days, and submits a method, its parameters and the predicted total mass for the hidden day.

**Tools:** `get_overview`, `get_snapshot(day)`, `cross_validate(method, params)`, `submit(method, params, mass)`.
**Methods:** `hold`, `mean_shift`, `gaussian` (Bures–Wasserstein), `ot` (eps), `uot` (eps, rho), `bridge` (sigma).
**Reward:** 0.7 × exp(−S/S_hold) + 0.3 × exp(−|log mass error| / 0.1), with S the energy distance to the true population.
**Metrics:** `state_score`, `tool_calls`.

```bash
prime env install jimenasegurab/atheneiot-traj-env
vf-validate atheneiot-traj-env -n 20 --runtime.type subprocess
vf-run atheneiot-traj-env -m <model> -n 100 -r 4
```
