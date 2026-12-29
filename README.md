# AtheneiOT-Gym

**An agentic trajectory-inference environment for cell populations.** Cells are measured destructively, so a time course is a set of unpaired snapshots. One day of the time course is hidden; the agent has to reconstruct the population on that day (where cells are in state space, and how many there are) by choosing an optimal-transport interpolation method and its parameters. It can cross-validate methods on observed days, but never sees the hidden one. Every time course is simulated with known ground truth, so the reward is exact and verifiable.

Built on [`atheneiot`](https://github.com/Athenei-Biosciences/AtheneiOT). The repository holds the whole experimental loop: simulator, tools, reward, fixed-method baselines, a hindsight ceiling, a cross-validation agent, an agent loop for any OpenAI-compatible model, evaluation with confidence intervals, trace inspection, failure attribution, and a [`verifiers`](https://github.com/PrimeIntellect-ai/verifiers) (v1) taskset for RL training.

```bash
pip install -e ".[agent,verifiers,test]"
pytest                                                    # 10 tests
python -m atheneiot_gym.evaluate --seeds 0-99             # fixed methods + hindsight ceiling
python -m atheneiot_gym.agent --model scripted --seeds 0-99 --workers 2 --out results/traces_scripted.jsonl
python -m atheneiot_gym.evaluate --models --traces results/traces_scripted.jsonl
python -m atheneiot_gym.inspect_traces results/traces_scripted.jsonl --worst 5
```

## Findings so far

100 held-out time courses, 25 per regime, reward in [0, 1], mean ± 95% bootstrap CI. Full tables in [`results/report.md`](results/report.md).

| policy | all | drift | proliferation | bifurcation | diffusive |
|---|---|---|---|---|---|
| best in hindsight (ceiling) | 0.887 ± 0.016 | 0.923 | 0.822 | 0.946 | 0.859 |
| **cross-validation agent** | **0.857 ± 0.022** | 0.919 | 0.767 | 0.921 | 0.822 |
| uot (unbalanced OT, default) | 0.855 ± 0.019 | 0.917 | **0.790** | 0.933 | 0.781 |
| ot (balanced OT) | 0.829 ± 0.026 | 0.916 | 0.658 | 0.927 | 0.814 |
| bridge (Schrödinger bridge) | 0.827 ± 0.028 | 0.917 | 0.642 | 0.930 | 0.818 |
| gaussian (Bures–Wasserstein) | 0.744 ± 0.049 | 0.916 | 0.333 | 0.900 | **0.827** |
| mean_shift | 0.674 ± 0.043 | 0.917 | 0.460 | 0.810 | 0.507 |
| hold (no movement) | 0.503 ± 0.017 | 0.510 | 0.495 | 0.513 | 0.495 |

1. **Mass conservation is the assumption that breaks.** When one subpopulation divides faster than the other, every mass-conserving method misplaces cells: balanced OT reaches a state score of 0.61, the Gaussian geodesic 0.15. Unbalanced OT, which lets mass be created where cells divide, reaches 0.80. This is the regime AtheneiOT was built for.
2. **Honest model selection only matches the best fixed method.** Cross-validating 11 configurations on observed days gets 0.857, statistically tied with default unbalanced OT (0.855) and 0.03 below the hindsight ceiling. In 14% of episodes it lands more than 0.1 below the best configuration.
3. **The regret comes from parameter selection under non-stationary growth.** In the proliferation regime the agent picks the right family (unbalanced OT, 24 of 25 runs) but the wrong marginal relaxation: its state scores range from 0.28 to 0.96, and it does worse than the default parameter (0.768 vs 0.800). The cross-validation folds come from other intervals, where the growth imbalance is different, so they are a biased guide to the hidden interval. Better selection needs folds that resemble the hidden interval, or a model of how growth rates change.
4. **One reward term carries no signal.** Geometric interpolation of the observed masses gets every episode within 10% of the true mass, so the mass term is solved by every policy. Before RL training it needs harder cases (uneven sampling, noisier counts, growth that changes between days) or a lower weight.

No LLM results yet: the agent loop is tested with a mock client, but this repository has not been run against a model. The `LLM evaluation` workflow runs it from GitHub Actions against any OpenAI-compatible API (a free tier works) once an `LLM_API_KEY` repository secret exists, and commits the traces and the updated report. `python -m atheneiot_gym.agent --model <name>` with `OPENAI_API_KEY` (and `OPENAI_BASE_URL` for any OpenAI-compatible server) writes traces the evaluation reads directly.

## Next: research proposal

[`docs/PROPOSAL.md`](docs/PROPOSAL.md) sets out the next step: higher-dimensional lineage families with growth that changes between days, diagnostic tools, and an LLM agent post-trained with prime-rl (Dr. GRPO), evaluated on held-out regime families and on a real held-out timepoint.

## The task

**Simulator** (`sim.py`). 4,000 weighted particles follow a drift–diffusion–growth process in a 2-D cell-state space, $dX = b(X,t)\,dt + \sigma\,dW$ and $d\log w = g(X)\,dt$, observed on days 0–4 as snapshots of 200 cells (resampled by weight) and a total-mass count with 3% noise. Day 1, 2 or 3 is hidden. Four regimes, hidden from the agent: **drift** (a curved path), **proliferation** (two subpopulations with different division rates), **bifurcation** (one population splitting into two branches) and **diffusive** (strong noise).

**Tools** (`env.py`): `get_overview`, `get_snapshot(day)` (mass, mean, covariance, percentiles, bimodality coefficient), `cross_validate(method, params)` (reconstruct each usable observed interior day from its neighbours and score it), and `submit(method, params, mass)`.

**Methods** (`methods.py`): `hold`, `mean_shift`, `gaussian` (Bures–Wasserstein geodesic), `ot` (balanced entropic OT with McCann interpolation, `eps`), `uot` (unbalanced entropic OT, `eps`, `rho`) and `bridge` (Schrödinger bridge, `sigma`).

**Reward** (`scoring.py`): 0.7 × state + 0.3 × mass, with state = exp(−S/S_hold), S the energy distance between predicted and true cells (the large-ε limit of the Sinkhorn divergence) and S_hold the same for the no-movement baseline, so 0.37 means "no better than not moving"; and mass = exp(−|log(m̂/m)| / 0.1). Malformed submissions score 0.

## Evaluation and failure attribution

`evaluate.py` scores fixed methods, the hindsight ceiling and any traces file on the same courses, and labels every episode:

- **wrong_geometry:** state score below 0.6
- **mass_error:** mass off by more than 10%
- **oversmoothed / undersmoothed:** predicted spread above 1.3× or below 0.75× the true spread
- **selection_regret:** more than 0.1 below the best configuration in hindsight

It also tabulates which methods agents chose in each regime. `inspect_traces.py` prints one line per episode (submission, top cross-validation scores, labels), a full trace, or the worst episodes.

## Environments Hub and training

`environments/atheneiot_traj_env/` is a self-contained verifiers v1 package (an infinite stream of seeded time courses, tools served over MCP, the same reward), ready for the Environments Hub. It depends on `atheneiot-gym` from PyPI.

```bash
vf-validate atheneiot-traj-env -n 20 --runtime.type subprocess   # gold and no-op checks, no model
vf-run atheneiot-traj-env -m <model id> -n 100 -r 4              # rollouts with a model
prime env push --visibility PUBLIC                               # from environments/atheneiot_traj_env
```

The gold check (best configuration in hindsight with the true mass beats the no-movement baseline) and the no-op check (no submission scores 0) pass on all tasks checked. Not yet pushed to the Hub, and not yet run against a model. The `push to Environments Hub` workflow pushes it from a Linux runner once a `PRIME_API_KEY` repository secret exists (the prime CLI does not run on native Windows).

## Layout

```
src/atheneiot_gym/         sim, methods, scoring, env, agent, evaluate, inspect_traces
environments/atheneiot_traj_env/  verifiers v1 package for the Environments Hub
results/                   baselines.jsonl, traces_scripted.jsonl, report.md
```

## License

MIT © Jimena Segura
