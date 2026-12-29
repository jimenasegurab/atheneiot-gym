# AtheneiOT-Gym: research proposal

Jimena Segura · December 28, 2026

## Summary

I propose to extend AtheneiOT-Gym from a 2-D trajectory-inference environment into a harder, more realistic one, and to train an LLM agent on it with prime-rl that chooses and tunes optimal-transport methods better than honest cross-validation does. The question is whether RL can teach an agent to tell *when* a culture's growth and dynamics change between days, the failure that cross-validation cannot see.

The work would deliver an open environment on the Environments Hub, a trained agent evaluated on held-out regime families and on a real held-out timepoint from public single-cell data, and a written account of what transferred and what did not.

## What exists today

[AtheneiOT-Gym](https://github.com/jimenasegurab/atheneiot-gym) is a working agentic environment: a cell-population time course (days 0–4) with one interior day hidden, and an agent that must reconstruct where cells are and how many there are. It has five interpolation methods built on the [atheneiot](https://pypi.org/project/atheneiot/) library, honest cross-validation on observed days, a verifiable reward against simulated ground truth, failure attribution and a verifiers v1 package. Numbers are on 100 held-out time courses.

| Policy | Reward | Proliferation regime |
| --- | --- | --- |
| Best configuration in hindsight (ceiling) | 0.887 | 0.822 |
| Cross-validation agent | 0.857 | 0.767 |
| Unbalanced OT, default parameters | 0.855 | 0.790 |
| Balanced OT | 0.829 | 0.658 |
| Gaussian (Bures–Wasserstein) | 0.744 | 0.333 |

Four results shape this proposal:

1. Mass conservation is the assumption that breaks: when one subpopulation divides faster, balanced OT reaches a state score of 0.61 and unbalanced OT 0.80.
2. Honest model selection only ties the best fixed method (0.857 vs 0.855) and sits 0.03 below the ceiling.
3. The regret comes from parameter selection under non-stationary growth: the agent picks the right family 24 of 25 times but the wrong relaxation, with state scores from 0.28 to 0.96.
4. The mass term carries no signal: every policy gets within 10% of the true mass.

The environment has not yet been run against an LLM; that baseline is the first step of the plan.

## The bottleneck: cross-validation assumes the dynamics do not change

Cross-validation scores a method on observed intervals and trusts that score for the hidden one. When growth is uneven and shifts between days, the observed intervals are a biased guide: the agent chooses unbalanced OT correctly but sets its marginal relaxation from intervals where the growth imbalance was different, and does worse than the default parameter (0.768 vs 0.800).

Fixing this needs judgement that a fixed selection rule does not have: noticing from the snapshots and mass counts that the hidden interval looks unlike the folds, and choosing accordingly. The current environment is also too easy in places (a 2-D state space, four regimes, a mass term every policy solves), so it cannot yet show whether a trained agent has that judgement or has memorised four cases.

## Proposal: harder trajectory inference and an agent trained to read change

**Environment.** Keep the hidden-day task and the verifiable reward, and make the time courses look like real single-cell experiments:

- higher-dimensional cell states (10 to 50 features, standing in for a reduced expression space)
- regime families sampled from a distribution: lineage trees with 1 to 4 fates, growth that differs by lineage and changes between days, drift and noise that vary over time
- uneven sampling (gaps of 1 to 3 days) and noisy, sometimes missing, mass counts, so that the mass term carries signal
- several hidden days per course, including the last day (extrapolation, not only interpolation)

**Tools.** The current methods and cross-validation, plus diagnostics an expert would check before trusting a fold: per-interval growth estimates from unbalanced OT, a test of whether two intervals look alike, and a budget-limited request to observe a few more cells on any day.

**Training.** Post-train an open-weights model (Qwen3 or INTELLECT-3 class) with prime-rl on regime families A, evaluate on held-out families B. Use Dr. GRPO advantages without std normalisation, which ProlifOT-Gym showed recovers small but real reward differences that standard GRPO loses.

## Experiments and evaluation

The headline result is selection regret, the gap to the best configuration in hindsight, on held-out regime families, for each policy below with 95% bootstrap intervals.

| Policy | What it tests |
| --- | --- |
| Best configuration in hindsight | Ceiling |
| Best fixed method (unbalanced OT, default) | What one good default achieves |
| Cross-validation agent | What honest selection achieves |
| Base LLM, zero-shot | What the model brings before training |
| LLM after RL on families A | Whether RL adds a transferable skill |

A simulated benchmark can reward the wrong skill, so the trained agent is also tested on real data: hold out a measured timepoint of a public time-course single-cell dataset, such as the reprogramming time course used to introduce Waddington-OT, and score the reconstruction against the cells actually measured that day. There is no ground-truth mass or lineage there, so this check uses the state score alone.

Metrics: reward and its state and mass terms, selection regret, spread ratio, and trace-level failure labels (wrong geometry, mass error, over- and under-smoothing, selection regret) by regime family. Traces are read for which diagnostics the agent consults before it trusts a fold.

## Plan, compute and risks

The work runs in four phases over 12 weeks, and each phase ends at a gate that must pass before the next begins.

![Twelve weeks: baseline, environment, training, held-out test](plan.png)

Only the training phase needs GPUs; the environment, cross-validation and evaluation run on CPU. Compute is sized during phase 1 from the zero-shot traces (tokens per episode times episodes per update).

| Risk | Fallback |
| --- | --- |
| The zero-shot LLM already matches the cross-validation agent | Harder families (more lineages, larger day gaps, extrapolation days) before training |
| Reward hacking through the scorer | Trace review each phase; held-out families and the real-data check limit it |
| Simulated families do not resemble real data | Compare simulated and real snapshot statistics before phase 3, and keep the real held-out timepoint as the final test |
| RL gains do not transfer to held-out families | Report it as the finding, with the traces that show why |
