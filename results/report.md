# AtheneiOT-Gym evaluation

100 time courses, 4 regimes, reward in [0, 1] (mean ± 95% bootstrap CI).

## Reward by regime

| agent | all | drift | proliferation | bifurcation | diffusive |
|---|---|---|---|---|---|
| best_in_hindsight | 0.887 ± 0.016 | 0.923 ± 0.010 | 0.822 ± 0.037 | 0.946 ± 0.013 | 0.859 ± 0.029 |
| scripted_cv | 0.857 ± 0.022 | 0.919 ± 0.010 | 0.767 ± 0.053 | 0.921 ± 0.019 | 0.822 ± 0.037 |
| uot | 0.855 ± 0.019 | 0.917 ± 0.010 | 0.790 ± 0.046 | 0.933 ± 0.015 | 0.781 ± 0.023 |
| ot | 0.829 ± 0.026 | 0.916 ± 0.010 | 0.658 ± 0.052 | 0.927 ± 0.016 | 0.814 ± 0.036 |
| bridge | 0.827 ± 0.028 | 0.917 ± 0.010 | 0.642 ± 0.048 | 0.930 ± 0.015 | 0.818 ± 0.035 |
| gaussian | 0.744 ± 0.049 | 0.916 ± 0.010 | 0.333 ± 0.040 | 0.900 ± 0.022 | 0.827 ± 0.037 |
| mean_shift | 0.674 ± 0.043 | 0.917 ± 0.010 | 0.460 ± 0.040 | 0.810 ± 0.045 | 0.507 ± 0.032 |
| hold | 0.503 ± 0.017 | 0.510 ± 0.010 | 0.495 ± 0.062 | 0.513 ± 0.013 | 0.495 ± 0.026 |

## State score by regime (exp(-S/S_hold); 0.37 = no better than not moving)

| agent | drift | proliferation | bifurcation | diffusive |
|---|---|---|---|---|
| best_in_hindsight | 0.959 | 0.845 | 0.987 | 0.870 |
| scripted_cv | 0.953 | 0.768 | 0.952 | 0.817 |
| uot | 0.950 | 0.800 | 0.969 | 0.760 |
| ot | 0.949 | 0.612 | 0.961 | 0.806 |
| bridge | 0.951 | 0.589 | 0.965 | 0.812 |
| gaussian | 0.949 | 0.147 | 0.922 | 0.825 |
| mean_shift | 0.951 | 0.329 | 0.793 | 0.367 |
| hold | 0.369 | 0.378 | 0.370 | 0.351 |

## Failures

Share of episodes with each label.

| agent | wrong_geometry | mass_error | oversmoothed | undersmoothed | selection_regret |
|---|---|---|---|---|---|
| best_in_hindsight | 1% | 0% | 5% | 4% | 0% |
| scripted_cv | 7% | 0% | 20% | 5% | 14% |
| uot | 4% | 0% | 11% | 10% | 15% |
| ot | 13% | 0% | 13% | 7% | 26% |
| bridge | 12% | 0% | 14% | 7% | 27% |
| gaussian | 27% | 0% | 13% | 7% | 36% |
| mean_shift | 52% | 0% | 9% | 46% | 67% |
| hold | 96% | 0% | 9% | 46% | 95% |

## Methods chosen by agents, by regime

| agent | regime | choices |
|---|---|---|
| scripted_cv | drift | bridge 9, uot 7, mean_shift 6, gaussian 3 |
| scripted_cv | proliferation | uot 24, bridge 1 |
| scripted_cv | bifurcation | uot 12, gaussian 11, bridge 2 |
| scripted_cv | diffusive | bridge 14, gaussian 10, ot 1 |
