# Baseline comparison

All arms use the same held-out starting fields. The constant arm attenuates or amplifies the background mode-4 drive. The shuffled arm reorders the DQN actions in time. Both forced baselines match the DQN’s realized physical forcing effort separately for each start.

| Objective | Uncontrolled | Double DQN | Constant mode 4 | Shuffled timing | Matched effort |
|---|---:|---:|---:|---:|---:|
| Smooth peak vorticity | 8.129 | 8.449 | 8.844 | 8.461 | 0.00365 |
| Mean dissipation | 0.11429 | 0.13609 | 0.13627 | 0.13554 | 0.00399 |
| Low-dissipation occupancy | 49.63% | 61.77% | 79.13% | 60.81% | 0.00385 |

## Paired differences

Positive values favor DQN. Brackets show paired bootstrap 95% confidence intervals.

| Objective | DQN − uncontrolled | DQN − constant | DQN − shuffled |
|---|---:|---:|---:|
| Smooth peak vorticity | +0.320 [+0.194, +0.460] | −0.395 [−0.545, −0.245] | −0.012 [−0.210, +0.201] |
| Mean dissipation | +0.02180 [+0.01758, +0.02584] | −0.00018 [−0.00657, +0.00556] | +0.00055 [−0.00505, +0.00593] |
| Low-dissipation occupancy | +12.14 pp [+9.84, +14.45] | −17.36 pp [−20.01, −14.66] | +0.96 pp [−1.54, +3.55] |

Constant mode-4 forcing achieved higher smooth peak vorticity and low-dissipation occupancy at the same effort. The dissipation comparison against constant forcing and all three comparisons against shuffled timing had intervals that spanned zero. Patrick’s BPTT controller was outside the final execution scope.

[Exact results](https://github.com/Rivers-ca/Chaos-research/blob/4a94e60de50a3fc2b7308d0bf29248e6cf4f0e66/kolmogorov/results.json) · [Per-start data](https://github.com/Rivers-ca/Chaos-research/blob/4a94e60de50a3fc2b7308d0bf29248e6cf4f0e66/kolmogorov/heldout_per_start.csv) · [Results](results.md) · [Experiment plan and process](kolmogorov-plan.md)
