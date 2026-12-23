# Kolmogorov flow control with Double DQN

[Higher-forcing Double DQN follow-up code and figures](high_forcing/)

[Results](results.md) · [Experiment plan and process](kolmogorov-plan.md) · [Baseline comparison](baselines.md)

Three locked Double DQN policies were evaluated on the corrected HydroGym Kolmogorov flow solver at Re = 40 on a 64 × 64 grid. The primary held-out evaluation ran for 25 Lyapunov times at dt = 0.01. Each objective had a separate policy and a fixed panel of initial conditions.

| Held-out objective | Starts | Uncontrolled | Double DQN | Paired improvement [95% CI] | Mean-square control forcing |
|---|---:|---:|---:|---:|---:|
| Maximize mean smooth peak vorticity | 24 | 8.129 | 8.449 | +0.320 [+0.194, +0.460] | 0.00365 |
| Maximize mean dissipation | 56 | 0.11429 | 0.13609 | +0.02180 [+0.01758, +0.02584] | 0.00399 |
| Maximize low-dissipation occupancy | 104 | 49.63% | 61.77% | +12.14 pp [+9.84, +14.45] | 0.00385 |

The occupancy policy cleared the 51% target using the fixed dissipation threshold of 0.10712402388332001. Each policy stayed below the mean-square control forcing cap of 0.005. Three independently trained seeds passed confirmation for each objective. The initial dissipation candidate failed confirmation, and its prespecified mode-4 refinement qualified on fresh data.

## Matched-effort baselines

The constant and shuffled-timing arms match DQN’s realized physical forcing effort separately for each starting field. Shuffled timing reorders the DQN commands. Positive differences in the table favor DQN.

| Objective | Constant mode 4 | Shuffled timing | DQN − constant [95% CI] | DQN − shuffled [95% CI] |
|---|---:|---:|---:|---:|
| Smooth peak vorticity | 8.844 | 8.461 | −0.395 [−0.545, −0.245] | −0.012 [−0.210, +0.201] |
| Mean dissipation | 0.13627 | 0.13554 | −0.00018 [−0.00657, +0.00556] | +0.00055 [−0.00505, +0.00593] |
| Low-dissipation occupancy | 79.13% | 60.81% | −17.36 pp [−20.01, −14.66] | +0.96 pp [−1.54, +3.55] |

Constant mode-4 forcing outperformed DQN for peak vorticity and occupancy. The paired intervals against shuffled timing all span zero. Patrick’s BPTT controller was outside the final execution scope.

## Fine-timestep check

The same eight held-out starting fields per objective were evaluated at dt = 0.001 with the physical action cadence preserved. The descriptive paired gains over uncontrolled were +0.460 [+0.309, +0.613] in smooth peak vorticity, +0.01835 [+0.00898, +0.02765] in mean dissipation, and +15.39 pp [+6.57, +24.13] in low-dissipation occupancy.

## Data, figures, and reproduction

- [Exact aggregate outcomes, confirmation seeds, and fine-step checks](https://github.com/Rivers-ca/Chaos-research/blob/4a94e60de50a3fc2b7308d0bf29248e6cf4f0e66/kolmogorov/results.json)
- [Held-out scores and effort by starting field](https://github.com/Rivers-ca/Chaos-research/blob/4a94e60de50a3fc2b7308d0bf29248e6cf4f0e66/kolmogorov/heldout_per_start.csv)
- [Experiment release with figures, animations, raw trajectories, and checkpoints](https://github.com/Rivers-ca/Chaos-research/releases/tag/kolmogorov-dqn-25tl-v1)
- [Execution code](double_dqn/source/) and [reproduction instructions](double_dqn/Reproduction.md)

![Peak vorticity, dissipation, and forcing for the peak-vorticity objective](https://github.com/Rivers-ca/Chaos-research/releases/download/kolmogorov-dqn-25tl-v1/peak_time_series.png)

![Peak vorticity, dissipation, and forcing for the occupancy objective](https://github.com/Rivers-ca/Chaos-research/releases/download/kolmogorov-dqn-25tl-v1/low_occupancy_time_series.png)
