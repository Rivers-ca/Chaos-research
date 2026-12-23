# Results

Each locked Double DQN policy was tested on a separate held-out panel. All trajectories used the corrected HydroGym solver at Re = 40 on a 64 × 64 grid and ran for 25 Lyapunov times.

| Objective | Held-out starts | Uncontrolled | Double DQN | Paired gain [95% CI] | Mean-square control forcing |
|---|---:|---:|---:|---:|---:|
| Smooth peak vorticity | 24 | 8.129 | 8.449 | +0.320 [+0.194, +0.460] | 0.00365 |
| Mean dissipation | 56 | 0.11429 | 0.13609 | +0.02180 [+0.01758, +0.02584] | 0.00399 |
| Low-dissipation occupancy | 104 | 49.63% | 61.77% | +12.14 pp [+9.84, +14.45] | 0.00385 |

All three paired intervals against uncontrolled flow were positive. The occupancy policy exceeded the 51% target at the fixed threshold of 0.10712402388332001. All three policies stayed below the 0.005 forcing cap.

## Independent confirmation

| Objective | Training seeds | Paired 95% gain intervals in seed order |
|---|---|---|
| Smooth peak vorticity | 8111, 8112, 8113 | [+0.166, +0.475], [+0.074, +0.300], [+0.161, +0.487] |
| Mean dissipation | 8211, 8212, 8213 | [+0.00992, +0.01990], [+0.01030, +0.01926], [+0.01081, +0.02157] |
| Low-dissipation occupancy | 8111, 8112, 8113 | [+9.87, +15.00], [+11.12, +15.73], [+14.30, +19.04] pp |

The initial dissipation candidate failed confirmation. The prespecified drive-only refinement qualified on fresh starting fields.

## Fine-timestep check

The descriptive check repeated the same eight held-out starts at dt = 0.01 and 0.001 while preserving the physical action cadence.

| Objective | Paired gain at dt = 0.01 [95% CI] | Paired gain at dt = 0.001 [95% CI] |
|---|---:|---:|
| Smooth peak vorticity | +0.307 [+0.161, +0.481] | +0.460 [+0.309, +0.613] |
| Mean dissipation | +0.02682 [+0.01555, +0.03859] | +0.01835 [+0.00898, +0.02765] |
| Low-dissipation occupancy | +14.70 pp [+3.74, +23.33] | +15.39 pp [+6.57, +24.13] |

[Exact results](https://github.com/Rivers-ca/Chaos-research/blob/4a94e60de50a3fc2b7308d0bf29248e6cf4f0e66/kolmogorov/results.json) · [Per-start data](https://github.com/Rivers-ca/Chaos-research/blob/4a94e60de50a3fc2b7308d0bf29248e6cf4f0e66/kolmogorov/heldout_per_start.csv) · [Figures and animations](https://github.com/Rivers-ca/Chaos-research/releases/tag/kolmogorov-dqn-25tl-v1) · [Experiment plan and process](kolmogorov-plan.md) · [Baseline comparison](baselines.md)
