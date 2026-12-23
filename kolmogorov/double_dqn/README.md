# Double DQN for Kolmogorov flow

Rivers Calareso evaluated Double DQN on the corrected HydroGym solver at Re = 40 on a 64 × 64 grid. The three experiments use separate objectives over 25 Lyapunov times.

| Held-out objective | Uncontrolled | Double DQN | Mean-square forcing |
|---|---:|---:|---:|
| Mean smooth peak vorticity | 8.129 | 8.449 | 0.00365 |
| Mean dissipation | 0.11429 | 0.13609 | 0.00399 |
| Low-dissipation occupancy | 49.63% | 61.77% | 0.00385 |

All three improvements over uncontrolled flow had positive paired 95% confidence intervals. Effort-matched constant mode-4 forcing outperformed DQN on smooth peak vorticity and low-dissipation occupancy. Shuffled timing performed similarly to DQN in all three tasks.

## Reproduction package and figures

[Open the full release and inline gallery](https://github.com/Rivers-ca/Chaos-research/releases/tag/kolmogorov-dqn-25tl-v1). The release includes raw data, initial conditions, checkpoints, source, protocol, environment pins, and all figures. The source-and-figures ZIP includes the dissipation animation and charts, which are also indexed in its research summary.

| Objective | Time series | Vorticity snapshot | Animation |
|---|---|---|---|
| Maximize smooth peak vorticity | [Chart](https://github.com/Rivers-ca/Chaos-research/releases/download/kolmogorov-dqn-25tl-v1/peak_time_series.png) | [Snapshot](https://github.com/Rivers-ca/Chaos-research/releases/download/kolmogorov-dqn-25tl-v1/peak_vorticity.png) | [GIF](https://github.com/Rivers-ca/Chaos-research/releases/download/kolmogorov-dqn-25tl-v1/peak_vorticity.gif) |
| Maximize low-dissipation occupancy | [Chart](https://github.com/Rivers-ca/Chaos-research/releases/download/kolmogorov-dqn-25tl-v1/low_occupancy_time_series.png) | [Snapshot](https://github.com/Rivers-ca/Chaos-research/releases/download/kolmogorov-dqn-25tl-v1/low_occupancy_vorticity.png) | [GIF](https://github.com/Rivers-ca/Chaos-research/releases/download/kolmogorov-dqn-25tl-v1/low_occupancy_vorticity.gif) |

![Effort–performance frontier](https://github.com/Rivers-ca/Chaos-research/releases/download/kolmogorov-dqn-25tl-v1/dqn_frontier.png)

![Across-seed training curves](https://github.com/Rivers-ca/Chaos-research/releases/download/kolmogorov-dqn-25tl-v1/dqn_training.png)
