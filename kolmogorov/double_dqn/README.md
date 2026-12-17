# Double DQN for Kolmogorov flow

Rivers Calareso evaluated Double DQN on the corrected HydroGym solver at Re = 40 on a 64 × 64 grid. The three experiments use separate objectives over 25 Lyapunov times.

| Held-out objective | Uncontrolled | Double DQN | Mean-square forcing |
|---|---:|---:|---:|
| Mean smooth peak vorticity | 8.129 | 8.449 | 0.00365 |
| Mean dissipation | 0.11429 | 0.13609 | 0.00399 |
| Low-dissipation occupancy | 49.63% | 61.77% | 0.00385 |

All three improvements over uncontrolled flow had positive paired 95% confidence intervals. Effort-matched constant mode-4 forcing outperformed DQN on smooth peak vorticity and low-dissipation occupancy. Shuffled timing performed similarly to DQN in all three tasks.
