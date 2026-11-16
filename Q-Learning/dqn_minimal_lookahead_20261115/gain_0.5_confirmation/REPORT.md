# Frozen DQN: output-gain confirmation

Only the output gain changes. The same saved 8x8 network is used throughout: gamma=0.9, alpha=0.01. There is no retraining and no increase in future-reward weighting or online rollout lookahead.

100 fresh ICs (50 mirror pairs), each for 20 Lyapunov times. Both gains use exactly the same initial states and the original scalar simulation path. Zero forcing is a neutral reference.

| Policy | Mean negative occupancy | Descriptive 95% interval | ICs >50% | Mean absolute forcing | RMS forcing |
|---|---|---|---|---|---|
| Gain 1/2 | 50.640% | 48.615%–52.721% | 54/100 | 0.578746 | 0.679978 |
| Gain 1/16 | 50.781% | 48.882%–52.565% | 57/100 | 0.072230 | 0.084932 |
| Zero forcing | 50.000% | 50.000%–50.000% | 50/100 | 0.000000 | 0.000000 |

## Result

Gain 1/2 passed the point-mean constraint, but the interval includes 50%; a convincing margin is not established.

Paired change from gain 1/16 to gain 1/2: -0.140 percentage points. Descriptive paired-bootstrap interval: [-2.692, +2.377] points.

Individual-IC majority and mean occupancy are different measures. The table reports both. The uncertainty calculation resamples the 50 complete mirror pairs rather than treating 100 ICs as independent. These are spatially selected attractor states, not IID invariant-distribution samples or independent training seeds.

![Occupancy histogram](occupancy_histogram.png)

![Paired IC comparison](paired_occupancy.png)

## Protocol and reproducibility

The new ICs are generated from (-4,5,12), with 50,000 burn-in steps and 175-step candidate spacing; negative-lobe attractor ICs are paired with (-x,-y,z). Exact overlap with earlier calibration, confirmation, and training ICs is rejected. No policy is selected using these results, and the earlier selected-policy file is left unchanged.

The simulator remains explicit Euler, dt=0.01. Each trial contains 2,208 post-transition samples, equivalent to 19.995648 Lyapunov times under the repository convention. Occupancy uses x<0, excluding the initial state. The checkpoint hash, exact settings, ICs, per-IC data, and full evaluation archives are retained here.

Gain 1/2 allows forcing up to 1.25 in magnitude; gain 1/16 allows up to 0.15625. Alpha is unchanged; this changes applied control authority rather than its training penalty. More gain is not assumed to improve occupancy monotonically.

[Exact results](results.json) · [Run manifest](manifest.json) · [ICs](initial_states.json).
