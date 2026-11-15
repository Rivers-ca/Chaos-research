# DQN long-horizon robustness report

Completed 100 initial conditions per controller, each for 20 Lyapunov times, followed by one revised 1,000-episode training attempt and the same long-horizon test. The retry reduced forcing by 34.1%, but mean negative-lobe occupancy changed from 53.95% to 52.32% (-1.63 percentage points).

| Controller | Mean negative fraction | Median | SD (pp) | ICs >=51% | ICs >=70% | Mean abs. forcing | RMS forcing |
|---|---|---|---|---|---|---|---|
| Zero forcing | 49.30% | 49.89% | 10.07 | 42/100 | 2/100 | 0.000 | 0.000 |
| Original DQN | 53.95% | 53.24% | 9.48 | 60/100 | 5/100 | 2.213 | 2.274 |
| Revised DQN | 52.32% | 51.77% | 9.72 | 56/100 | 2/100 | 1.458 | 1.623 |

## Histograms

The horizontal axis is the fraction of time spent in the negative lobe; the vertical axis counts ICs. Each curve accounts for all 100 ICs, using common 0.05-wide bins.

![Original controller and zero-forcing reference](baseline_occupancy_histogram.png)

![Revised controller](retry_occupancy_histogram.png)

## Diagnosis

- The earlier evaluation was too short and narrow: eight familiar training ICs over five Lyapunov times. This study uses 100 separate, spatially spread attractor ICs, balanced 50/50 by initial lobe, for twenty Lyapunov times each.
- The original controller provides a measured feedback benefit: mean occupancy is 53.95%, versus 49.30% without control. However, 40 of 100 ICs miss the existing 51% target and only 5 reach 70%. It is useful but inconsistent.
- Forcing was not small relative to the allowed range. Original mean absolute forcing is 2.213, 88.5% of the 2.5 limit, with the limit used on 76.5% of steps. The revised controller reduces mean absolute forcing by 34.1%, mean squared forcing by 49.1%, and time at the limit to 21.5%.
- The original discount factor 0.991 has a geometric effective horizon of about 1.01 Lyapunov times. Rewards twenty Lyapunov times ahead receive a weight near 2.1e-9. This is a plausible credit-assignment mismatch for long-horizon occupancy, rather than an experimentally isolated cause.
- Replay treated the artificial episode time limit as a terminal state even though the controller is intended to continue operating and does not observe remaining time. The new optional time-limit bootstrap distinguishes collection resets from true divergence.
- Checkpoint eligibility required 21 successful trials even when only eight ICs were evaluated, making eligibility impossible. Both eligibility and its reference line now require a strict majority of the actual trial count: 5/8, 21/40, or 51/100.
- A small Huber loss alone did not establish useful control: raw per-transition rewards were normalized by the horizon and therefore tiny. Target scaling improves the numerical signal while preserving raw replay rewards. Loss magnitudes across the two optimizer scales must not be compared directly.
- The original two-neuron-per-layer network had only 41 parameters. The retry tests eight neurons per hidden layer (185 parameters), still a small model. Capacity limitation is a hypothesis; several changes were combined, so this study cannot attribute the outcome to architecture alone.

## Applied changes and single retry

- One fresh 1,000-episode retrain; training and evaluation horizons increased from 5 to 20 Lyapunov times. Training ensemble increased from 8 to 100 ICs, separate from the 100 comparison ICs.
- Discount factor increased to 0.9995, approximately an 18.11-Lyapunov-time geometric horizon. Fixed-point potential shaping removed; the existing smooth lobe penalty and control-cost coefficient 0.01 remain.
- Optimizer reward scale 100 and time-limit bootstrapping enabled. Legacy defaults preserve prior behavior for other runs unless these options are explicitly enabled.
- One gradient update per four environment steps: 549,501 retry updates versus 551,001 originally. The retry sees four times as many transitions with a similar gradient-update budget. Target refresh now follows elapsed steps, so sparse updates cannot miss a modulo boundary.
- Replay warm-up increased to 10,000 transitions and capacity to 200,000. Exploration decay extended from 40,000 to 800,000 environment steps.
- Forcing bounds [-2.5, 2.5], nine actions, state normalization, learning rate 0.0003, existing dynamics, and integration step retained. The final checkpoint was compared for both controllers; the 100 comparison ICs were not used to select a checkpoint.

| Setting | Original | Retry |
|---|---|---|
| evaluation_interval | 10 | 50 |
| training_plot_samples | 5 | 10 |
| attractor_initial_states_per_lobe | 4 | 50 |
| training_lyapunov_times | 5.0 | 20.0 |
| evaluation_lyapunov_times | 5.0 | 20.0 |
| discount_factor | 0.991 | 0.9995 |
| potential_shaping_weight | 0.005 | 0.0 |
| hidden_layers | [2, 2] | [8, 8] |
| reward_scale | 1.0 | 100.0 |
| train_frequency | 1 | 4 |
| bootstrap_time_limits | False | True |
| replay_buffer_size | 60000 | 200000 |
| minimum_replay_size | 1000 | 10000 |
| target_update_interval | 1000 | 2000 |
| epsilon_decay_steps | 40000 | 800000 |

## What the retry establishes

The attempted fixes did not improve the primary occupancy metric. The original remains the stronger measured occupancy baseline; the retry is a lower-effort candidate. Do not declare convergence or replace the original solely because of a lower training loss. A next study should isolate the changes through ablations, repeat independent training seeds, and test longer-credit assignment and integration sensitivity. No additional retraining attempts were made here.

## Limits

- One training seed and one combined retry were run. This does not establish convergence, stability, or a separate causal contribution from each intervention.
- The comparison ICs were deliberately reused before and after to make the measurement paired. They informed the diagnosis and are now a diagnostic validation set, not an untouched final generalization test.
- ICs were generated from a separate trajectory starting at (1,1,1), with 20,000 burn-in steps, 100-step candidate spacing, and spatially spread selection. They are balanced samples, not IID draws from the invariant distribution. Exact overlap with either training pool was rejected.
- All numerical conclusions apply to the existing explicit Euler simulator with dt=0.01. The code has not been changed to RK4 in this study, and step-size/RK4 sensitivity remains untested.
- The rounded horizon is 2,208 steps, or 19.995648 Lyapunov times under the repository conversion constant 0.9056. Occupancy counts post-transition states with x<0; the initial state is excluded. All 300 trials completed the full horizon with no divergence.
- The 51% line is an operational success criterion, not a statistical significance or convergence test.

## Artifacts and reproduction

[Exact ICs](initial_states.json), [baseline metrics](baseline_summary.json), [retry metrics](retry_summary.json), [zero-forcing metrics](zero_forcing_summary.json), [constant-forcing references](constant_forcing_sweep.json), [parameter changes](retry_changes.json), and [retry parameters](retry_training/parameters.json).

Retry training traces: [rewards](retry_training/training_rewards.png), [loss](retry_training/training_loss.png), [weights](retry_training/layer_convergence.png).

The original controller exceeded all nine constant-forcing reference point estimates; a fixed negative bias alone does not explain its benefit.

Evaluation and training archives are retained in this directory. Scripts are in the parent Q-Learning directory. Use `EvaluateDQNRobustness.py --help` for the frozen-controller test and `RetryDQNRobustness.py --help` for the explicitly configured retry. Use `--evaluate-only` to replot/evaluate the completed retry without training again. Training refuses to overwrite the existing retry directory.

Validation: all 28 DQN/evaluation tests passed before the final reporting refactor; the additional two report tests also passed. Scalar checkpoint metadata confirms both training runs reached episode 1,000. Retry training divergences: 0.
