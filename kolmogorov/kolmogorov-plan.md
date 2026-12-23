# Plan for Double DQN on HydroGym’s Kolmogorov flow

## Status

- The locked policies improved all three objectives over uncontrolled flow on independent 25-Lyapunov-time panels. Held-out occupancy reached **61.77%** at mean-square control forcing **0.00385**.
- At matched effort, steady mode-4 forcing achieved higher peak vorticity and higher low-dissipation occupancy. The paired intervals against shuffled timing crossed zero for all objectives.
- Three training seeds qualified for each objective. The initial dissipation candidate failed confirmation and the prespecified drive-only refinement qualified on fresh data.
- The positive paired effects against uncontrolled flow persisted on the eight-start fine-timestep checks.
- [Held-out and confirmation results](results.md) · [Matched-effort baseline comparison](baselines.md)

## Context

The experiment transfers the existing Double DQN controller from Lorenz to Kolmogorov flow. The peak-vorticity and dissipation objectives use the same forward solver and objective definitions as Patrick’s receding-horizon work. Low-dissipation occupancy is a separate objective with a fixed dissipation threshold of 0.10712402388332001 and a 51% occupancy requirement. [Reference experiment plan](https://github.com/pf0010/Chaos-Research/blob/main/kolmogorov/kolmogorov-plan.md)

## What the solver implements

- **Plant.** The corrected HydroGym solver uses RK4/Crank–Nicolson on a periodic 64 × 64 grid at Re = 40. The main runs used dt = 0.01.
- **Forcing.** The streamwise forcing is `(1 + a₄) sin(4y) + a₅ sin(5y) + a₆ sin(6y) + a₇ sin(7y)`. Zero action preserves the unit background drive. A negative `a₄` reduces it. For example, `a₄ = −0.04` with the remaining coefficients zero gives a total mode-4 amplitude of 0.96 and spatial mean-square control forcing of 0.00080.
- **Objectives.** The study uses smoothed peak absolute vorticity, mean dissipation `D = mean(ω²) / Re`, and time below the fixed low-dissipation threshold. [Pinned solver and forcing implementation](https://github.com/pf0010/Chaos-Research/blob/eda889810269ea1fa7edfca498d007feec74cc5a/kolmogorov/kolmogorov.py#L158-L193)

## Files

| File | Contents |
|---|---|
| [results.md](results.md) | Held-out scores, confirmation seeds, and timestep checks |
| [baselines.md](baselines.md) | Matched-effort arms and paired differences |
| [results.json](https://github.com/Rivers-ca/Chaos-research/blob/4a94e60de50a3fc2b7308d0bf29248e6cf4f0e66/kolmogorov/results.json) | Exact aggregate statistics for the three successful policies |
| [heldout_per_start.csv](https://github.com/Rivers-ca/Chaos-research/blob/4a94e60de50a3fc2b7308d0bf29248e6cf4f0e66/kolmogorov/heldout_per_start.csv) | Scores and forcing effort by starting field |
| [Execution code](double_dqn/source/) | Double DQN, execution drivers, audit, and plotting code |
| [Release](https://github.com/Rivers-ca/Chaos-research/releases/tag/kolmogorov-dqn-25tl-v1) | Raw trajectories, checkpoints, figures, and animations |

## Design

The DQN chooses a coefficient vector from a discrete dictionary that includes zero. Development tested observations, amplitudes, penalties, replay, exploration, and control cadence. Training uses replay and a separate target network. The online network selects the next action and the target network evaluates it. The discount timescale is one Lyapunov time. Locked policies choose actions from observations every 0.5 flow-time units.

The evaluation ceiling is 0.005 mean-square control forcing. The steady mode-4 and shuffled-action baselines match each DQN trajectory’s realized forcing effort separately for each starting field.

## Phases and checks

1. **Solver and actuation.** Check the forward solver adapter and the signed Fourier forcing modes.
2. **Training and development.** Train and rank candidates on separate training and development states. Estimate evaluation counts from development variability before confirmation.
3. **Independent confirmation.** Require a positive lower bound on the paired 95% gain interval from each of three independent training seeds, along with the physical thresholds. Use fresh starts for the prespecified dissipation refinement.
4. **Lock and test.** Record the designated policy checksum before opening that objective’s holdout. Compare paired 25-Lyapunov-time trajectories for DQN and the baseline arms.
5. **Timestep sensitivity.** Repeat the same first eight held-out starts at dt = 0.001, preserving the physical control cadence and duration.

## Risks and interpretation

- Mode 4 modifies the background drive directly. A gain against uncontrolled flow can therefore arise through steady forcing. Constant mode-4 and shuffled-timing arms test how much the learned timing contributes.
- Chaotic trajectories can separate after small numerical changes. The eight-start timestep checks describe sensitivity on that subset.
- Patrick’s BPTT controller was outside the final execution scope. The measured comparison is against uncontrolled, constant mode-4, and shuffled timing.

## Verification

Recorded checks include the policy lock and checksum, independent confirmation and held-out starts, exact per-start effort matching, paired confidence intervals, and the finer-timestep rerun. [Reproduction instructions](double_dqn/Reproduction.md)
