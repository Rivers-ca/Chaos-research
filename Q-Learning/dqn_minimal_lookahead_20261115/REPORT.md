# Minimum-lookahead, low-forcing DQN experiment

> Validation status: The interval includes 50%. The point-mean constraint passed, but a reliable margin above 50% is not established; treat the controller as provisional.

Selected gamma=0.9, output gain=0.0625. Independent confirmation: 50.53% mean negative-lobe occupancy, mean |u|=0.07175, 47/100 individual ICs above 50%.

The constraint is strictly greater than 50% mean occupancy across ICs, not a guarantee for every IC. Each cohort contains 100 balanced, distinct attractor ICs and runs for 20 Lyapunov times.

The network remains 8x8 and control-cost coefficient remains 0.01. Training settings match the preceding revised experiment except for gamma. Each discount candidate starts from scratch with the same seeds and 1,000 episodes. Gamma=0 learns immediate transition reward only; it never evaluates a future-state network in a training update. Every policy uses only the current state at deployment, with no trajectory rollouts.

Output gain is an explicitly calibrated post-network amplitude multiplier, not an increase in control-cost weight. Gains are a predeclared finite grid; this finds the lowest measured mean forcing among eligible tested gains, not a proven global optimum.

| Gamma | Output gain | Calibration A occupancy | Calibration B occupancy | Mean forcing (A+B) | Eligible |
|---|---|---|---|---|---|
| 0.0 | 0.0 | 49.30% | 50.00% | 0.00000 | False |
| 0.0 | 0.0625 | 49.85% | 49.82% | 0.00512 | False |
| 0.0 | 0.125 | 48.77% | 49.12% | 0.01025 | False |
| 0.0 | 0.25 | 48.54% | 51.10% | 0.02051 | False |
| 0.0 | 0.5 | 49.47% | 49.22% | 0.04057 | False |
| 0.0 | 0.75 | 49.00% | 49.25% | 0.06147 | False |
| 0.0 | 1.0 | 48.75% | 48.92% | 0.08098 | False |
| 0.9 | 0.0 | 49.30% | 50.00% | 0.00000 | False |
| 0.9 | 0.0625 | 50.13% | 50.25% | 0.07212 | True |
| 0.9 | 0.125 | 49.49% | 48.99% | 0.14412 | False |
| 0.9 | 0.25 | 49.82% | 50.75% | 0.28928 | False |
| 0.9 | 0.5 | 50.95% | 50.09% | 0.57701 | True |
| 0.9 | 0.75 | 49.27% | 50.12% | 0.86224 | False |
| 0.9 | 1.0 | 49.69% | 49.25% | 1.14321 | False |

## Selected controller

[Selected policy configuration](selected_policy.json), [confirmation measurements](confirmation_per_ic.json), [confirmation histogram](confirmation_histogram.png), [forcing tradeoff](forcing_tradeoff.png).

![Confirmation occupancy](confirmation_histogram.png)

Training discount effective length 1/(1-gamma): 10.00 transitions. This is a training reward horizon; online model-rollout lookahead is zero. The reference gain=1 policy was also evaluated on the confirmation ICs to separate discount changes from output attenuation.

## Interpretation and limits

The first calibration cohort is the familiar 100-IC robustness benchmark. The second and confirmation cohorts pair attractor ICs with their Lorenz symmetry reflections (-x,-y,z), so zero forcing is exactly 50% under this simulator rather than passing through initial-ensemble imbalance. Calibration uses batched inference; confirmation uses the original scalar simulation path. Each eligible gain may receive a fresh confirmation cohort before moving to a larger discount. These confirmations are acceptance checks, not a single untouched statistical test after repeated selection. All unsuccessful candidates are retained.

One training seed is used per discount. Passing a point-mean >50% criterion does not prove a statistically reliable margin over 50%, universal per-IC success, or convergence. The simulator is the existing explicit Euler implementation (dt=0.01); 2,208 steps are 19.995648 Lyapunov times under the repository convention. No RK4 sensitivity test is claimed.

Exact candidate settings, checkpoints, training archives, gain-grid results, initial states, and per-IC measurements are saved alongside this report. Raw training loss is in the same reward-scale=100 units across the new candidates.

## Matched confirmation and uncertainty

| Policy on the same 100 confirmation ICs | Occupancy | Mean absolute forcing | RMS forcing | ICs >50% |
|---|---|---|---|---|
| Zero forcing | 50.0000% | 0.000000 | 0.000000 | 50/100 |
| Previous long-discount DQN | 53.5589% | 1.462424 | 1.627545 | 63/100 |
| New DQN, full output | 51.0983% | 1.146773 | 1.347672 | 58/100 |
| Selected attenuated DQN | 50.5258% | 0.071751 | 0.084631 | 47/100 |

Mean absolute forcing fell by 95.09% relative to the previous controller on these exact ICs. The selected point mean is 50.5258%; descriptive pair-bootstrap 95% interval [48.8356%, 52.1708%]. The bootstrap resamples the 50 mirrored IC pairs, not 100 independent ICs. It is a post-selection descriptive interval, not a formal guarantee after repeated acceptance checks. The interval includes 50%. The point-mean constraint passed, but a reliable margin above 50% is not established; treat the controller as provisional.

## Applying the selected gain

The reported forcing requires the saved output gain. Loading the unattenuated network alone will not reproduce it.

```python
import sys
from pathlib import Path
sys.path.insert(0, 'Q-Learning')
from MinimizeDQNLookahead import load_selected_controller

controller = load_selected_controller(Path('Q-Learning/dqn_minimal_lookahead_20261115'))
u = controller.select_forcing(state)  # actual forcing, one current-state network pass
```

The controller's `settings` contain the scaled action range if it is used with the existing discrete environment. No rollout, planning search, or future observation is used to choose an action.
