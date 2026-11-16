# Lorenz Double DQN

`DeepQLearning.py` trains a Double DQN controller on the Lorenz environment in
`QLearning.py`. It uses normalized continuous states, discrete forcing actions,
experience replay, a target network, Huber loss, and gradient clipping.
`PlotQLearning.py` supplies the shared trajectory and evaluation plots.

## Run the code

From the repository root, use a Python environment with NumPy, PyTorch,
Matplotlib, and Pillow installed:

```sh
python Q-Learning/DeepQLearning.py --smoke --device cpu
python Q-Learning/DeepQLearning.py --device auto
```

The first command performs a small end-to-end check. The second uses the full
experiment defaults, including 800 episodes and two hidden layers of 2 neurons each.
Experiment settings are defined by `DeepExperimentDefaults` in the source.
Each invocation creates a new directory under
`Q-Learning/q_learning_plots/Saved_Plots/DQN/` containing run data, plots,
parameters, and model checkpoints.

`training_rewards.png` plots total reward versus episode, with a 100-episode
rolling average (using available episodes at the start). Higher reward is better.
Use this alongside evaluation results to assess whether the controller is improving.

The convergence plots cover the remaining learning checks:

- `layer_convergence.png`: weights and biases for both hidden layers and the output
  layer, plus RMS parameter changes between saved checkpoints. Smaller changes
  indicate that parameters are settling; they do not prove a useful policy.
- `training_convergence.png`: reward per transition, its trailing 100-episode
  standard deviation, Huber loss, and predicted Q-values. Reward per transition
  helps compare episodes of different lengths. Missing warm-up losses remain
  missing; variability needs at least two observations.
- `evaluation_rewards.png`: mean greedy evaluation reward and standard deviation
  across the same initial states at each checkpoint. The shaded band is one
  standard deviation, not a confidence interval.

Look for improving evaluation rewards together with higher negative-lobe occupancy
and success in `evaluation_policy_metrics.png`, while checking divergence and
control effort. Training loss need not fall monotonically because the DQN targets
change during learning. Falling variability or stable weights alone can also occur
with a poor policy. Evaluation starts are shared with the training ensemble, so
these plots do not establish generalization to unseen initial states.
Checkpoint parameter changes depend on the spacing between checkpoints.

## Long-horizon robustness study

The [100-IC study report](dqn_robustness_20261114/REPORT.md) and
[browsable report](dqn_robustness_20261114/index.html) compare the original
1,000-episode controller, zero forcing, and one revised training attempt.
Each controller uses the same 100 separate initial states for 20 Lyapunov times.
The [original-controller histogram](dqn_robustness_20261114/baseline_occupancy_histogram.png)
and [retry histogram](dqn_robustness_20261114/retry_occupancy_histogram.png)
plot the number of ICs versus their negative-lobe time fraction.

`EvaluateDQNRobustness.py` freezes a saved controller and evaluates an independent,
balanced attractor ensemble, including zero- and constant-forcing references.
`RetryDQNRobustness.py` runs one explicitly configured retry; it keeps the default
two-neuron architecture unchanged for other runs but uses eight neurons per
hidden layer in that experiment. Its `--evaluate-only` option reuses a completed
retry without training again. `ReportDQNRobustness.py` builds the comparison report.
Exact commands and parameters are recorded in the report.

The new `DeepExperimentDefaults` options `reward_scale`, `train_frequency`, and
`bootstrap_time_limits` default to `1.0`, `1`, and `False` for compatibility.
Reward scaling applies to optimizer targets; replay and plotted physical returns
retain their original units. Checkpoint eligibility now requires a strict majority
of the actual evaluation trials, retaining the original 21-of-40 rule for 40 ICs.

## Low-lookahead, low-forcing trial

The [low-lookahead experiment report](dqn_minimal_lookahead_20261115/REPORT.md)
tests immediate-reward training first, then the shortest qualifying discount in
the tested grid. Gamma 0 failed the occupancy checks. Gamma 0.9 with output gain
1/16 produced 50.53% mean occupancy and mean absolute forcing 0.07175 on 100
confirmation ICs over 20 Lyapunov times. Its descriptive interval includes 50%,
so it remains provisional. These are mean-occupancy results, not per-IC guarantees.

Use `MinimizeDQNLookahead.load_selected_controller(study_directory)` to load the
calibrated controller. `select_forcing(state)` returns the scaled forcing;
loading the raw network alone does not apply the saved gain. With the existing
discrete environment, use the controller's scaled `settings` and `select_action`.

The [fresh output-gain comparison](dqn_minimal_lookahead_20261115/gain_0.5_confirmation/REPORT.md)
keeps the network, gamma=0.9, and alpha=0.01 fixed across 100 new ICs for
20 Lyapunov times each. Gain 1/2 reached 50.64% mean negative-lobe occupancy
with mean absolute forcing 0.57875; gain 1/16 reached 50.78% with 0.07223.
Both descriptive intervals include 50%, so increased gain did not establish
a stronger margin. See the [occupancy histogram](dqn_minimal_lookahead_20261115/gain_0.5_confirmation/occupancy_histogram.png)
and [paired IC plot](dqn_minimal_lookahead_20261115/gain_0.5_confirmation/paired_occupancy.png).

The [standard saved DQN plot set](q_learning_plots/Saved_Plots/DQN/20261115_ep1000_gamma0.9_alpha0.01_gain_comparison/README.md)
includes the source network's reward, loss, and layer plots plus the fresh gain
evaluation trajectories and occupancy diagnostics. Rebuild it with
`python Q-Learning/ExportDQNOutputGainPlots.py`.

## Plot an existing run

```sh
python Q-Learning/DeepQLearning.py --plot-run /path/to/deep_q_learning_run.pkl.gz
python Q-Learning/DiagnoseDQN.py --run /path/to/deep_q_learning_run.pkl.gz --output Q-Learning/dqn_training_diagnostics
```

The diagnostic command creates seven overview figures, twenty-three standard plots,
an HTML report, and machine-readable metrics. It does not train the agent.
It simulates zero forcing from each saved evaluation start over the same horizon.
Only load trusted run archives; the archive format uses Python pickle.

The [October 22 diagnostic report](dqn_training_diagnostics/README.md) summarizes
the existing 800-episode tanh run. Download the report directory and open
`index.html` locally to browse all plots. Evaluation starts belong to the training
ensemble, so these results do not establish held-out generalization.

## Tests

```sh
python -m unittest discover -s Q-Learning -p 'Test*.py'
```

The macOS startup regression requires a Matplotlib release that supports
`MPL_IGNORE_SYSTEM_FONTS`; older releases can fail that check even when plotting
works with an existing font cache.

## Saved artifacts

Plots, settings, small smoke-run data, metrics, and audit notes are included in
the repository. The two full 800-episode pickle archives are approximately
150 MiB each and remain local because they exceed GitHub's normal per-file
limit. Model checkpoints are also local and excluded by the existing ignore
rules. To regenerate the full diagnostic report, supply the original archive or
train a new run. Checkpoints do not contain replay-buffer transitions and cannot
reproduce an uninterrupted training continuation.
