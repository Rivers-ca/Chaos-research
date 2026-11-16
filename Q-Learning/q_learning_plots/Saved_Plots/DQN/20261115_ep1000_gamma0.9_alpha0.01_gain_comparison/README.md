# DQN training and fresh gain evaluation plots

## Training and convergence plots

- [Reward vs. Episodes](training_rewards.png): total training reward and 100-episode rolling average.
- [Layer convergence](layer_convergence.png): weights, biases, and RMS changes between checkpoints.
- [Training convergence](training_convergence.png): reward rate, reward-rate standard deviation, loss, and Q-values.
- [Evaluation rewards](evaluation_rewards.png): greedy rewards without exploration at training checkpoints, with standard deviation across evaluation ICs.

`training_rewards.png`, `training_loss.png`, `layer_convergence.png`, and the other training/checkpoint plots come from the original 1,000-episode gamma=0.9, alpha=0.01, 8x8 network training. They use the original training action scale. No weights were updated in the latest frozen-gain test.

`evaluation_rewards.png` (also saved as `training_checkpoint_evaluation_rewards.png`) shows the source training checkpoint evaluations at the original action scale. The remaining root `evaluation_*.png` plots show the new gain 1/2 evaluation: 100 fresh ICs, 20 Lyapunov times each. `gain_0.0625_comparison/` contains the standard plots for gain 1/16 on the same ICs. Each gain has its own physical reward including its scaled forcing cost. Evaluation trajectories illustrate individual trials; occupancy summaries include all 100 ICs.

Gain 1/2 reached 50.64% mean negative occupancy with mean |u|=0.57875; gain 1/16 reached 50.78% with 0.07223. Both descriptive intervals include 50%. Increased gain did not establish a stronger margin.

[Full report](../../../../dqn_minimal_lookahead_20261115/gain_0.5_confirmation/REPORT.md).
