"""Export frozen-gain results in the standard Saved_Plots/DQN layout."""
import gzip
from pathlib import Path
import pickle
import shutil

import DeepQLearning as deep


def main():
    root = Path(__file__).resolve().parent
    study = root / "dqn_minimal_lookahead_20261115"
    confirmation = study / "gain_0.5_confirmation"
    output = deep.DEEP_RUNS_DIRECTORY / "20261115_ep1000_gamma0.9_alpha0.01_gain_comparison"
    output.mkdir(parents=True, exist_ok=True)
    training = study / "training_gamma_0.9"
    for source in training.glob("*.png"):
        if not source.name.startswith("evaluation_"):
            shutil.copy2(source, output / source.name)
    # These rewards are checkpoint evaluations during training, not a new run.
    shutil.copy2(training / "evaluation_rewards.png", output / "evaluation_rewards.png")
    shutil.copy2(training / "evaluation_rewards.png", output / "training_checkpoint_evaluation_rewards.png")
    shutil.copy2(training / "parameters.json", output / "training_parameters.json")
    for gain, target in (("0.5", output), ("0.0625", output / "gain_0.0625_comparison")):
        target.mkdir(exist_ok=True)
        with gzip.open(confirmation / f"gain_{gain}_evaluation.pkl.gz", "rb") as stream:
            evaluation = pickle.load(stream)
        label = f"Gain {gain}, fresh ICs"
        deep.shared_plots.plot_evaluation_diagnostics(
            evaluation, target, controller_name="Double DQN", evaluation_label=label)
        deep.shared_plots.plot_evaluation_lobe_occupancy(evaluation, target / "evaluation_lobe_occupancy.png")
        deep.shared_plots.plot_evaluation_trial_lobe_occupancy(
            evaluation, target / "evaluation_trial_lobe_occupancy.png",
            controller_name="Double DQN", evaluation_label=label)
        deep.shared_plots.plot_uncontrolled_evaluation_reference(evaluation, target)
        print(f"Saved gain {gain} evaluation plots to {target}", flush=True)
    for name in ("occupancy_histogram.png", "paired_occupancy.png", "results.json"):
        shutil.copy2(confirmation / name, output / name)
    (output / "README.md").write_text(
        "# DQN training and fresh gain evaluation plots\n\n"
        "## Training and convergence plots\n\n"
        "- [Reward vs. Episodes](training_rewards.png): total training reward and 100-episode rolling average.\n"
        "- [Layer convergence](layer_convergence.png): weights, biases, and RMS changes between checkpoints.\n"
        "- [Training convergence](training_convergence.png): reward rate, reward-rate standard deviation, loss, and Q-values.\n"
        "- [Evaluation rewards](evaluation_rewards.png): greedy rewards without exploration at training checkpoints, with standard deviation across evaluation ICs.\n\n"
        "`training_rewards.png`, `training_loss.png`, `layer_convergence.png`, and "
        "the other training/checkpoint plots come from the original 1,000-episode "
        "gamma=0.9, alpha=0.01, 8x8 network training. They use the original training "
        "action scale. No weights were updated in the latest frozen-gain test.\n\n"
        "`evaluation_rewards.png` (also saved as `training_checkpoint_evaluation_rewards.png`) "
        "shows the source training checkpoint evaluations at the original action scale. "
        "The remaining root `evaluation_*.png` plots show the new gain 1/2 evaluation: "
        "100 fresh ICs, 20 Lyapunov times each. `gain_0.0625_comparison/` contains "
        "the standard plots for gain 1/16 on the same ICs. Each gain has its own "
        "physical reward including its scaled forcing cost. Evaluation trajectories "
        "illustrate individual trials; occupancy summaries include all 100 ICs.\n\n"
        "Gain 1/2 reached 50.64% mean negative occupancy with mean |u|=0.57875; "
        "gain 1/16 reached 50.78% with 0.07223. Both descriptive intervals include "
        "50%. Increased gain did not establish a stronger margin.\n\n"
        "[Full report](../../../../dqn_minimal_lookahead_20261115/gain_0.5_confirmation/REPORT.md).\n")
    print(output, flush=True)


if __name__ == "__main__":
    main()
