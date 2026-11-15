"""Perform exactly one revised training attempt, then repeat the common IC test."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path

import DeepQLearning as deep
import EvaluateDQNRobustness as robustness
import QLearning as qlearning


def retry_settings(original: deep.DeepExperimentDefaults, episodes: int = 1000):
    return replace(
        original,
        episodes=episodes, hidden_layers=(8, 8),
        training_lyapunov_times=20.0, evaluation_lyapunov_times=20.0,
        max_steps=None, eval_max_steps=None,
        attractor_initial_states_per_lobe=50,
        use_attractor_initial_state_ensemble=True,
        eval_episodes=8, evaluation_interval=50,
        discount_factor=.9995, potential_shaping_weight=0.0,
        reward_scale=100.0, bootstrap_time_limits=True,
        train_frequency=4, target_update_interval=2000,
        minimum_replay_size=10_000, replay_buffer_size=200_000,
        epsilon_decay_steps=800_000,
        print_every=25, training_plot_samples=10, device_mode="cpu",
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--evaluate-only", action="store_true", help="replot and evaluate an already completed retry; never retrain")
    args = parser.parse_args(argv)
    if not (args.output / "baseline_summary.json").is_file():
        raise ValueError("evaluate the original controller before starting the retry")
    deep.torch.set_num_threads(1)
    training_output = args.output / "retry_training"
    archive = training_output / deep.DEEP_RUN_FILENAME
    if not args.evaluate_only:
        source = deep.load_deep_q_learning_run(args.source_run)
        original = deep.DeepExperimentDefaults(**source["settings"])
        del source
        settings = retry_settings(original, args.episodes)
        changes = {key: {"before": original.as_dict()[key], "after": value}
                   for key, value in settings.as_dict().items() if value != original.as_dict()[key]}
        (args.output / "retry_changes.json").write_text(json.dumps(deep._json_safe(changes), indent=2))
        # Verify the final comparison ICs are not in the revised training pool.
        starts = deep.np.asarray(json.loads((args.output / "initial_states.json").read_text()))
        training = qlearning.make_attractor_initial_states(
            settings.ic, settings.attractor_initial_states_per_lobe,
            burn_in_steps=settings.attractor_burn_in_steps,
            sample_spacing=settings.attractor_sample_spacing,
        )
        if deep.np.min(deep.np.linalg.norm(starts[:, None] - training[None], axis=2)) < 1e-10:
            raise ValueError("retry training and final comparison ICs overlap")
        print("Starting one fresh retry:", json.dumps(deep._json_safe(settings.as_dict())), flush=True)
        run = deep.run_deep_q_learning(settings, output_directory=training_output)
        print("Training complete; saving archive", flush=True)
        deep.save_deep_q_learning_run(run, archive)
    else:
        run = deep.load_deep_q_learning_run(archive)
    print("Rendering retry training plots", flush=True)
    deep.plot_deep_q_learning(run, training_output)
    del run
    return robustness.main([
        "--run", str(archive), "--output", str(args.output),
        "--label", "retry", "--count", "100",
        "--initial-states", str(args.output / "initial_states.json"), "--skip-zero",
    ])


if __name__ == "__main__":
    raise SystemExit(main())
