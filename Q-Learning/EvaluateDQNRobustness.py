"""Evaluate a frozen DQN on a reproducible, separate attractor ensemble.

Each controller and the zero-forcing reference use exactly the same initial
states, integration scheme, and full evaluation horizon. No training occurs.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import gzip
import json
from pathlib import Path
import pickle
import time

import DeepQLearning as deep
import QLearning as qlearning
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator


def make_holdout_initial_states(count: int = 100) -> np.ndarray:
    if count < 2 or count % 2:
        raise ValueError("count must be an even integer of at least 2")
    return qlearning.make_attractor_initial_states(
        (1.0, 1.0, 1.0), count // 2,
        burn_in_steps=20_000, sample_spacing=100,
    )


class ZeroForcingPolicy:
    def __init__(self, settings: deep.DeepExperimentDefaults):
        self.settings = settings
        actions = np.linspace(settings.action_low, settings.action_high, settings.action_bins)
        self.action = int(np.argmin(np.abs(actions)))
        if not np.isclose(actions[self.action], 0.0):
            raise ValueError("the reference requires an exact zero-forcing action")

    def select_action(self, state, *, training):
        return self.action


class FrozenDQNPolicy:
    """Inference-only checkpoint loader; no optimizer, replay, or RNG restore."""
    def __init__(self, checkpoint, settings):
        self.settings = settings
        self.normalizer = deep.StateNormalizer(settings.state_bounds)
        actions = np.linspace(settings.action_low, settings.action_high, settings.action_bins)
        self.preferred_action = int(np.argmin(np.abs(actions)))
        self.action_preference = sorted(range(len(actions)), key=lambda index: (abs(actions[index]), index))
        self.online_network = deep.QNetwork(settings.action_bins, settings.hidden_layers, settings.activation)
        self.online_network.load_state_dict(checkpoint["online_network_state"])
        self.online_network.eval()

    def select_action(self, state, *, training):
        if training:
            raise ValueError("a frozen policy cannot train or explore")
        with deep.torch.no_grad():
            values = self.online_network(deep.torch.as_tensor(self.normalizer.normalize(state)).unsqueeze(0))
            return int(deep.DoubleDQNAgent._preferred_argmax(self, values).item())


def evaluate_in_chunks(settings, policy, starts, *, label, chunk_size=10):
    env = qlearning.LorenzEnvEuler(settings.environment_settings(), training=False, controlled=True)
    combined = None
    started = time.perf_counter()
    for first in range(0, len(starts), chunk_size):
        result = deep.evaluate_deep_q_learning(env, policy, starts[first:first + chunk_size])
        if combined is None:
            combined = {key: list(value) for key, value in result.items() if isinstance(value, list)}
        else:
            for key in combined:
                combined[key].extend(result[key])
        print(f"{label}: {min(first + chunk_size, len(starts))}/{len(starts)} ICs", flush=True)
    negative, positive = qlearning.lobe_time_percentages(combined["trajectories"])
    combined.update(negative_lobe_percentage=negative, positive_lobe_percentage=positive)
    combined["negative_lobe_success_rate"] = float(np.mean(np.asarray(combined["episode_negative_lobe_percentages"]) >= 51) * 100)
    combined["metrics"] = deep._evaluation_metrics(combined, env.u_ref, time.perf_counter() - started)
    combined["horizon_steps"] = env.horizon
    return combined


def summarize(evaluation, starts) -> dict:
    fractions = np.asarray(evaluation["episode_negative_lobe_percentages"]) / 100
    controls = np.concatenate(evaluation["control_values"])
    actions, counts = np.unique(controls, return_counts=True)
    initial_negative = starts[:, 0] < 0
    return {
        "ic_count": len(fractions),
        "mean_fraction": float(np.mean(fractions)),
        "median_fraction": float(np.median(fractions)),
        "std_fraction": float(np.std(fractions)),
        "min_fraction": float(np.min(fractions)),
        "max_fraction": float(np.max(fractions)),
        "ics_at_least_51_percent": int(np.count_nonzero(fractions >= .51)),
        "ics_at_least_70_percent": int(np.count_nonzero(fractions >= .70)),
        "mean_initial_negative_fraction": float(np.mean(fractions[initial_negative])),
        "mean_initial_positive_fraction": float(np.mean(fractions[~initial_negative])),
        "mean_signed_forcing": float(np.mean(controls)),
        "mean_absolute_forcing": float(np.mean(np.abs(controls))),
        "rms_forcing": float(np.sqrt(np.mean(controls ** 2))),
        "forcing_distribution": {str(float(action)): int(count) for action, count in zip(actions, counts)},
        "divergence_count": int(np.count_nonzero(evaluation["diverged"])),
        "horizon_steps": int(evaluation["horizon_steps"]),
        "all_trials_full_horizon": bool(np.all(np.asarray(evaluation["episode_lengths"]) == evaluation["horizon_steps"])),
        "runtime_seconds": evaluation["metrics"]["runtime_seconds"],
    }


def plot_histogram(evaluations: dict, output: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    bins = np.linspace(0, 1, 21)
    for label, evaluation in evaluations.items():
        values = np.asarray(evaluation["episode_negative_lobe_percentages"]) / 100
        if np.histogram(values, bins=bins)[0].sum() != len(values):
            raise ValueError("histogram must account for every initial condition")
        ax.hist(values, bins=bins, histtype="step", linewidth=2, label=f"{label} (n={len(values)})")
    ax.axvline(.51, color="gray", linestyle="--", linewidth=1, label="51% reference")
    ax.set(xlabel="Fraction of time in negative lobe (x < 0)", ylabel="Number of initial conditions",
           title="Negative-lobe occupancy over 20 Lyapunov times per IC", xlim=(0, 1))
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(alpha=.2)
    ax.legend()
    deep._save_figure(fig, output)


def constant_forcing_sweep(settings, starts) -> list[dict]:
    """Open-loop diagnostic using the identical Euler map, vectorized over ICs."""
    actions = np.linspace(settings.action_low, settings.action_high, settings.action_bins)
    states = np.tile(np.asarray(starts).T, (1, len(actions)))
    forces = np.repeat(actions, len(starts))
    negative = np.zeros(states.shape[1], dtype=int)
    steps = qlearning.lyapunov_times_to_steps(settings.evaluation_lyapunov_times)
    for _ in range(steps):
        states = qlearning.LorenzEnvEuler._euler_step(states, forces)
        if not np.isfinite(states).all():
            raise FloatingPointError("constant-forcing sweep diverged")
        negative += states[0] < 0
    fractions = (negative / steps).reshape(len(actions), len(starts))
    return [{"forcing": float(action), "mean_fraction": float(np.mean(values)),
             "median_fraction": float(np.median(values)),
             "ics_at_least_51_percent": int(np.count_nonzero(values >= .51))}
            for action, values in zip(actions, fractions)]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--label", default="baseline")
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--initial-states", type=Path)
    parser.add_argument("--skip-zero", action="store_true")
    args = parser.parse_args(argv)
    deep.torch.set_num_threads(1)
    run = deep.load_deep_q_learning_run(args.run)
    original_settings = deep.DeepExperimentDefaults(**run["settings"])
    settings = replace(original_settings, evaluation_lyapunov_times=20.0, eval_max_steps=None, device_mode="cpu")
    starts = (np.asarray(json.loads(args.initial_states.read_text()), dtype=float)
              if args.initial_states else make_holdout_initial_states(args.count))
    if starts.shape != (args.count, 3) or not np.isfinite(starts).all():
        raise ValueError("initial states must be a finite count-by-3 array")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "initial_states.json").write_text(json.dumps(starts.tolist(), indent=2))
    training_starts = original_settings.environment_settings().make_training_initial_state_sampler()
    # Reconstruct a full cycle; evaluation starts must not be reused training points.
    training_count = 2 * original_settings.attractor_initial_states_per_lobe
    reconstructed = np.stack([training_starts() for _ in range(training_count)])
    distances = np.linalg.norm(starts[:, None, :] - reconstructed[None, :, :], axis=2)
    if np.any(distances < 1e-10):
        raise ValueError("holdout ICs overlap the training ensemble")
    agent = FrozenDQNPolicy(run["final_checkpoint"], original_settings)
    evaluations = {args.label: evaluate_in_chunks(settings, agent, starts, label=args.label)}
    if not args.skip_zero:
        evaluations["Zero forcing"] = evaluate_in_chunks(settings, ZeroForcingPolicy(settings), starts, label="Zero forcing")
    for label, evaluation in evaluations.items():
        name = args.label if label == args.label else "zero_forcing"
        with gzip.open(args.output / f"{name}_evaluation.pkl.gz", "wb") as stream:
            pickle.dump(evaluation, stream, protocol=pickle.HIGHEST_PROTOCOL)
        summary = summarize(evaluation, starts)
        summary["source_run"] = str(args.run.resolve()) if label == args.label else None
        summary["minimum_distance_to_training_ic"] = float(np.min(distances))
        (args.output / f"{name}_summary.json").write_text(json.dumps(summary, indent=2))
        print(label, json.dumps(summary), flush=True)
    plot_histogram(evaluations, args.output / f"{args.label}_occupancy_histogram.png")
    if not args.skip_zero:
        sweep = constant_forcing_sweep(settings, starts)
        (args.output / "constant_forcing_sweep.json").write_text(json.dumps(sweep, indent=2))
        print("Constant-forcing sweep:", json.dumps(sweep), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
