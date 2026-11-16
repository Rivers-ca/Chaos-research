"""Search a fixed, short discount grid and calibrate forcing under >50% occupancy.

Candidates are trained from scratch with the previous 8x8 configuration. Two
100-IC calibration cohorts select an output gain. A separate 100-IC scalar-policy
evaluation confirms the selected candidate. No model rollout chooses actions.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import gzip
import html
import json
from pathlib import Path
import pickle
import time

import DeepQLearning as deep
import EvaluateDQNRobustness as robust
from DQNRobustnessPlots import plot_histogram, save_figure
import QLearning as qlearning
import numpy as np
from matplotlib import pyplot as plt


GAINS = (0., .0625, .125, .25, .5, .75, 1.)


class CalibratedDQNPolicy:
    """Apply the saved output gain; select_forcing returns actuator units."""
    def __init__(self, actor, gain):
        if not 0 < gain <= 1:
            raise ValueError("selected gain must be in (0,1]")
        self.actor = actor
        self.settings = replace(actor.settings, action_low=actor.settings.action_low * gain,
                                action_high=actor.settings.action_high * gain)
        self.actions = np.linspace(self.settings.action_low, self.settings.action_high, self.settings.action_bins)

    def select_action(self, state, *, training=False):
        return self.actor.select_action(state, training=training)

    def select_forcing(self, state):
        return float(self.actions[self.select_action(state)])


def load_selected_controller(study: Path):
    metadata = json.loads((study / "selected_policy.json").read_text())
    # Resolve beside the report so the complete study directory can be moved.
    directory = study / Path(metadata["training_directory"]).name
    run = deep.load_deep_q_learning_run(directory / deep.DEEP_RUN_FILENAME)
    settings = deep.DeepExperimentDefaults(**run["settings"])
    actor = robust.FrozenDQNPolicy(run["final_checkpoint"], settings)
    return CalibratedDQNPolicy(actor, metadata["gain"])


def mirror_balanced_starts(reference, burn_in_steps=20_000, sample_spacing=100):
    pool = qlearning.make_attractor_initial_states(reference, 50, burn_in_steps=burn_in_steps, sample_spacing=sample_spacing)
    starts = np.empty((100, 3))
    starts[0::2] = pool[pool[:, 0] < 0]
    starts[1::2] = starts[0::2] * np.array([-1., -1., 1.])
    return starts


def evaluate_batch(settings, policy, starts, gain=1.):
    """Vectorize independent Euler trials, with the original reward accounting."""
    if settings.potential_shaping_weight != 0:
        raise ValueError("this experiment requires unshaped rewards")
    states = np.asarray(starts, dtype=float).copy()
    count = len(states)
    horizon = qlearning.lyapunov_times_to_steps(settings.evaluation_lyapunov_times)
    trajectories = np.empty((count, horizon + 1, 3))
    trajectories[:, 0] = states
    controls = np.empty((count, horizon))
    actions_taken = np.empty((count, horizon), dtype=np.int64)
    actions = np.linspace(settings.action_low, settings.action_high, settings.action_bins) * gain
    rewards = np.zeros(count)

    def costs(points):
        values = np.asarray(qlearning.phi(points[:, 0])).copy()
        values[np.linalg.norm(points - qlearning.TARGET_FIXED_POINT, axis=1) <= qlearning.FIXED_POINT_TOLERANCE] = 0.
        values[np.linalg.norm(points - qlearning.POSITIVE_FIXED_POINT, axis=1) <= qlearning.FIXED_POINT_TOLERANCE] = qlearning.POSITIVE_LOBE_PENALTY
        return values

    initial_cost = costs(states)
    started = time.perf_counter()
    for step in range(horizon):
        indices = policy.select_actions(states) if gain else np.full(count, settings.action_bins // 2, dtype=np.int64)
        forcing = actions[indices]
        states = qlearning.LorenzEnvEuler._euler_step(states.T, forcing).T
        if not np.isfinite(states).all():
            raise FloatingPointError("candidate diverged; cannot certify full-horizon occupancy")
        if np.isfinite(settings.divergence_threshold) and np.any(np.linalg.norm(states, axis=1) > settings.divergence_threshold):
            raise FloatingPointError("candidate exceeded divergence threshold")
        trajectories[:, step + 1] = states
        controls[:, step] = forcing
        actions_taken[:, step] = indices
        rewards -= costs(states) / (horizon + 1)
        if step == 0:
            rewards -= initial_cost / (horizon + 1)
        if settings.regularized:
            rewards -= settings.control_cost * (forcing / settings.u_ref) ** 2 / horizon
    counts = np.count_nonzero(trajectories[:, 1:, 0] < 0, axis=1)
    return {
        "episode_rewards": rewards.tolist(), "episode_lengths": [horizon] * count,
        "actions": list(actions_taken), "control_values": list(controls),
        "trajectories": list(trajectories), "diverged": [False] * count,
        "episode_negative_lobe_percentages": (100 * counts / horizon).tolist(),
        "horizon_steps": horizon, "negative_sample_count": int(counts.sum()),
        "total_sample_count": count * horizon,
        "metrics": {"runtime_seconds": time.perf_counter() - started},
    }


def summarize(evaluation, starts):
    summary = robust.summarize(evaluation, starts)
    negative = sum(int(np.count_nonzero(path[1:, 0] < 0)) for path in evaluation["trajectories"])
    total = sum(evaluation["episode_lengths"])
    summary.update(
        negative_sample_count=negative, total_sample_count=total,
        strictly_above_50=bool(2 * negative > total),
        ics_above_50_percent=int(np.count_nonzero(np.asarray(evaluation["episode_negative_lobe_percentages"]) > 50)),
    )
    return summary


def record_per_ic(evaluation, starts):
    return [{"ic": index + 1, "initial_state": start.tolist(),
             "negative_fraction": evaluation["episode_negative_lobe_percentages"][index] / 100,
             "mean_absolute_forcing": float(np.mean(np.abs(evaluation["control_values"][index])))}
            for index, start in enumerate(starts)]


def write_report(output, stages, selected):
    rows = ["| Gamma | Output gain | Calibration A occupancy | Calibration B occupancy | Mean forcing (A+B) | Eligible |",
            "|---|---|---|---|---|---|"]
    for stage in stages:
        for item in stage["gain_results"]:
            rows.append(f"| {stage['gamma']} | {item['gain']} | {item['A']['mean_fraction']:.2%} | {item['B']['mean_fraction']:.2%} | {item['mean_forcing']:.5f} | {item['eligible']} |")
    result = ("No tested short-discount candidate met the >50% mean-occupancy constraint on both calibration cohorts and the independent confirmation cohort."
              if selected is None else
              f"Selected gamma={selected['gamma']}, output gain={selected['gain']}. Independent confirmation: "
              f"{selected['confirmation']['mean_fraction']:.2%} mean negative-lobe occupancy, mean |u|={selected['confirmation']['mean_absolute_forcing']:.5f}, "
              f"{selected['confirmation']['ics_above_50_percent']}/100 individual ICs above 50%.")
    text = "# Minimum-lookahead, low-forcing DQN experiment\n\n" + result + "\n\n"
    text += "The constraint is strictly greater than 50% mean occupancy across ICs, not a guarantee for every IC. Each cohort contains 100 balanced, distinct attractor ICs and runs for 20 Lyapunov times.\n\n"
    text += "The network remains 8x8 and control-cost coefficient remains 0.01. Training settings match the preceding revised experiment except for gamma. Each discount candidate starts from scratch with the same seeds and 1,000 episodes. Gamma=0 learns immediate transition reward only; it never evaluates a future-state network in a training update. Every policy uses only the current state at deployment, with no trajectory rollouts.\n\n"
    text += "Output gain is an explicitly calibrated post-network amplitude multiplier, not an increase in control-cost weight. Gains are a predeclared finite grid; this finds the lowest measured mean forcing among eligible tested gains, not a proven global optimum.\n\n"
    text += "\n".join(rows) + "\n\n"
    if selected:
        text += "## Selected controller\n\n[Selected policy configuration](selected_policy.json), [confirmation measurements](confirmation_per_ic.json), [confirmation histogram](confirmation_histogram.png), [forcing tradeoff](forcing_tradeoff.png).\n\n"
        text += "![Confirmation occupancy](confirmation_histogram.png)\n\n"
        text += f"Training discount effective length 1/(1-gamma): {1/(1-selected['gamma']):.2f} transitions. This is a training reward horizon; online model-rollout lookahead is zero. The reference gain=1 policy was also evaluated on the confirmation ICs to separate discount changes from output attenuation.\n\n"
    text += "## Interpretation and limits\n\nThe first calibration cohort is the familiar 100-IC robustness benchmark. The second and confirmation cohorts pair attractor ICs with their Lorenz symmetry reflections (-x,-y,z), so zero forcing is exactly 50% under this simulator rather than passing through initial-ensemble imbalance. Calibration uses batched inference; confirmation uses the original scalar simulation path. Each eligible gain may receive a fresh confirmation cohort before moving to a larger discount. These confirmations are acceptance checks, not a single untouched statistical test after repeated selection. All unsuccessful candidates are retained.\n\n"
    text += "One training seed is used per discount. Passing a point-mean >50% criterion does not prove a statistically reliable margin over 50%, universal per-IC success, or convergence. The simulator is the existing explicit Euler implementation (dt=0.01); 2,208 steps are 19.995648 Lyapunov times under the repository convention. No RK4 sensitivity test is claimed.\n\n"
    text += "Exact candidate settings, checkpoints, training archives, gain-grid results, initial states, and per-IC measurements are saved alongside this report. Raw training loss is in the same reward-scale=100 units across the new candidates.\n"
    (output / "REPORT.md").write_text(text)
    # A simple browsable entry point uses verified standalone scientific plots.
    page = '<!doctype html><html lang="en"><meta charset="utf-8"><title>Low-lookahead DQN</title><style>body{font:17px/1.6 system-ui;max-width:1100px;margin:40px auto;padding:20px}img{width:100%}a{color:#07679b}</style><h1>Minimum-lookahead DQN</h1><p>' + html.escape(result) + '</p><p><a href="REPORT.md">Full report and gain table</a> · <a href="experiment_results.json">Exact measurements</a></p>'
    if selected:
        page += '<img src="confirmation_histogram.png" alt="100-IC confirmation histogram"><img src="forcing_tradeoff.png" alt="Forcing and occupancy calibration">'
    (output / "index.html").write_text(page + '</html>')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--initial-states", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gammas", nargs="+", type=float, default=[0., .9, .99])
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=False)
    deep.torch.set_num_threads(1)
    source = deep.load_deep_q_learning_run(args.source_run)
    original = deep.DeepExperimentDefaults(**source["settings"])
    reference_policy = robust.FrozenDQNPolicy(source["final_checkpoint"], original)
    del source
    starts_a = np.asarray(json.loads(args.initial_states.read_text()), dtype=float)
    starts_b = mirror_balanced_starts((2., 3., 4.))
    if starts_a.shape != (100, 3):
        raise ValueError("calibration cohort A must have 100 ICs")
    training_starts = qlearning.make_attractor_initial_states(
        original.ic, original.attractor_initial_states_per_lobe,
        burn_in_steps=original.attractor_burn_in_steps, sample_spacing=original.attractor_sample_spacing,
    )
    for starts in (starts_a, starts_b):
        if np.min(np.linalg.norm(starts[:, None] - training_starts[None], axis=2)) < 1e-10:
            raise ValueError("calibration ICs overlap training ICs")
    for name, starts in (("A", starts_a), ("B", starts_b)):
        (args.output / f"calibration_{name}_initial_states.json").write_text(json.dumps(starts.tolist(), indent=2))
    stages, selected = [], None
    for stage_index, gamma in enumerate(args.gammas):
        if not 0 <= gamma < 1:
            raise ValueError("discounts must be in [0,1)")
        settings = replace(original, discount_factor=gamma)
        training_dir = args.output / f"training_gamma_{gamma:g}"
        print(f"Training gamma={gamma}; all other training settings held fixed", flush=True)
        run = deep.run_deep_q_learning(settings, output_directory=training_dir)
        print("Saving completed candidate", flush=True)
        deep.save_deep_q_learning_run(run, training_dir / deep.DEEP_RUN_FILENAME)
        deep.plot_deep_q_learning(run, training_dir)
        policy = robust.FrozenDQNPolicy(run["final_checkpoint"], settings)
        del run
        stage = {"gamma": gamma, "training_directory": str(training_dir), "gain_results": []}
        for gain in GAINS:
            item = {"gain": gain}
            for name, starts in (("A", starts_a), ("B", starts_b)):
                evaluation = evaluate_batch(settings, policy, starts, gain)
                item[name] = summarize(evaluation, starts)
                (args.output / f"gamma_{gamma:g}_gain_{gain:g}_{name}_per_ic.json").write_text(json.dumps(record_per_ic(evaluation, starts), indent=2))
            item["eligible"] = item["A"]["strictly_above_50"] and item["B"]["strictly_above_50"]
            item["mean_forcing"] = (item["A"]["mean_absolute_forcing"] + item["B"]["mean_absolute_forcing"]) / 2
            stage["gain_results"].append(item)
            print(f"gamma={gamma}, gain={gain}: occupancy A={item['A']['mean_fraction']:.3%}, B={item['B']['mean_fraction']:.3%}; mean |u|={item['mean_forcing']:.5f}; eligible={item['eligible']}", flush=True)
        stages.append(stage)
        feasible = sorted((item for item in stage["gain_results"] if item["eligible"]), key=lambda item: item["mean_forcing"])
        for candidate_index, best in enumerate(feasible):
            confirmation_starts = mirror_balanced_starts((-2. - stage_index, 3. + .1 * candidate_index, 10.), burn_in_steps=40_000, sample_spacing=150)
            for existing in (training_starts, starts_a, starts_b):
                if np.min(np.linalg.norm(confirmation_starts[:, None] - existing[None], axis=2)) < 1e-10:
                    raise ValueError("confirmation ICs overlap a training or calibration cohort")
            (args.output / f"gamma_{gamma:g}_gain_{best['gain']:g}_confirmation_initial_states.json").write_text(json.dumps(confirmation_starts.tolist(), indent=2))
            evaluation_settings = replace(settings, action_low=settings.action_low * best["gain"], action_high=settings.action_high * best["gain"])
            # Gain zero cannot qualify on cohort A's recorded zero-forcing result.
            if best["gain"] == 0:
                raise ValueError("unexpected eligible zero-gain reference")
            confirmation = robust.evaluate_in_chunks(evaluation_settings, policy, confirmation_starts, label=f"gamma={gamma} confirmation")
            confirmed_summary = summarize(confirmation, confirmation_starts)
            stage.setdefault("confirmation_attempts", []).append({"gain": best["gain"], "summary": confirmed_summary})
            with gzip.open(args.output / f"gamma_{gamma:g}_gain_{best['gain']:g}_confirmation.pkl.gz", "wb") as stream:
                pickle.dump(confirmation, stream, protocol=pickle.HIGHEST_PROTOCOL)
            print("Confirmation:", json.dumps(confirmed_summary), flush=True)
            if confirmed_summary["strictly_above_50"]:
                selected = {"gamma": gamma, "gain": best["gain"], "training_directory": str(training_dir.resolve()), "confirmation": confirmed_summary}
                (args.output / "selected_policy.json").write_text(json.dumps(selected, indent=2))
                (args.output / "confirmation_per_ic.json").write_text(json.dumps(record_per_ic(confirmation, confirmation_starts), indent=2))
                full_gain = robust.evaluate_in_chunks(settings, policy, confirmation_starts, label="Same gamma, unattenuated confirmation")
                zero_reference = evaluate_batch(settings, policy, confirmation_starts, gain=0.)
                zero_summary = summarize(zero_reference, confirmation_starts)
                if 2 * zero_summary["negative_sample_count"] != zero_summary["total_sample_count"]:
                    raise ValueError("mirror-paired zero-forcing reference is not exactly 50%")
                prior_reference = robust.evaluate_in_chunks(original, reference_policy, confirmation_starts, label="Prior long-discount controller")
                plot_histogram({"Selected low-forcing policy": confirmation, "Same gamma, full output": full_gain, "Zero forcing": zero_reference}, args.output / "confirmation_histogram.png", reference_fraction=.5)
                selected["unattenuated_confirmation"] = summarize(full_gain, confirmation_starts)
                selected["zero_forcing_confirmation"] = zero_summary
                selected["prior_controller_confirmation"] = summarize(prior_reference, confirmation_starts)
                (args.output / "selected_policy.json").write_text(json.dumps(selected, indent=2))
                fig, ax = plt.subplots(figsize=(9, 5))
                for name in ("A", "B"):
                    ax.plot([item[name]["mean_absolute_forcing"] for item in stage["gain_results"]], [100 * item[name]["mean_fraction"] for item in stage["gain_results"]], "o-", label=f"Calibration {name}")
                ax.axhline(50, color="gray", linestyle="--")
                ax.set(xlabel="Mean absolute forcing", ylabel="Mean negative-lobe occupancy (%)", title=f"Gamma={gamma}: forcing/occupancy tradeoff")
                ax.grid(alpha=.2); ax.legend()
                save_figure(fig, args.output / "forcing_tradeoff.png")
                break
        (args.output / "experiment_results.json").write_text(json.dumps({"stages": stages, "selected": selected}, indent=2))
        write_report(args.output, stages, selected)
        if selected:
            break
    print("Experiment complete:", json.dumps(selected), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
