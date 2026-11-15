"""Build a paired, evidence-backed report after the single robustness retry."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import html
import json
from pathlib import Path
import pickle
import pickletools
from types import SimpleNamespace
import zipfile

from DQNRobustnessPlots import plot_histogram, save_figure
import QLearning as qlearning
import numpy as np
from matplotlib import pyplot as plt


def checkpoint_metadata(path: Path) -> dict:
    """Read scalar metadata from torch.save's pickle without importing torch.

    pickletools scans opcodes; it neither unpickles tensors nor executes globals.
    """
    required = {"episode", "global_step", "gradient_steps"}
    result, pending = {}, None
    with zipfile.ZipFile(path) as archive:
        name = next(name for name in archive.namelist() if name.endswith("/data.pkl") or name == "data.pkl")
        for opcode, argument, _ in pickletools.genops(archive.read(name)):
            if opcode.name in {"BINUNICODE", "SHORT_BINUNICODE", "UNICODE"} and argument in required:
                pending = argument
            elif pending and opcode.name in {"BININT", "BININT1", "BININT2", "INT", "LONG1", "LONG4"}:
                result[pending], pending = int(argument), None
            if required.issubset(result):
                return result
    raise ValueError("checkpoint is missing expected scalar metadata")


def training_divergence_count(path: Path, expected_episodes: int) -> int:
    """Read the native bool history list without deserializing training tensors."""
    found, collecting, values = False, False, []
    with gzip.open(path, "rb") as stream:
        for opcode, argument, _ in pickletools.genops(stream):
            if opcode.name in {"BINUNICODE", "SHORT_BINUNICODE", "UNICODE"} and argument == "diverged":
                found = True
            elif found and opcode.name == "EMPTY_LIST":
                collecting = True
            elif collecting and opcode.name in {"NEWTRUE", "NEWFALSE"}:
                values.append(opcode.name == "NEWTRUE")
            elif collecting and opcode.name == "APPENDS" and len(values) == expected_episodes:
                return sum(values)
            elif collecting and opcode.name in {"BINUNICODE", "SHORT_BINUNICODE", "UNICODE"}:
                break
    raise ValueError("training divergence history length does not match the final episode")


def paired_summary(before, after) -> dict:
    difference = np.asarray(after, dtype=float) - np.asarray(before, dtype=float)
    rng = np.random.default_rng(20261114)
    indices = rng.integers(0, len(difference), size=(5000, len(difference)))
    interval = np.percentile(difference[indices].mean(axis=1), [2.5, 97.5])
    return {"mean_change": float(np.mean(difference)),
            "descriptive_bootstrap_95_interval": interval.tolist(),
            "ics_improved": int(np.count_nonzero(difference > 1e-12)),
            "ics_worsened": int(np.count_nonzero(difference < -1e-12)),
            "ics_unchanged": int(np.count_nonzero(np.abs(difference) <= 1e-12))}


def unshaped_episode_cost(evaluation, settings) -> float:
    """Exact original environment cost for completed, nondivergent episodes."""
    if not np.all(np.asarray(evaluation["episode_lengths"]) == evaluation["horizon_steps"]):
        return None
    costs = []
    for trajectory, controls in zip(evaluation["trajectories"], evaluation["control_values"]):
        states = np.asarray(trajectory)
        state_cost = np.asarray(qlearning.phi(states[:, 0])).copy()
        state_cost[np.linalg.norm(states - qlearning.TARGET_FIXED_POINT, axis=1) <= qlearning.FIXED_POINT_TOLERANCE] = 0.
        state_cost[np.linalg.norm(states - qlearning.POSITIVE_FIXED_POINT, axis=1) <= qlearning.FIXED_POINT_TOLERANCE] = qlearning.POSITIVE_LOBE_PENALTY
        costs.append(np.mean(state_cost) + settings.control_cost * np.mean((np.asarray(controls) / settings.u_ref) ** 2))
    return float(np.mean(costs))


def build_report(study: Path) -> dict:
    names = {"Original DQN": "baseline", "Zero forcing": "zero_forcing", "Revised DQN": "retry"}
    evaluations, summaries = {}, {}
    starts = np.asarray(json.loads((study / "initial_states.json").read_text()))
    for label, key in names.items():
        with gzip.open(study / f"{key}_evaluation.pkl.gz", "rb") as stream:
            evaluations[label] = pickle.load(stream)
        summaries[label] = json.loads((study / f"{key}_summary.json").read_text())
        if summaries[label]["ic_count"] != 100:
            raise ValueError("every comparison must account for all 100 ICs")
        for start, trajectory in zip(starts, evaluations[label]["trajectories"]):
            if not np.array_equal(start, trajectory[0]):
                raise ValueError("paired evaluation ICs differ")
    fractions = {label: np.asarray(value["episode_negative_lobe_percentages"]) / 100
                 for label, value in evaluations.items()}
    original = summaries["Original DQN"]
    revised = summaries["Revised DQN"]
    zero = summaries["Zero forcing"]
    comparisons = {
        "original_vs_zero": paired_summary(fractions["Zero forcing"], fractions["Original DQN"]),
        "retry_vs_original": paired_summary(fractions["Original DQN"], fractions["Revised DQN"]),
        "retry_vs_zero": paired_summary(fractions["Zero forcing"], fractions["Revised DQN"]),
    }
    plot_histogram(evaluations, study / "comparison_occupancy_histogram.png")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    colors = np.where(starts[:, 0] < 0, "tab:blue", "tab:orange")
    axes[0].scatter(fractions["Original DQN"], fractions["Revised DQN"], c=colors, alpha=.75)
    axes[0].plot([0, 1], [0, 1], "k--", linewidth=1)
    axes[0].set(xlabel="Original negative-lobe fraction", ylabel="Revised negative-lobe fraction",
                title="Paired ICs: above diagonal improves", xlim=(0, 1), ylim=(0, 1))
    axes[0].set_aspect("equal", adjustable="box")
    x = np.arange(3)
    axes[1].bar(x - .18, [summaries[label]["mean_absolute_forcing"] for label in names], width=.36, label="Mean |u|")
    axes[1].bar(x + .18, [summaries[label]["rms_forcing"] for label in names], width=.36, label="RMS u")
    axes[1].set(xticks=x, xticklabels=list(names), ylabel="Forcing magnitude", title="Control effort on the same 100 ICs")
    axes[1].legend()
    for axis in axes:
        axis.grid(alpha=.2)
    save_figure(fig, study / "paired_occupancy_and_forcing.png")

    sweep = json.loads((study / "constant_forcing_sweep.json").read_text())
    zero_sweep = next(item for item in sweep if np.isclose(item["forcing"], 0.0))
    if not np.isclose(zero_sweep["mean_fraction"], zero["mean_fraction"], atol=1e-12, rtol=0):
        raise ValueError("vectorized and scalar zero-forcing reference accounting differs")
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot([item["forcing"] for item in sweep], [100 * item["mean_fraction"] for item in sweep], "o-", label="Constant forcing")
    ax.axhline(original["mean_fraction"] * 100, color="tab:blue", label="Original feedback")
    ax.axhline(revised["mean_fraction"] * 100, color="tab:green", label="Revised feedback")
    ax.set(xlabel="Constant forcing u", ylabel="Mean negative-lobe occupancy (%)", title="Is feedback better than a fixed bias?")
    ax.grid(alpha=.2)
    ax.legend()
    save_figure(fig, study / "constant_forcing_comparison.png")

    rows = []
    for index, start in enumerate(starts):
        row = {"ic": index + 1, "initial_state": start.tolist(), "initial_lobe": "negative" if start[0] < 0 else "positive"}
        for label, key in names.items():
            row[key + "_negative_fraction"] = float(fractions[label][index])
            row[key + "_mean_absolute_forcing"] = float(np.mean(np.abs(evaluations[label]["control_values"][index])))
        rows.append(row)
    (study / "per_ic_results.json").write_text(json.dumps(rows, indent=2))

    before_directory = Path(original["source_run"]).parent
    after_directory = study / "retry_training"
    before_settings = SimpleNamespace(**json.loads((before_directory / "parameters.json").read_text()))
    after_settings = SimpleNamespace(**json.loads((after_directory / "parameters.json").read_text()))
    before_checkpoint = checkpoint_metadata(before_directory / "final_model.pt")
    after_checkpoint = checkpoint_metadata(after_directory / "final_model.pt")
    if after_checkpoint["episode"] != after_settings.episodes:
        raise ValueError("retry checkpoint is not the completed final episode")
    changes = json.loads((study / "retry_changes.json").read_text())
    horizon = original["horizon_steps"]
    lyapunov_times = qlearning.steps_to_lyapunov_times(horizon)
    discount_before = qlearning.LYAPUNOV_EXP * qlearning.DT / (1 - before_settings.discount_factor)
    discount_after = qlearning.LYAPUNOV_EXP * qlearning.DT / (1 - after_settings.discount_factor)
    metrics = {
        "summary": summaries, "paired_comparisons": comparisons,
        "actual_evaluation_lyapunov_times": lyapunov_times,
        "initial_states_sha256": hashlib.sha256((study / "initial_states.json").read_bytes()).hexdigest(),
        "original_gradient_steps": before_checkpoint["gradient_steps"],
        "retry_gradient_steps": after_checkpoint["gradient_steps"],
        "retry_training_episodes": after_checkpoint["episode"],
        "retry_training_divergences": training_divergence_count(after_directory / "deep_q_learning_run.pkl.gz", after_checkpoint["episode"]),
        "original_effective_discount_horizon_lt": discount_before,
        "retry_effective_discount_horizon_lt": discount_after,
        "checkpoint_selection": "Final episode for both controllers; no selection on the 100-IC comparison",
        "training_seed": after_settings.network_seed,
        "integration": "Explicit Euler, dt=0.01, repository Lyapunov exponent conversion=0.9056",
        "histogram_bin_edges": np.linspace(0, 1, 21).tolist(),
        "unshaped_environment_cost": {
            label: unshaped_episode_cost(value, before_settings)
            for label, value in evaluations.items()
        },
        "mean_absolute_forcing_reduction_fraction": 1 - revised["mean_absolute_forcing"] / original["mean_absolute_forcing"],
        "mean_squared_forcing_reduction_fraction": 1 - (revised["rms_forcing"] / original["rms_forcing"]) ** 2,
        "implementation_commit_at_training": (study / "implementation_commit.txt").read_text().strip() if (study / "implementation_commit.txt").exists() else None,
    }
    (study / "comparison_metrics.json").write_text(json.dumps(metrics, indent=2))

    gain = 100 * comparisons["retry_vs_original"]["mean_change"]
    interval = np.asarray(comparisons["retry_vs_original"]["descriptive_bootstrap_95_interval"]) * 100
    outcome = ("The retry improved mean occupancy on this comparison set."
               if gain > 0 else "The retry did not improve mean occupancy; the original remains the better measured occupancy baseline.")
    if revised["mean_absolute_forcing"] < original["mean_absolute_forcing"]:
        outcome += f" The retry reduced mean |u| by {metrics['mean_absolute_forcing_reduction_fraction']:.1%}, so it offers an effort/occupancy tradeoff rather than an across-the-board improvement."
    lead = (f"100 distinct ICs (50 initially in each lobe), each evaluated for 20 Lyapunov times. "
            f"Original: {original['mean_fraction']:.1%}; revised: {revised['mean_fraction']:.1%}; zero forcing: {zero['mean_fraction']:.1%}. "
            f"{outcome}")
    diagnoses = [
        f"The short test was not a strong robustness check: the earlier 5-Lyapunov-time evaluation used only eight familiar training ICs. On 100 separate ICs over 20 Lyapunov times, the original averaged {original['mean_fraction']:.2%}, with {original['ics_at_least_51_percent']}/100 ICs reaching 51% and only {original['ics_at_least_70_percent']}/100 reaching 70%.",
        f"Forcing was not small relative to the allowed range: original mean |u| was {original['mean_absolute_forcing']:.3f}, or {original['mean_absolute_forcing'] / before_settings.u_ref:.1%} of the 2.5 limit. The original did outperform all nine tested constant-forcing references in mean occupancy, so its feedback was useful, but limited.",
        f"The original discount factor {before_settings.discount_factor} gives a geometric effective horizon of about {discount_before:.2f} Lyapunov times; a reward 20 Lyapunov times ahead is weighted by about {before_settings.discount_factor ** horizon:.2g}. This is a plausible short-credit-assignment mismatch, not an experimentally isolated root cause.",
        "Training treated an artificial horizon reset as an absorbing terminal state while providing no remaining-time input. For a continuing controller, this injects zero-bootstrap targets at collection boundaries. The retry bootstraps time limits; divergence remains terminal.",
        "Checkpoint eligibility previously demanded 21 successful evaluation trials even when only eight were run, so no checkpoint could qualify. Eligibility and its plot now use a strict majority of the actual trial count (5/8, 21/40, or 51/100).",
        "Small raw Huber loss was insufficient evidence of useful control: horizon-normalized per-transition rewards are tiny. Target scaling is now configurable without changing physical replay rewards or reported returns. A positive scaling factor improves numerical signal scale; its individual effect was not isolated.",
        "A 41-parameter, two-neuron-per-layer network is a severe capacity restriction. The retry tests a still-small 185-parameter network with eight neurons per layer. Capacity limitation is a hypothesis; it was not proven by the original low loss or by this combined intervention.",
    ]
    saturation = {}
    for label, item in summaries.items():
        distribution = item["forcing_distribution"]
        saturation[label] = sum(count for action, count in distribution.items() if np.isclose(abs(float(action)), before_settings.u_ref)) / sum(distribution.values())
    diagnoses.append(
        f"The revised policy used the full action grid and reduced time at the forcing limit from {saturation['Original DQN']:.1%} to {saturation['Revised DQN']:.1%}. "
        f"Mean squared forcing fell by {metrics['mean_squared_forcing_reduction_fraction']:.1%}. "
        f"However, ICs reaching 51% occupancy fell from {original['ics_at_least_51_percent']} to {revised['ics_at_least_51_percent']}, "
        f"and ICs reaching 70% fell from {original['ics_at_least_70_percent']} to {revised['ics_at_least_70_percent']}. "
        "The changes affected policy behavior but did not resolve inconsistent lobe preference. They do not establish convergence."
    )
    physical_cost = metrics["unshaped_environment_cost"]
    if all(value is not None for value in physical_cost.values()):
        diagnoses.append(
            f"Recomputing the unchanged, unshaped environment objective gives mean costs {physical_cost['Original DQN']:.5f} (original), "
            f"{physical_cost['Revised DQN']:.5f} (retry), and {physical_cost['Zero forcing']:.5f} (zero forcing); lower is better. "
            "This removes the different potential-shaping terms from the comparison and shows whether effort savings compensate for state-cost changes under the existing control-cost weight."
        )
    fixes = [
        "One fresh 1,000-episode retrain, using 20-Lyapunov-time episodes and 100 training ICs; no continuation from the original weights.",
        f"Discount factor raised to {after_settings.discount_factor}, an effective geometric horizon of {discount_after:.2f} Lyapunov times. Optional fixed-point potential shaping removed, leaving the existing lobe/control cost.",
        "Optimizer reward scale 100; physical rewards remain unchanged by that scale. Loss values before and after the retry are in different optimizer units and must not be compared numerically as if they were the same metric.",
        "Time-limit bootstrapping enabled. Replay warm-up increased to 10,000 transitions, capacity to 200,000, and exploration decay extended to 800,000 environment steps.",
        f"One gradient update per four environment steps, for {metrics['retry_gradient_steps']:,} retry updates versus {metrics['original_gradient_steps']:,} original updates. Target-network refreshes use elapsed steps so sparse updates cannot silently miss their schedule.",
        "Forcing bounds, nine discrete actions, state normalizer, dynamics, integration step, control-cost coefficient, and learning rate retained. Standard defaults for target scaling, update frequency, and time-limit behavior preserve legacy training unless explicitly enabled.",
    ]
    limits = [
        "This is one revised training seed with several changes at once. It tests the combined remedy, not the causal contribution of any individual change.",
        "ICs come from a separate trajectory starting at (1, 1, 1), burned in for 20,000 steps, with candidates spaced by 100 steps and spatially spread within each lobe. Exact overlap with either training ensemble was rejected. This balanced selection is not an IID sample from the natural invariant distribution.",
        "The same 100 ICs were deliberately reused for paired before/after comparison and informed the diagnosis. They are a diagnostic validation set after the retry, not an untouched final test set. Neither controller was selected from checkpoints using these ICs.",
        "All evaluations use the repository's explicit Euler simulator at dt=0.01. The integrator has not been replaced by RK4; smaller-step and RK4 sensitivity remain untested here. Conclusions apply to this simulator.",
        f"The rounded 20-Lyapunov-time horizon is {horizon} steps, or {lyapunov_times:.6f} under the repository's fixed conversion. Occupancy counts post-transition states with x < 0; initial states are excluded. " + ("Every IC completed the full horizon." if all(item["all_trials_full_horizon"] for item in summaries.values()) else "Some trials ended early; their prefix occupancy is not a full-horizon result. See divergence counts and raw trial lengths."),
        "The 51% line is the existing operational success threshold, not a statistical significance threshold or evidence of convergence. Paired bootstrap intervals describe variation across these selected ICs, not independent training seeds.",
    ]
    results = (f"Retry minus original: {gain:+.2f} percentage points in mean occupancy; descriptive paired-bootstrap 95% interval [{interval[0]:+.2f}, {interval[1]:+.2f}] points. "
               f"{comparisons['retry_vs_original']['ics_improved']}/100 ICs improved and {comparisons['retry_vs_original']['ics_worsened']}/100 worsened. "
               f"Mean |u| changed from {original['mean_absolute_forcing']:.3f} to {revised['mean_absolute_forcing']:.3f}. "
               f"Evaluation divergences: original {original['divergence_count']}, revised {revised['divergence_count']}, zero forcing {zero['divergence_count']}.")
    headers = ["Controller", "Mean negative fraction", "Median", "SD (pp)", "ICs ≥51%", "ICs ≥70%", "Mean |u|", "RMS u"]
    table_rows = [[label, f"{item['mean_fraction']:.2%}", f"{item['median_fraction']:.2%}",
                   f"{item['std_fraction'] * 100:.2f}",
                   str(item['ics_at_least_51_percent']), str(item['ics_at_least_70_percent']),
                   f"{item['mean_absolute_forcing']:.3f}", f"{item['rms_forcing']:.3f}"]
                  for label, item in summaries.items()]
    md_table = "| " + " | ".join(value.replace("|", "\\|") for value in headers) + " |\n|" + "|".join(["---"] * len(headers)) + "|\n"
    md_table += "\n".join("| " + " | ".join(row) + " |" for row in table_rows)
    change_table = "| Setting | Before | Retry |\n|---|---|---|\n" + "\n".join(
        f"| {key} | {item['before']} | {item['after']} |" for key, item in changes.items())
    figure_files = [
        ("comparison_occupancy_histogram.png", "Number of ICs versus fraction of time in the negative lobe; common 0.05-wide bins, 100 ICs per curve."),
        ("paired_occupancy_and_forcing.png", "The same ICs before and after, alongside actual control effort. Blue/orange points start in the negative/positive lobe."),
        ("constant_forcing_comparison.png", "Nine open-loop references use the same ICs and horizon. A constant negative bias alone did not explain the original feedback benefit."),
    ]
    source = Path(original["source_run"])
    workspace = Path(__file__).resolve().parent.parent
    source_relative = source.relative_to(workspace)
    study_relative = study.resolve().relative_to(workspace)
    commands = (f"python Q-Learning/EvaluateDQNRobustness.py --run {source_relative} --output {study_relative} --label baseline\n"
                f"python Q-Learning/RetryDQNRobustness.py --source-run {source_relative} --output {study_relative}\n"
                f"python Q-Learning/ReportDQNRobustness.py --study {study_relative}")
    bullets = lambda items: "\n".join(f"- {item}" for item in items)
    markdown = f"# DQN long-horizon robustness: baseline, diagnosis, and one retry\n\n{lead}\n\n{md_table}\n\n{results}\n\n"
    for filename, caption in figure_files:
        markdown += f"![{caption}]({filename})\n\n{caption}\n\n"
    markdown += f"## Diagnosis\n\n{bullets(diagnoses)}\n\n## Changes applied\n\n{bullets(fixes)}\n\n{change_table}\n\n"
    markdown += "## Retry training traces\n\n[Rewards](retry_training/training_rewards.png), [loss](retry_training/training_loss.png), [weights](retry_training/layer_convergence.png), [checkpoint policy metrics](retry_training/evaluation_policy_metrics.png).\n\n"
    markdown += f"## Limits and interpretation\n\n{bullets(limits)}\n\n## Reproduction\n\nUse a Python environment with PyTorch, NumPy, Matplotlib, and Pillow, from the repository root.\n\n```sh\n{commands}\n```\n\n"
    markdown += "Training refuses to overwrite an existing retry directory. To replot and evaluate that completed attempt without another training run, append `--evaluate-only` to the retry command.\n\n"
    markdown += "[Per-IC measurements](per_ic_results.json), [comparison metrics](comparison_metrics.json), [exact ICs](initial_states.json), [parameter changes](retry_changes.json), [retry parameters](retry_training/parameters.json), [constant-forcing references](constant_forcing_sweep.json). Evaluation archives and the completed training archive are retained locally.\n"
    (study / "REPORT.md").write_text(markdown)

    esc = html.escape
    html_table = "<table><thead><tr>" + "".join(f"<th>{esc(value)}</th>" for value in headers) + "</tr></thead><tbody>"
    html_table += "".join("<tr>" + "".join(f"<td>{esc(value)}</td>" for value in row) + "</tr>" for row in table_rows) + "</tbody></table>"
    html_list = lambda items: "<ul>" + "".join(f"<li>{esc(item)}</li>" for item in items) + "</ul>"
    figures_html = "".join(f'<figure><img src="{name}" alt="{esc(caption)}"><figcaption>{esc(caption)}</figcaption></figure>' for name, caption in figure_files)
    page = f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>DQN long-horizon robustness report</title><style>
body{{font:16px/1.6 system-ui,sans-serif;color:#17212b;background:#f4f6f8;margin:0}}main{{max-width:1120px;margin:auto;background:white;padding:40px}}h1{{line-height:1.2}}h2{{margin-top:36px}}table{{border-collapse:collapse;width:100%;font-size:14px}}th,td{{padding:10px;border-bottom:1px solid #d9e0e6;text-align:left}}th{{background:#eaf0f5}}img{{width:100%;height:auto}}figure{{margin:30px 0}}figcaption{{font-size:14px;color:#52606d}}li{{margin:10px 0}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;background:#eef2f6;padding:18px;font-size:12px}}a{{color:#0866a4}}.lead{{font-size:19px}}@media(max-width:700px){{main{{padding:18px}}table{{font-size:11px}}th,td{{padding:5px}}}}
</style><main><h1>DQN long-horizon robustness</h1><p class="lead">{esc(lead)}</p>{html_table}<p>{esc(results)}</p>
{figures_html}<h2>Diagnosis</h2>{html_list(diagnoses)}<h2>Changes applied in one retry</h2>{html_list(fixes)}
<h2>Retry training traces</h2><p><a href="retry_training/training_rewards.png">Rewards</a> · <a href="retry_training/training_loss.png">Loss</a> · <a href="retry_training/layer_convergence.png">Weights</a></p>
<h2>Limits and interpretation</h2>{html_list(limits)}<h2>Reproduction</h2><pre>{esc(commands)}</pre>
<p>Do not rerun training into the existing directory. Use <code>--evaluate-only</code> to replot the completed attempt.</p>
<p><a href="REPORT.md">Full Markdown report and parameter table</a> · <a href="per_ic_results.json">Per-IC results</a> · <a href="comparison_metrics.json">Comparison metrics</a> · <a href="retry_changes.json">Exact changes</a></p></main></html>'''
    (study / "index.html").write_text(page)
    print(json.dumps(metrics, indent=2), flush=True)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    build_report(parser.parse_args().study)
