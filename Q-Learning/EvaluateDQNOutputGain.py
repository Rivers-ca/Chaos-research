"""Paired fresh-IC evaluation of output gain, with weights and discount frozen."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import html
import json
from pathlib import Path
import pickle

import DeepQLearning as deep
from DQNRobustnessPlots import plot_histogram, save_figure
import EvaluateDQNRobustness as robust
import MinimizeDQNLookahead as low
import numpy as np
from matplotlib import pyplot as plt


def pair_interval(fractions, seed=20261115):
    values = np.asarray(fractions, dtype=float)
    if values.ndim != 1 or len(values) == 0 or len(values) % 2:
        raise ValueError("fractions must contain complete mirror pairs")
    pairs = values.reshape(-1, 2).mean(axis=1)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(pairs), size=(5000, len(pairs)))
    return np.percentile(pairs[draws].mean(axis=1), [2.5, 97.5]).tolist()


def report(output, summaries, paired_change):
    lines = ["# Frozen DQN: output-gain confirmation", "",
             "Only the output gain changes. The same saved 8x8 network is used throughout: gamma=0.9, alpha=0.01. There is no retraining and no increase in future-reward weighting or online rollout lookahead.", "",
             "100 fresh ICs (50 mirror pairs), each for 20 Lyapunov times. Both gains use exactly the same initial states and the original scalar simulation path. Zero forcing is a neutral reference.", "",
             "| Policy | Mean negative occupancy | Descriptive 95% interval | ICs >50% | Mean absolute forcing | RMS forcing |",
             "|---|---|---|---|---|---|"]
    for label, value in summaries.items():
        interval = value["descriptive_pair_bootstrap_95_interval"]
        lines.append(f"| {label} | {value['mean_fraction']:.3%} | {interval[0]:.3%}–{interval[1]:.3%} | {value['ics_above_50_percent']}/100 | {value['mean_absolute_forcing']:.6f} | {value['rms_forcing']:.6f} |")
    candidate = summaries["Gain 1/2"]
    if not candidate["strictly_above_50"]:
        verdict = "Gain 1/2 failed the mean-occupancy constraint on this fresh cohort."
    elif not candidate["descriptive_margin_above_50"]:
        verdict = "Gain 1/2 passed the point-mean constraint, but the interval includes 50%; a convincing margin is not established."
    else:
        verdict = "Gain 1/2 showed a descriptive margin above 50% on this cohort; this remains one frozen model and one IC cohort, not a general guarantee."
    lines += ["", "## Result", "", verdict, "",
              f"Paired change from gain 1/16 to gain 1/2: {paired_change['mean_difference'] * 100:+.3f} percentage points. Descriptive paired-bootstrap interval: [{paired_change['interval'][0] * 100:+.3f}, {paired_change['interval'][1] * 100:+.3f}] points.", "",
              "Individual-IC majority and mean occupancy are different measures. The table reports both. The uncertainty calculation resamples the 50 complete mirror pairs rather than treating 100 ICs as independent. These are spatially selected attractor states, not IID invariant-distribution samples or independent training seeds.", "",
              "![Occupancy histogram](occupancy_histogram.png)", "",
              "![Paired IC comparison](paired_occupancy.png)", "",
              "## Protocol and reproducibility", "",
              "The new ICs are generated from (-4,5,12), with 50,000 burn-in steps and 175-step candidate spacing; negative-lobe attractor ICs are paired with (-x,-y,z). Exact overlap with earlier calibration, confirmation, and training ICs is rejected. No policy is selected using these results, and the earlier selected-policy file is left unchanged.", "",
              "The simulator remains explicit Euler, dt=0.01. Each trial contains 2,208 post-transition samples, equivalent to 19.995648 Lyapunov times under the repository convention. Occupancy uses x<0, excluding the initial state. The checkpoint hash, exact settings, ICs, per-IC data, and full evaluation archives are retained here.", "",
              "Gain 1/2 allows forcing up to 1.25 in magnitude; gain 1/16 allows up to 0.15625. Alpha is unchanged; this changes applied control authority rather than its training penalty. More gain is not assumed to improve occupancy monotonically.", "",
              "[Exact results](results.json) · [Run manifest](manifest.json) · [ICs](initial_states.json)."]
    (output / "REPORT.md").write_text("\n".join(lines) + "\n")
    page = '<!doctype html><html lang="en"><meta charset="utf-8"><title>DQN gain comparison</title><style>body{font:17px/1.6 system-ui;max-width:1100px;margin:40px auto;padding:20px}img{width:100%}a{color:#07679b}</style><h1>Frozen DQN output-gain test</h1><p>' + html.escape(verdict) + '</p><p>Gamma=0.9 and alpha=0.01 unchanged; 100 fresh ICs, 20 Lyapunov times each.</p><p><a href="REPORT.md">Full report and metrics</a> · <a href="results.json">Exact results</a></p><img src="occupancy_histogram.png" alt="Occupancy histograms"><img src="paired_occupancy.png" alt="Paired IC comparison"></html>'
    (output / "index.html").write_text(page)
    return verdict


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    deep.torch.set_num_threads(1)
    checkpoint = args.study / "training_gamma_0.9" / "final_model.pt"
    checkpoint_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    payload = deep.torch.load(checkpoint, map_location="cpu", weights_only=False)
    settings = deep.DeepExperimentDefaults(**payload["settings"])
    if settings.discount_factor != .9 or settings.control_cost != .01:
        raise ValueError("this test requires the saved gamma=0.9, alpha=0.01 model")
    actor = robust.FrozenDQNPolicy(payload["checkpoint"], settings)
    starts = low.mirror_balanced_starts((-4., 5., 12.), burn_in_steps=50_000, sample_spacing=175)
    training = low.qlearning.make_attractor_initial_states(
        settings.ic, settings.attractor_initial_states_per_lobe,
        burn_in_steps=settings.attractor_burn_in_steps, sample_spacing=settings.attractor_sample_spacing,
    )
    existing = [training]
    for path in args.study.glob("*initial_states.json"):
        existing.append(np.asarray(json.loads(path.read_text()), dtype=float))
    for points in existing:
        if np.min(np.linalg.norm(starts[:, None] - points[None], axis=2)) < 1e-10:
            raise ValueError("fresh ICs overlap a previous cohort")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "initial_states.json").write_text(json.dumps(starts.tolist(), indent=2))
    (args.output / "manifest.json").write_text(json.dumps({
        "source_checkpoint": str(checkpoint.resolve()), "checkpoint_sha256": checkpoint_hash,
        "training_settings": deep._json_safe(settings.as_dict()),
        "gains": [.5, .0625], "ic_count": 100, "evaluation_lyapunov_times": 20,
        "retraining": False, "initial_state_reference": [-4, 5, 12],
        "burn_in_steps": 50000, "sample_spacing": 175,
    }, indent=2))
    evaluations, summaries = {}, {}
    for label, gain in (("Gain 1/2", .5), ("Gain 1/16", .0625)):
        policy = low.CalibratedDQNPolicy(actor, gain)
        evaluation = robust.evaluate_in_chunks(policy.settings, policy, starts, label=label)
        summary = low.summarize(evaluation, starts)
        fractions = np.asarray(evaluation["episode_negative_lobe_percentages"]) / 100
        summary["descriptive_pair_bootstrap_95_interval"] = pair_interval(fractions)
        summary["descriptive_margin_above_50"] = summary["descriptive_pair_bootstrap_95_interval"][0] > .5
        evaluations[label], summaries[label] = evaluation, summary
        name = f"gain_{gain:g}"
        with gzip.open(args.output / f"{name}_evaluation.pkl.gz", "wb") as stream:
            pickle.dump(evaluation, stream, protocol=pickle.HIGHEST_PROTOCOL)
        (args.output / f"{name}_per_ic.json").write_text(json.dumps(low.record_per_ic(evaluation, starts), indent=2))
        print(label, json.dumps(summary), flush=True)
    zero = low.evaluate_batch(settings, actor, starts, gain=0.)
    zero_summary = low.summarize(zero, starts)
    if zero_summary["mean_fraction"] != .5:
        raise ValueError("zero-forcing mirror reference must equal 50%")
    zero_summary["descriptive_pair_bootstrap_95_interval"] = [.5, .5]
    zero_summary["descriptive_margin_above_50"] = False
    evaluations["Zero forcing"], summaries["Zero forcing"] = zero, zero_summary
    before = np.asarray(evaluations["Gain 1/16"]["episode_negative_lobe_percentages"]) / 100
    after = np.asarray(evaluations["Gain 1/2"]["episode_negative_lobe_percentages"]) / 100
    difference = after - before
    paired_change = {"mean_difference": float(np.mean(difference)), "interval": pair_interval(difference)}
    (args.output / "results.json").write_text(json.dumps({"summaries": summaries, "paired_change": paired_change}, indent=2))
    plot_histogram(evaluations, args.output / "occupancy_histogram.png", reference_fraction=.5)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(before, after, c=np.where(starts[:, 0] < 0, "tab:blue", "tab:orange"), alpha=.75)
    ax.plot([0, 1], [0, 1], "k--", linewidth=1)
    ax.set(xlabel="Negative occupancy: gain 1/16", ylabel="Negative occupancy: gain 1/2",
           title="Same ICs, fixed network, fixed lookahead", xlim=(0, 1), ylim=(0, 1))
    ax.set_aspect("equal", adjustable="box"); ax.grid(alpha=.2)
    save_figure(fig, args.output / "paired_occupancy.png")
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != checkpoint_hash:
        raise ValueError("source checkpoint changed during the test")
    print(report(args.output, summaries, paired_change), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
