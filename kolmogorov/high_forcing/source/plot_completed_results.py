"""Plot forcing qualification and paired effects from completed queue outputs."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

TITLES = {"dissipation": "Dissipation", "peak": "Peak vorticity"}
CANDIDATE = "#35728b"
SELECTED = "#d76837"
POSITIVE = "#186951"
NEGATIVE = "#a54845"


def read(path):
    return json.loads(path.read_text())


def format_axes(ax):
    ax.grid(axis="y", alpha=.23)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)


def plot_forcing(root, runs, tolerance):
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.7), layout="constrained",
                             gridspec_kw={"width_ratios": [1.35, 1]})
    for (name, data), (dev, conf) in zip(runs.items(), axes):
        target = data["rms_target"]
        low, high = target * (1 - tolerance), target * (1 + tolerance)
        for ax in (dev, conf):
            ax.axhspan(low, high, color="#b9dcd1", alpha=.5)
            ax.axhline(target, color=POSITIVE, linestyle="--", linewidth=1)
            format_axes(ax)
        measured = sorted(
            [(a["config"]["penalty"], a["metrics"]["rms_action"])
             for a in data["arms"] if a["metrics"].get("rms_action") is not None]
        )
        penalties, rms_values = zip(*measured)
        dev.set(xscale="log", title=f"{TITLES[name]} · development", xlabel="Forcing penalty λ",
                ylabel="Realized RMS actuator norm", ylim=(0, max(rms_values) * 1.12))
        dev.scatter(penalties, rms_values, color=CANDIDATE, s=35, zorder=3)
        selected = data.get("selected")
        if selected:
            x = selected["config"]["penalty"]
            y = selected["metrics"]["rms_action"]
            dev.scatter([x], [y], marker="D", color=SELECTED, s=60, zorder=4)
            dev.annotate(f"Selected λ = {x:.5f}", (x, y), xytext=(6, 12),
                         textcoords="offset points", fontsize=9)
        confirmation = list(data["outcome"]["confirmation"].items())
        positions = np.arange(len(confirmation))
        values = [m.get("rms_action", float("nan")) for _, m in confirmation]
        colors = [CANDIDATE if low <= value <= high else NEGATIVE for value in values]
        conf.scatter(positions, values, c=colors, s=53, zorder=3)
        for i, value in zip(positions, values):
            if np.isfinite(value):
                conf.annotate(f"{value:.3f}", (i, value), xytext=(0, 8),
                              textcoords="offset points", ha="center", fontsize=9)
        conf.set(xticks=positions, xticklabels=[seed for seed, _ in confirmation],
                 title=f"{TITLES[name]} · independent confirmation",
                 xlabel="Training seed · 16 starting fields each")
        conf.set_xlim(-.55, len(confirmation) - .45)
        finite = [value for value in values if np.isfinite(value)]
        lo, hi = min([low, *finite]), max([high, *finite])
        space = max((hi - lo) * .25, .05)
        conf.set_ylim(lo - space, hi + space)
        conf.text(.98, .05, f"Target {target:.3f} · ±{tolerance:.0%} band",
                  transform=conf.transAxes, ha="right", va="bottom", fontsize=9, color=POSITIVE)
    fig.suptitle("Forcing calibration and independent confirmation", fontsize=16, fontweight="bold")
    fig.savefig(root / "forcing_calibration_and_confirmation.png", dpi=175)
    plt.close(fig)


def verify_paired_effort(folder):
    with np.load(folder / "dqn.npz") as dqn, np.load(folder / "constant.npz") as const:
        assert dqn["action"].shape[0] == 24
        dqn_effort = np.square(dqn["action"]).sum(axis=(1, 2))
        constant_effort = np.square(const["action"]).sum(axis=(1, 2))
        np.testing.assert_allclose(dqn_effort, constant_effort, rtol=1e-12)
        assert np.isfinite(dqn["peak"]).all() and np.isfinite(const["peak"]).all()


def plot_peak(root, outcome):
    verify_paired_effort(root / "peak" / "heldout")
    arms = outcome["heldout"]
    labels = ["Uncontrolled", "Original low-forcing DQN", "High-forcing DQN", "Effort-matched constant"]
    values = [arms["dqn"]["zero"], arms["low"]["score"], arms["dqn"]["score"], arms["constant"]["score"]]
    fig, (scores, differences) = plt.subplots(1, 2, figsize=(12.2, 4.3), layout="constrained",
                                             gridspec_kw={"width_ratios": [1, 1.18]})
    row = np.arange(4)
    scores.scatter(values, row, s=65, color=["#676b75", "#c4712d", POSITIVE, "#8c66a8"], zorder=3)
    for x, y in zip(values, row):
        scores.annotate(f"{x:.2f}", (x, y), xytext=(8, 0), textcoords="offset points", va="center")
    scores.set(yticks=row, yticklabels=labels, xlim=(min(values) - .4, max(values) + 1.12),
               xlabel="Mean smooth peak |ω|", title="Mean across 24 matched starts")
    scores.invert_yaxis()
    comparisons = [("Uncontrolled", arms["dqn"]["paired"]),
                   ("Original low-forcing DQN", arms["dqn_minus_low"]),
                   ("Effort-matched constant", arms["dqn_minus_constant"])]
    differences.axvline(0, linestyle="--", color="#676b75", linewidth=1)
    for i, (_, sample) in enumerate(comparisons):
        mean, low, high = (sample[k] for k in ("mean", "lower", "upper"))
        color = POSITIVE if low > 0 else NEGATIVE if high < 0 else "#676b75"
        differences.errorbar(mean, i, xerr=[[mean-low], [high-mean]], fmt="o", color=color,
                             capsize=3, markersize=7, linewidth=1.6)
        differences.annotate(f"{mean:+.2f} [{low:+.2f}, {high:+.2f}]", (mean, i),
                             xytext=(0, 11), textcoords="offset points", ha="center", fontsize=9)
    differences.set(yticks=range(3), yticklabels=[label for label, _ in comparisons],
                    ylim=(2.45, -.48), xlim=(-1.65, 5.1), xlabel="High-forcing DQN minus comparator",
                    title="Paired gain and bootstrap 95% interval")
    for ax in (scores, differences):
        format_axes(ax)
    fig.suptitle(f"Peak-vorticity held-out evaluation · 25 Lyapunov times · matched RMS {arms['dqn']['rms_action']:.3f}",
                 fontsize=15, fontweight="bold")
    fig.savefig(root / "peak_heldout_comparison.png", dpi=175)
    plt.close(fig)


def plot_dissipation(root, outcome):
    confirmation = outcome["confirmation"]
    seeds = list(confirmation)
    fig, ax = plt.subplots(figsize=(8.2, 3.8), layout="constrained")
    for i, seed in enumerate(seeds):
        stats = confirmation[seed]["paired"]
        mean, low, high = (stats[k] for k in ("mean", "lower", "upper"))
        ax.errorbar(mean, i, xerr=[[mean-low], [high-mean]], color=CANDIDATE,
                    fmt="o", linewidth=1.6, capsize=3)
        ax.annotate(f"{mean:+.3f} [{low:+.3f}, {high:+.3f}]", (high, i),
                    xytext=(9, 0), textcoords="offset points", va="center", fontsize=9)
    ax.axvline(0, linewidth=1, linestyle="--", color="#676b75")
    ax.set(yticks=range(len(seeds)), yticklabels=[f"Seed {seed}" for seed in seeds],
           xlim=(-.015, .29), ylim=(len(seeds)-.5, -.5),
           xlabel="Mean dissipation gain over uncontrolled flow")
    ax.set_title("Dissipation confirmation · 16 starts per seed", loc="left",
                 fontsize=14, fontweight="bold", pad=12)
    format_axes(ax)
    fig.text(.5, .01, "Paired bootstrap 95% intervals. All seeds exceeded the forcing band.",
             ha="center", fontsize=9)
    fig.get_layout_engine().set(rect=(0, .05, 1, .95))
    fig.savefig(root / "dissipation_confirmation_effect.png", dpi=175)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    root = parser.parse_args().output
    cases = {}
    for name in TITLES:
        cases[name] = read(root / name / "calibration.json")
        cases[name]["outcome"] = read(root / name / "outcome.json")
    tolerance = read(root / "queue.json")["relative_target_tolerance"]
    plot_forcing(root, cases, tolerance)
    plot_peak(root, cases["peak"]["outcome"])
    plot_dissipation(root, cases["dissipation"]["outcome"])


if __name__ == "__main__":
    main()
