"""Small plotting helpers that do not import PyTorch or construct an agent."""
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator


def save_figure(figure, path: Path) -> None:
    figure.tight_layout()
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def plot_histogram(evaluations: dict, output: Path, reference_fraction: float = .51) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    bins = np.linspace(0, 1, 21)
    for label, evaluation in evaluations.items():
        values = np.asarray(evaluation["episode_negative_lobe_percentages"]) / 100
        if np.histogram(values, bins=bins)[0].sum() != len(values):
            plt.close(fig)
            raise ValueError("histogram must account for every initial condition")
        ax.hist(values, bins=bins, histtype="step", linewidth=2, label=f"{label} (n={len(values)})")
    ax.axvline(reference_fraction, color="gray", linestyle="--", linewidth=1,
               label=f"{100 * reference_fraction:g}% reference")
    ax.set(xlabel="Fraction of time in negative lobe (x < 0)", ylabel="Number of initial conditions",
           title="Negative-lobe occupancy over 20 Lyapunov times per IC", xlim=(0, 1))
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(alpha=.2)
    ax.legend()
    save_figure(fig, output)
