"""Render 25-Lyapunov-time trajectory comparisons from saved DQN actions."""
import csv
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter, FuncAnimation
import numpy as np

from kolmogorov import Kolmogorov, LYAPUNOV_TIME
from prepare import save
from run import DT, load_npz

LABELS = {"peak": "Smooth peak |ω|", "dissipation": "Dissipation D"}
COLORS = {"Uncontrolled": "#565b66", "High-authority DQN": "#008578", "Matched constant": "#8c66a8",
          "Original low-forcing DQN": "#c4712d"}
INTERVAL = 0.5
FRAME_EVERY = 10
FPS = 30


def metric(task, arm):
    return arm["D"][0] if task == "dissipation" else arm["peak"][0]


def time(arm):
    return np.arange(1, arm["D"].shape[1] + 1) * DT / LYAPUNOV_TIME


def render_comparison(out, task, data, target, normal):
    fig, axes = plt.subplots(4, 1, figsize=(11, 9.4), layout="constrained", sharex=True)
    command = data["High-authority DQN"]["action"][0]
    intervals = np.arange(len(command)) * INTERVAL / LYAPUNOV_TIME
    for name, arm in data.items():
        t = time(arm)
        axes[0].plot(t, metric(task, arm), label=name, color=COLORS[name], lw=1)
        secondary = arm["peak"][0] if task == "dissipation" else arm["D"][0]
        axes[1].plot(t, secondary, color=COLORS[name], lw=1)
        coefficient_norm = np.linalg.norm(arm["action"][0], axis=-1)
        axes[3].step(intervals, coefficient_norm, where="post", color=COLORS[name], lw=1, label=name)
    axes[0].set_ylabel(LABELS[task])
    axes[0].legend(loc="upper right", fontsize=8, ncol=2)
    axes[1].set_ylabel(LABELS["peak" if task == "dissipation" else "dissipation"])
    for mode, series in enumerate(command.T, 4):
        axes[2].step(intervals, series, where="post", label=f"mode {mode}", lw=0.85)
    axes[2].set_ylabel("DQN coefficient")
    axes[2].legend(loc="upper right", ncol=4, fontsize=8)
    axes[3].axhline(target, ls="--", color="0.35", lw=1, label=f"Patrick RMS reference {target:g}")
    axes[3].set(xlabel="Time (Lyapunov times)", ylabel="Action norm", xlim=(0, 25))
    axes[3].legend(loc="upper right", fontsize=8, ncol=2)
    for ax in axes:
        ax.grid(alpha=0.22)
    reference = .2 if task == "dissipation" else float(normal["peak_threshold"])
    axes[0].axhline(reference, ls="--", lw=0.8, color="0.35")
    fig.suptitle(f"{LABELS[task]} · regenerated movie start 1 (development illustration)")
    fig.savefig(out / "25tl_time_series.png", dpi=155)
    plt.close(fig)
    with (out / "movie_seed1" / "actuator_history.csv").open("w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(("arm", "time_lyapunov", "a4", "a5", "a6", "a7", "coefficient_norm"))
        for name, arm in data.items():
            for when, a in zip(intervals, arm["action"][0]):
                writer.writerow((name, when, *a, np.linalg.norm(a)))


def movie_fields(start, action, path):
    if path.exists():
        return load_npz(path)["frames"]
    flow = Kolmogorov(dt=DT)
    substeps = round(INTERVAL / DT)
    assert substeps % FRAME_EVERY == 0

    @jax.jit
    def advance(state, command):
        def frame(w, _):
            next_w = jax.lax.fori_loop(0, FRAME_EVERY, lambda _, x: flow.step(x, command), w)
            return next_w, flow.vorticity(next_w)
        return jax.lax.scan(frame, state, None, length=substeps // FRAME_EVERY)

    w = jnp.asarray(start[0], dtype=jnp.complex64)
    blocks = [np.asarray(flow.vorticity(w))[None]]
    for command in action:
        if not np.isfinite(command).all():
            break
        w, block = advance(w, command)
        if not np.isfinite(np.asarray(w)).all():
            break
        blocks.append(np.asarray(block))
    frames = np.concatenate(blocks)
    save(path, frames=frames)
    return frames


def deliver_movie(out, task, data, start, normal):
    name = "High-authority DQN"
    control = data[name]
    movie_path = out / "25tl_vorticity.mp4"
    if movie_path.exists():
        return
    zero = data["Uncontrolled"]
    folder = out / "movie_seed1"
    c_fields = movie_fields(start, control["action"][0], folder / "dqn_frames.npz")
    u_fields = movie_fields(start, zero["action"][0], folder / "zero_frames.npz")
    count = min(len(c_fields), len(u_fields))
    if count < 2:
        raise RuntimeError("The selected policy and zero baseline share no finite movie interval")
    vmax = float(np.quantile(np.abs(np.concatenate([c_fields.ravel(), u_fields.ravel()])), .999))
    vmax = max(vmax, 1.0)
    figure = plt.figure(figsize=(11, 9.4), dpi=100, layout="constrained")
    grid = figure.add_gridspec(3, 2, height_ratios=(2.3, 1, .75))
    top = [figure.add_subplot(grid[0, k]) for k in range(2)]
    images = [ax.imshow(fields[0].T, origin="lower", cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                       interpolation="bilinear", extent=(0, 2*np.pi, 0, 2*np.pi))
              for ax, fields in zip(top, (c_fields, u_fields))]
    for ax in top:
        ax.set(xticks=[], yticks=[])
    figure.colorbar(images[1], ax=top, shrink=.85, label="Vorticity ω")
    qax = figure.add_subplot(grid[1, :])
    aax = figure.add_subplot(grid[2, :], sharex=qax)
    for label, arm in data.items():
        qax.plot(time(arm), metric(task, arm), label=label, color=COLORS[label], lw=1)
    tctrl = np.arange(len(control["action"][0])) * INTERVAL / LYAPUNOV_TIME
    for mode, a in enumerate(control["action"][0].T, 4):
        aax.step(tctrl, a, where="post", label=f"a (k={mode})", lw=.9)
    reference = .2 if task == "dissipation" else float(normal["peak_threshold"])
    qax.axhline(reference, color="0.3", ls="--", lw=.75)
    qax.set(xlim=(0, 25), ylabel=LABELS[task])
    aax.set(xlabel="Time (Lyapunov times)", ylabel="DQN coefficient")
    qax.legend(loc="upper right", fontsize=8, ncol=2)
    aax.legend(loc="upper right", fontsize=8, ncol=4)
    for ax in (qax, aax):
        ax.grid(alpha=.22)
    cursors = [ax.axvline(0, lw=.9, color="0.22") for ax in (qax, aax)]
    title = figure.suptitle("")
    fields_pair = (c_fields, u_fields)
    series_pair = (metric(task, control), metric(task, zero))
    names = ("Double DQN", "Uncontrolled")
    dots = [qax.plot([], [], "o", color=COLORS[key], ms=5, zorder=10)[0]
            for key in (name, "Uncontrolled")]
    completed = count == 2001

    def update(index):
        tl = index * FRAME_EVERY * DT / LYAPUNOV_TIME
        position = max(0, index * FRAME_EVERY - 1)
        for ax, image, arr, series, dot, label in zip(top, images, fields_pair, series_pair, dots, names):
            image.set_data(arr[index].T)
            value = series[min(position, len(series) - 1)]
            if index == 0:
                dot.set_data([], [])
                ax.set_title(label + " · initial field")
            else:
                dot.set_data([tl], [value])
                ax.set_title(f"{label} · {value:.3f}")
        for cursor in cursors:
            cursor.set_xdata([tl, tl])
        suffix = "" if completed else " · partial (instability)"
        title.set_text(f"{LABELS[task]} · movie start 1 · {tl:05.2f} Lyapunov times{suffix}")
        return [*images, *cursors, *dots, title]

    update(0)
    figure.canvas.draw()
    figure.set_layout_engine("none")
    temp = movie_path.with_name(".25tl_vorticity.tmp.mp4")
    movie = FuncAnimation(figure, update, frames=count, interval=1000/FPS)
    try:
        if not FFMpegWriter.isAvailable():
            raise RuntimeError("The local ffmpeg writer is unavailable")
        movie.save(temp, writer=FFMpegWriter(fps=FPS, codec="h264",
                   extra_args=["-pix_fmt", "yuv420p", "-movflags", "+faststart"]), dpi=100)
        temp.replace(movie_path)
        print(f"wrote {movie_path}: {count} frames at {FPS} fps", flush=True)
    finally:
        plt.close(figure)
