"""Fixed illustrative cases and aggregate plots for the burst campaign."""
import json
import os
from pathlib import Path
import subprocess

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter, FuncAnimation
import numpy as np

from eval_campaign import load
from kolmogorov import Kolmogorov, LYAPUNOV_TIME
from prepare import save


DT = .01
INTERVAL = .5
THRESHOLD = .2
COLORS = {"live": "#00897e", "zero": "#5e646c", "throttle": "#7956a7",
          "best_constant": "#bd7020", "flat_eq": "#387cac"}
LABELS = {"live": "Double DQN", "zero": "Uncontrolled", "throttle": "Effort-matched throttle",
          "best_constant": "Development-selected constant", "flat_eq": "Effort-matched flat"}


def record_one(folder, key, index):
    paths = sorted((folder / key).glob("batch_*.npz"))
    lane = index
    for path in paths:
        batch = load(path)
        if lane < len(batch["D"]):
            return {k: v[lane] for k, v in batch.items()}
        lane -= len(batch["D"])
    raise RuntimeError(f"Illustrative lane missing in {folder / key}")


def first_onset(d):
    return next(iter(np.flatnonzero((d[1:] > THRESHOLD) & (d[:-1] <= THRESHOLD)) + 1), None)


def plot_times(directory, label, arms, include_zoom=True):
    for zoom in (False, True) if include_zoom else (False,):
        fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True, layout="constrained")
        x = np.arange(len(arms["zero"]["D"])) * DT / LYAPUNOV_TIME
        for key, arm in arms.items():
            axes[0].plot(x[:len(arm["D"])], arm["D"], label=LABELS[key], color=COLORS[key], lw=1)
            t = np.arange(len(arm["action"])) * INTERVAL / LYAPUNOV_TIME
            axes[2].step(t, np.linalg.norm(arm["action"], axis=-1), where="post", color=COLORS[key], lw=.9)
        t = np.arange(len(arms["live"]["action"])) * INTERVAL / LYAPUNOV_TIME
        for k, coef in enumerate(arms["live"]["action"].T, 4):
            axes[1].step(t, coef, where="post", label=f"Mode {k}", lw=.85)
        axes[0].axhline(THRESHOLD, color=".3", ls="--", label="D = 0.2")
        for ax, ylabel in zip(axes, ("Dissipation D", "DQN coefficients", "Actuator norm")):
            ax.set_ylabel(ylabel)
            ax.grid(alpha=.25)
        axes[0].legend(fontsize=8, ncols=2)
        axes[1].legend(fontsize=8, ncols=4)
        axes[2].set_xlabel("Lyapunov times")
        onset = first_onset(arms["zero"]["D"])
        if zoom and onset is not None:
            center = onset * DT / LYAPUNOV_TIME
            axes[2].set_xlim(max(0,center-1.2), min(x[-1],center+1.2))
            for ax in axes:
                ax.axvline(center, color="0.5", ls=":", lw=.8)
        elif zoom:
            plt.close(fig)
            continue
        else:
            axes[2].set_xlim(0,x[-1])
        fig.suptitle(label)
        fig.savefig(directory / ("burst_zoom.png" if zoom else "time_series.png"), dpi=150)
        plt.close(fig)


def fields_for(start, action, cache):
    if cache.exists():
        return load(cache)["frames"]
    flow=Kolmogorov(dt=DT)
    @jax.jit
    def interval(w, command):
        def step_group(w, _):
            w=jax.lax.fori_loop(0,10,lambda _,z:flow.step(z,command),w)
            return w,flow.vorticity(w)
        return jax.lax.scan(step_group,w,None,length=5)
    w=jnp.asarray(start,dtype=jnp.complex64)
    blocks=[np.asarray(flow.vorticity(w))[None]]
    for a in action:
        if not np.isfinite(a).all():
            break
        w, frames=interval(w,a)
        if not np.isfinite(np.asarray(frames)).all():
            break
        blocks.append(np.asarray(frames))
    result=np.concatenate(blocks)
    save(cache,frames=result)
    return result


def movie(directory, arms, start, label):
    existing = Path(os.environ["PATRICK_LEGACY"]).parents[1] / "patrick-jobs/authority/bin/ffmpeg"
    ffmpeg = os.environ.get("BURST_FFMPEG", str(existing) if existing.exists() else "ffmpeg")
    plt.rcParams["animation.ffmpeg_path"]=ffmpeg
    fields=[fields_for(start,arms[k]["action"],directory/f"{k}_frames.npz") for k in ("live","zero")]
    n=min(map(len,fields))
    scale=float(np.quantile(np.abs(np.concatenate([x[:n].ravel() for x in fields])),.999))
    fig=plt.figure(figsize=(11,9.4),dpi=100,layout="constrained")
    grid=fig.add_gridspec(3,2,height_ratios=(2.2,1,1))
    axes=[fig.add_subplot(grid[0,i]) for i in range(2)]
    images=[ax.imshow(f[0].T,origin="lower",cmap="RdBu_r",vmin=-scale,vmax=scale,
                      extent=(0,2*np.pi,0,2*np.pi),interpolation="bilinear") for ax,f in zip(axes,fields)]
    for ax,title in zip(axes,("Double DQN","Uncontrolled")):
        ax.set(title=title,xticks=[],yticks=[])
    fig.colorbar(images[1],ax=axes,label="Vorticity",shrink=.88)
    d_ax=fig.add_subplot(grid[1,:])
    a_ax=fig.add_subplot(grid[2,:],sharex=d_ax)
    for k,r in arms.items():
        d_ax.plot(np.arange(len(r["D"]))*DT/LYAPUNOV_TIME,r["D"],label=LABELS[k],color=COLORS[k],lw=.9)
    d_ax.axhline(THRESHOLD,ls="--",color=".32",label="D = 0.2")
    cmd=arms["live"]["action"]
    t=np.arange(len(cmd))*INTERVAL/LYAPUNOV_TIME
    for k,coef in enumerate(cmd.T,4):
        a_ax.step(t,coef,where="post",label=f"Mode {k}",lw=.7)
    a_ax.step(t,np.linalg.norm(cmd,axis=-1),where="post",color=".2",label="Actuator norm",lw=.9)
    d_ax.set(ylabel="Dissipation D",xlim=(0,25))
    a_ax.set(ylabel="Action",xlabel="Lyapunov times")
    for ax in (d_ax,a_ax):
        ax.grid(alpha=.22)
        ax.legend(ncols=3,fontsize=8)
    cursors=[ax.axvline(0,color=".15",lw=.8) for ax in (d_ax,a_ax)]
    title=fig.suptitle("")
    def draw(i):
        t=i*10*DT/LYAPUNOV_TIME
        for image,field in zip(images,fields):
            image.set_data(field[i].T)
        for line in cursors:
            line.set_xdata([t,t])
        title.set_text(f"{label} · {t:.2f} Lyapunov times"+("" if n==2001 else " · partial"))
    draw(0);fig.canvas.draw();fig.set_layout_engine("none")
    destination=directory/"vorticity_25tl.mp4"
    if not destination.exists():
        temp=directory/"vorticity_partial_write.mp4"
        FuncAnimation(fig,draw,frames=n,interval=1000/30).save(temp,writer=FFMpegWriter(fps=30,codec="h264",extra_args=["-pix_fmt","yuv420p","-movflags","+faststart"]))
        temp.replace(destination)
    plt.close(fig)
    gif=directory/"vorticity_25tl.gif"
    if not gif.exists():
        subprocess.run([ffmpeg,"-hide_banner","-loglevel","error","-y","-i",str(destination),
                        "-vf","fps=10,scale=680:-1:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse",
                        str(gif)],check=True)


def aggregate(out, design):
    folder=out/"confirmation50"
    summary=json.loads((folder/"aggregate.json").read_text())
    fig, axes=plt.subplots(1,2,figsize=(10,4.8),layout="constrained")
    for group, comparisons in summary.items():
        zero=comparisons.get("zero",{})
        rate, eff = zero.get("onsets_per_TL",{}),zero.get("mean_action_norm",{})
        effort=eff.get("dqn_mean")
        if effort is None or rate.get("dqn_mean") is None:
            continue
        axes[0].scatter(effort,rate["dqn_mean"],color="#00897e")
        axes[0].annotate(group.replace("_lambda_"," λ="),(effort,rate["dqn_mean"]),xytext=(3,4),textcoords="offset points",fontsize=7)
        matched=comparisons.get("flat_eq",{}).get("integrated_excess",{})
        if matched.get("ci95") is not None:
            center=matched["dqn_minus_comparator"]
            lo,hi=matched["ci95"]
            axes[1].errorbar(center,group.replace("_lambda_"," λ="),xerr=[[center-lo],[hi-center]],fmt="o",color="#00897e")
    bptt=design["reference_bptt"]["50_TL"]
    for key,value in bptt.items():
        if "mean_actuator_norm" in value:
            axes[0].scatter(value["mean_actuator_norm"],value["burst_onsets_per_TL"],marker="s",color="#7956a7")
            axes[0].annotate("BPTT "+key,(value["mean_actuator_norm"],value["burst_onsets_per_TL"]),xytext=(4,6),textcoords="offset points",fontsize=8)
    axes[0].set(xlabel="Mean instantaneous actuator norm",ylabel="Burst onsets per Lyapunov time",title="50-TL effort and bursts")
    axes[1].axvline(0,color=".45",ls="--",lw=.8)
    axes[1].set(xlabel="DQN minus effort-matched flat",title="Integrated excess · paired 95% CI")
    for ax in axes:
        ax.grid(alpha=.22)
    fig.savefig(out/"burst_summary_and_frontier.png",dpi=160)
    plt.close(fig)


def make_figures(out, policies, design):
    aggregate(out,design)
    eval_root=out/"evaluation25"
    example=design["confirmation_illustrative_index"]
    start_file=eval_root/"starts"/"batch_0000.npz"
    for row in policies:
        job=row["job"]
        if job["penalty"]!=1 or job["seed"]!=design["training_seeds"][0]:
            continue
        source=eval_root/job["id"]
        directory=out/"figures"/job["id"]
        directory.mkdir(parents=True,exist_ok=True)
        arms={"zero":record_one(eval_root,"shared_zero",example),"live":record_one(source,"live",example)}
        for key in ("throttle","flat_eq","best_constant"):
            if (source/key).exists():
                arms[key]=record_one(source,key,example)
        label=f"Modes {job['modes']} · λ=1 · fixed evaluation start {example}"
        plot_times(directory,label,arms)
        movie(directory,arms,load(start_file)["omega_hat"][example],label)
        original=Path(row["policy"]).parent/"matched_evaluation"
        if (original/"zero.npz").exists():
            pre={}
            for key in ("zero","live","throttle","flat_eq","best_constant"):
                path=original/f"{key}.npz"
                if path.exists():
                    data=load(path);idx=design["preburst_illustrative_index"]
                    pre[key]={k:data[k][idx] for k in ("D","action")}
            pre_dir=directory/"preburst"
            pre_dir.mkdir(exist_ok=True)
            plot_times(pre_dir,f"Prespecified pre-burst start {design['preburst_illustrative_index']}",pre)
