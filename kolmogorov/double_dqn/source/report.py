"""Render experimental artifacts already produced by the DQN pipeline."""
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np

TASKS = ("peak","dissipation","low_occupancy")
LABELS = {"peak":"Mean smooth peak vorticity","dissipation":"Mean dissipation",
          "low_occupancy":"Low-dissipation occupancy (%)"}


def read(path):
    return json.loads(path.read_text())


def record(path):
    with np.load(path,allow_pickle=False) as file:
        return dict(file)


def show(x, percent=False):
    if x is None:
        return "—"
    return f"{100*x:.2f}%" if percent else f"{x:.5g}"


def gain(x, task):
    return f"{100*x:+.2f} pp" if task=="low_occupancy" else f"{x:+.5g}"


def frontier(ax,task,rows):
    complete=sorted([(m["effort"],m["score"],name) for name,m in rows if m["score"] is not None])
    points=[]
    for effort,value,name in complete:
        if not points or value>points[-1][1]:
            points.append((effort,value))
        y=value*(100 if task=="low_occupancy" else 1)
        ax.scatter(effort,y,color="#1b6789",s=28)
        ax.annotate(name.replace("_"," "),(effort,y),xytext=(4,3),textcoords="offset points",fontsize=7)
    if points:
        x,y=np.asarray(points).T
        ax.plot(x,y*(100 if task=="low_occupancy" else 1),color="#1b6789",alpha=.7)
    ax.axvline(.005,color=".3",ls="--",lw=1)
    ax.set(xlabel="Mean-square physical force",ylabel=LABELS[task])
    ax.margins(x=.18,y=.20)


def heldout_figures(out,task,folder,protocol):
    held=folder/"heldout"
    if not (held/"dqn.npz").exists():
        return
    data={"zero":record(next(held.glob("uncontrolled_*.npz"))),"DQN":record(held/"dqn.npz")}
    for which in ("constant","random"):
        path=held/f"{which}.npz"
        if path.exists():
            data[which]=record(path)
    if "frames" not in data["zero"] or "frames" not in data["DQN"]:
        return
    fig,axes=plt.subplots(3,1,figsize=(10,7.6),sharex=True,layout="constrained")
    for name,r in data.items():
        t=.01*np.arange(1,r["D"].shape[1]+1)/8
        axes[0].plot(t,r["peak"][0],label=name,lw=.9)
        axes[1].plot(t,r["D"][0],lw=.9)
        at=np.arange(r["action"].shape[1])*protocol["config"]["interval"]/8
        axes[2].plot(at,r["action"][0,:,0],lw=.85)
    a=data["DQN"]["action"][0]
    for mode in range(1,4):
        if np.any(np.nan_to_num(a[:,mode])!=0):
            axes[2].plot(at,a[:,mode],lw=.7,label=f"DQN mode {mode+4}")
    axes[0].legend(frameon=False,ncols=4)
    if axes[2].get_legend_handles_labels()[0]:
        axes[2].legend(frameon=False,ncols=3,fontsize=8)
    for ax,label in zip(axes,("Smooth peak |ω|","Dissipation","Applied modal coefficients")):
        ax.set_ylabel(label)
    if task=="low_occupancy":
        axes[1].axhline(.10712402388332001,color=".25",ls="--",lw=1)
    axes[2].set_xlabel("Lyapunov times")
    fig.suptitle(f"{task.replace('_',' ').capitalize()} · frozen held-out start 0")
    fig.savefig(out/f"{task}_time_series.png",dpi=175)
    plt.close(fig)
    zeros=data["zero"]["frames"]
    controlled=data["DQN"]["frames"]
    scale=float(np.nanquantile(np.abs(np.stack((zeros,controlled))),.99))
    fig,ax=plt.subplots(2,4,figsize=(11,5.4),layout="constrained")
    indices=np.linspace(0,len(zeros)-1,4,dtype=int)
    for i,(name,frames) in enumerate((("Zero",zeros),("Double DQN",controlled))):
        for j,k in enumerate(indices):
            shade=ax[i,j].imshow(frames[k].T,origin="lower",cmap="RdBu_r",vmin=-scale,vmax=scale)
            ax[i,j].set(title=f"{(2*k)/8:g} Tλ",xticks=[],yticks=[])
        ax[i,0].set_ylabel(name)
    fig.colorbar(shade,ax=ax.ravel(),label="Vorticity",extend="both")
    fig.savefig(out/f"{task}_vorticity.png",dpi=175)
    plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(6.5,3.3),layout="constrained")
    frames=(zeros,controlled)
    images=[a.imshow(x[0].T,origin="lower",cmap="RdBu_r",vmin=-scale,vmax=scale) for a,x in zip(ax,frames)]
    for p,label in zip(ax,("Zero control","Double DQN")):
        p.set(title=label,xticks=[],yticks=[])
    header=fig.suptitle("")
    def update(i):
        for image,x in zip(images,frames):
            image.set_data(x[i].T)
        header.set_text(f"Held-out start 0 · {2*i/8:g} Lyapunov times")
        return [*images,header]
    movie=FuncAnimation(fig,update,frames=range(0,len(zeros),2),interval=110)
    movie.save(out/f"{task}_vorticity.gif",writer=PillowWriter(fps=9),dpi=95)
    plt.close(fig)


def training_figures(out, records):
    fig,axes=plt.subplots(2,2,figsize=(12,7.5),layout="constrained")
    for task, rows in records.items():
        for i,(name,_) in enumerate(rows):
            trace=read(out/"development"/task/name/"training_history.json")
            for ax,(key,label) in zip(axes.ravel(),(("reward","Training reward"),("loss","Huber loss"),
                 ("eps","Exploration probability"),("active","Active decisions in replay block"))):
                ax.plot([p["transitions"] for p in trace],[p[key] for p in trace],
                        color=f"C{i}",lw=1,ls={"peak":"-","dissipation":"--","low_occupancy":":"}[task])
                ax.set(title=label,xlabel="Training transitions")
    fig.savefig(out/"dqn_training.png",dpi=175)
    plt.close(fig)


def main():
    out=Path(sys.argv[1])
    records={task:[(p.parent.name,read(p)) for p in sorted((out/"development"/task).glob("*/metrics.json"))]
             for task in TASKS}
    fig,axes=plt.subplots(1,3,figsize=(14,4.8),layout="constrained")
    for ax,(task,rows) in zip(axes,records.items()):
        frontier(ax,task,rows)
    fig.suptitle("Double DQN development effort–performance frontiers")
    fig.savefig(out/"dqn_frontier.png",dpi=175)
    plt.close(fig)
    if any(records.values()):
        training_figures(out,records)
    lines=["# Double DQN on Patrick’s Kolmogorov solver","",
           "The updated scope covers Double DQN only. No new BPTT results enter these comparisons.",""]
    cost=[]
    for task,rows in records.items():
        path=out/"prospective"/task
        result=read(path/"outcome.json") if (path/"outcome.json").exists() else {}
        lines += [f"## {task.replace('_',' ').capitalize()}","",result.get("state","Development or validation in progress.")+"","",
                  "| Development arm | Score | Zero | Mean-square force | Complete starts |",
                  "|---|---:|---:|---:|---:|"]
        for name,m in rows:
            lines.append(f"| {name} | {show(m['score'],task=='low_occupancy')} | {show(m['zero'],task=='low_occupancy')} | {show(m['effort'])} | {m['completed']}/{m['total']} |")
        if "confirmation" in result:
            lines.extend(["","| Independent training seed | Score | Mean-square forcing | Paired 95% gain interval |",
                          "|---|---:|---:|---:|"])
            for seed,m in result["confirmation"].items():
                interval=m["paired"]
                ci=f"[{gain(interval['lower'],task)}, {gain(interval['upper'],task)}]" if interval else "—"
                lines.append(f"| {seed} | {show(m['score'],task=='low_occupancy')} | {show(m['effort'])} | {ci} |")
        held=result.get("heldout",{})
        if held:
            lines.extend(["","| Held-out arm | Score | Mean-square forcing | Paired 95% gain interval vs zero |",
                          "|---|---:|---:|---:|"])
            for name,m in held.items():
                interval=m["paired"]
                ci=f"[{gain(interval['lower'],task)}, {gain(interval['upper'],task)}]" if interval else "—"
                lines.append(f"| {name} | {show(m['score'],task=='low_occupancy')} | {show(m['effort'])} | {ci} |")
            for name in ("constant","random"):
                m=held.get(name,{})
                ci=m.get("dqn_minus_baseline")
                if ci:
                    lines += ["",f"DQN versus {name} at equal per-start effort had a paired gain of {gain(ci['mean'],task)} with 95% CI [{gain(ci['lower'],task)}, {gain(ci['upper'],task)}]."]
            if not (out/f"{task}_vorticity.gif").exists():
                heldout_figures(out,task,path,read(path/"protocol.json"))
            lines+=["",f"[Time series]({task}_time_series.png) · [Snapshots]({task}_vorticity.png) · [Animation]({task}_vorticity.gif)"]
        lines.append("")
        candidates=list((out/"development"/task).glob("*/training_complete.json"))
        candidates+=list((path/"confirmation").glob("*/training_complete.json"))
        for p in sorted(candidates):
            m=read(p)
            cost.append(dict(task=task,configuration=p.parent.name,phase="confirm" if "confirmation" in p.parts else "development",**m))
        if held:
            r=record(path/"heldout/dqn.npz")
            cost.append(dict(task=task,configuration=read(path/"protocol.json")["config"]["name"],phase="heldout",
                             seconds=float(r["seconds"]),inference_seconds=float(r["inference_seconds"])))
    if cost:
        keys=list(dict.fromkeys(k for row in cost for k in row))
        with (out/"runtime.csv").open("w",newline="") as file:
            writer=csv.DictWriter(file,keys)
            writer.writeheader()
            writer.writerows(cost)
        phases=("development","confirm","heldout")
        fig,axes=plt.subplots(1,len(TASKS),figsize=(11,4.1),sharey=True,layout="constrained")
        for ax,task in zip(axes,TASKS):
            for i,phase in enumerate(phases):
                values=[x for x in cost if x["task"]==task and x["phase"]==phase]
                if values:
                    ax.scatter([i]*len(values),[v["seconds"] for v in values],color=f"C{i}")
                    inf=[v["inference_seconds"] for v in values if "inference_seconds" in v]
                    if inf:
                        ax.scatter([i]*len(inf),inf,facecolors="none",edgecolors="black",label="Inference including observations")
            ax.set(title=task.replace("_"," "),xticks=range(3),xticklabels=phases,yscale="log")
            if ax.get_legend_handles_labels()[0]:
                ax.legend(frameon=False,fontsize=7)
        axes[0].set_ylabel("Wall time (seconds)")
        fig.savefig(out/"runtime.png",dpi=175)
        plt.close(fig)
    protocol_path="Protocol.md" if (out/"Protocol.md").exists() else "../Protocol.md"
    lines += [f"[Protocol]({protocol_path}) · [Development frontier](dqn_frontier.png) · [Training curves](dqn_training.png) · [Runtime](runtime.csv)",""]
    temp=out/"Results.tmp"
    temp.write_text("\n".join(lines))
    temp.replace(out/"Results.md")


if __name__=="__main__":
    main()
