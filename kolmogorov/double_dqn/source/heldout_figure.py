"""Summarize the locked DQN and equal-effort controls for all three objectives."""
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root=Path(sys.argv[1])
trials=(
    ("Smooth peak vorticity",root/"prospective/peak",1,"Gain in mean smooth peak"),
    ("Dissipation",root/"refinement/prospective/dissipation",1,"Gain in mean dissipation"),
    ("Low-dissipation occupancy",root/"prospective/low_occupancy",100,"Occupancy gain (percentage points)"),
)
fig,axes=plt.subplots(1,3,figsize=(12.6,4.2),sharey=True,layout="constrained")
controllers=("dqn","constant","random")
labels=("Double DQN","Constant mode 4","Shuffled timing")
colors=("#15547c","#a45025","#61667a")
for ax,(title,path,scale,axis_label) in zip(axes,trials):
    out=json.loads((path/"outcome.json").read_text())["heldout"]
    for y,(arm,color) in enumerate(zip(controllers,colors)):
        ci=out[arm]["paired"]
        ax.errorbar(ci["mean"]*scale,y,
                    xerr=[[(ci["mean"]-ci["lower"])*scale],[(ci["upper"]-ci["mean"])*scale]],
                    capsize=4,fmt="o",color=color,linewidth=1.8)
    ax.axvline(0,color="#606060",ls="--",lw=1)
    ax.grid(axis="x",color="#e9e9e9")
    ax.set(xlabel=axis_label,title=f"{title}\n{out['dqn']['total']} paired starts · effort {out['dqn']['effort']:.5f}")
    ax.set_ylim(2.4,-.4)
axes[0].set_yticks(range(3),labels)
fig.suptitle("Held-out gains over zero control · 25 Lyapunov times · 95% paired bootstrap intervals")
fig.savefig(root/"heldout_comparison.png",dpi=185)
