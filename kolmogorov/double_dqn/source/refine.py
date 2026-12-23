"""One mode-4 refinement after a failed first confirmation, on fresh panels."""
import argparse
import fcntl
import math
from pathlib import Path

import numpy as np
from scipy.stats import norm
import torch

from agent import DoubleDQN
from prepare import make_panel
from protocol import paired_ci
from run import (CAP, DT, DURATION, TASKS, Simulator, atomic, configs, file_hash,
                 load_npz, matched, pilot, read, rollout, score, score_gate,
                 summarize, train, zero_rollout)


def fit_refinement(root, task, fit, dev, normal):
    # Repeatable, physics-motivated contrast selected only on development data.
    reference=configs()[0]
    change=dict(reference,amplitude=.098,levels=[.25,.5,.75,1.],penalty=.025,
                budget=24000,axis_only=True,drive_only=True,
                signs=[-1] if task=="low_occupancy" else [1])
    arms=[dict(change,name="drive_speed",obs="speed"),
          dict(change,name="drive_uv",obs="uv",penalty=.09)]
    options=[]
    for conf in arms:
        metric=pilot(root,task,conf,8201,fit,dev,normal)
        print("refined development",task,conf["name"],metric,flush=True)
        if score_gate(task,metric,False):
            options.append((conf,metric))
    return max(options,key=lambda x:(x[1]["paired"]["lower"],-x[1]["effort"]))[0] if options else None


def evaluate_continuation(root,output,task,fit,dev,normal):
    first=root/"prospective"/task
    original=read(first/"outcome.json")
    if (first/"locked.json").exists() or original["state"]=="held-out gate passed":
        return
    trial=output/"prospective"/task
    trial.mkdir(parents=True,exist_ok=True)
    outcome=trial/"outcome.json"
    if outcome.exists():
        return
    conf=fit_refinement(output,task,fit,dev,normal)
    if conf is None:
        atomic(outcome,dict(state="No development-eligible drive-only refinement"))
        return
    devroll=load_npz(output/"development"/task/conf["name"]/"rollout.npz")
    sim=Simulator(DT,conf["interval"],conf["obs"])
    devzero=zero_rollout(output/"development",sim,dev)
    delta=score(task,devroll)[0]-score(task,devzero)[0]
    effect={"peak":.5,"dissipation":.01,"low_occupancy":.06}[task]
    sd=1.2*float(delta.std(ddof=1))
    count=max(32,8*math.ceil(((norm.ppf(.975)+norm.ppf(1-.2/3))*sd/effect)**2/8))
    training_seeds=[8211,8212,8213]
    index=TASKS.index(task)
    plan=dict(task=task,config=conf,development_seed=8201,train_seeds=training_seeds,
              evaluation_starts=count,confirmation_rng=28300+index,heldout_rng=29200+index,
              fixed_heldout_seed=training_seeds[0],evaluation_duration=DURATION,
              dt=DT,verification_dt=.001,cap=CAP,development_sd=sd,design_gain=effect)
    protocol=trial/"protocol.json"
    if protocol.exists() and read(protocol)!=plan:
        raise RuntimeError("Refinement protocol changed")
    if not protocol.exists():
        atomic(protocol,plan)
    print("refinement prospective",task,count,flush=True)
    confirm=trial/"confirmation"
    confirm.mkdir(exist_ok=True)
    initial=make_panel(trial,"confirmation_starts",count,plan["confirmation_rng"])
    zero=zero_rollout(confirm,sim,initial)
    confirmation={}
    for seed in training_seeds:
        model=train(confirm/str(seed),task,conf,seed,fit,normal,conf["budget"])
        policy=DoubleDQN.from_state(torch.load(model,weights_only=False))
        observed=rollout(confirm/f"{seed}.npz",sim,initial,agent=policy)
        confirmation[str(seed)]=summarize(task,observed,zero)
        print("refined confirmation",task,seed,confirmation[str(seed)],flush=True)
    confirmation_file=confirm/"metrics.json"
    atomic(confirmation_file,confirmation)
    if not all(score_gate(task,m,True) for m in confirmation.values()):
        atomic(outcome,dict(state="Refined confirmation gate not met",confirmation=confirmation))
        return
    model=confirm/str(plan["fixed_heldout_seed"])/"policy.pt"
    locked=trial/"locked.json"
    lock=dict(protocol=file_hash(protocol),confirmation=file_hash(confirmation_file),policy=file_hash(model))
    if locked.exists():
        if read(locked)!=lock:
            raise RuntimeError("Refinement held-out lock changed")
    else:
        atomic(locked,lock)
    held=trial/"heldout"
    held.mkdir(exist_ok=True)
    states=make_panel(trial,"heldout_starts",count,plan["heldout_rng"])
    policy=DoubleDQN.from_state(torch.load(model,weights_only=False))
    zero=zero_rollout(held,sim,states)
    dqn=rollout(held/"dqn.npz",sim,states,agent=policy,frames=True)
    metrics={"dqn":summarize(task,dqn,zero)}
    if metrics["dqn"]["completed"]==count:
        for name, commands in matched(dqn["action"],task,plan["heldout_rng"]).items():
            comparison=rollout(held/f"{name}.npz",sim,states,schedule=commands,frames=True)
            m=summarize(task,comparison,zero)
            m["dqn_minus_baseline"]=paired_ci(score(task,dqn)[0],score(task,comparison)[0]) if m["paired"] else None
            metrics[name]=m
    fine=Simulator(.001,conf["interval"],conf["obs"])
    z=rollout(held/"fine_zero.npz",fine,states[:8])
    q=rollout(held/"fine_dqn.npz",fine,states[:8],agent=policy)
    metrics["fine_step_prefix"]=summarize(task,q,z)
    fields=("D","peak","absolute_peak","action")
    metrics["coarse_same_prefix"]=summarize(
        task,{k:dqn[k][:8] for k in fields},{k:zero[k][:8] for k in fields})
    verdict="Refined held-out gate passed" if score_gate(task,metrics["dqn"],True) else "Refined held-out gate not met"
    atomic(outcome,dict(state=verdict,confirmation=confirmation,heldout=metrics))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("task",choices=TASKS)
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out=args.root/"refinement"
    out.mkdir(exist_ok=True)
    with (out/f".{args.task}.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fit=load_npz(args.root/"data/fit.npz")["omega_hat"]
        dev=load_npz(args.root/"data/development.npz")["omega_hat"]
        normal=load_npz(args.root/"data/normalization.npz")
        evaluate_continuation(args.root,out,args.task,fit,dev,normal)


if __name__=="__main__":
    main()
