"""Rivers Calareso's Double DQN on Patrick's unmodified Kolmogorov solver."""
import argparse
import fcntl
import hashlib
import itertools
import json
import math
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np
import torch
from scipy.stats import norm

from agent import AgentConfig, DoubleDQN
from kolmogorov import Kolmogorov, LYAPUNOV_TIME, PEAK_BETA
from kolmogorov_training import A_REF
from prepare import make_panel, save
from protocol import paired_ci

DT = .01
DURATION = 25*LYAPUNOV_TIME
DSTAR = .10712402388332001
CAP = .005
TASKS = ("peak","dissipation","low_occupancy")
DEV_SEED = 8101
TRAINING_SEEDS = (8111,8112,8113)


def read(path):
    return json.loads(path.read_text())


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def atomic(path, payload):
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload,indent=2,allow_nan=False)+"\n")
    temp.replace(path)


def dictionary(conf):
    directions=[]
    indices=(0,) if conf.get("drive_only") else (range(1,4) if conf["no_drive"] else range(4))
    for k in indices:
        for sign in conf.get("signs",(-1,1)):
            d=np.zeros(4)
            d[k]=sign
            directions.append(d)
    if not conf["axis_only"]:
        for i,j in itertools.combinations(indices,2):
            for s,t in itertools.product((-1,1),repeat=2):
                d=np.zeros(4)
                d[i],d[j]=s/math.sqrt(2),t/math.sqrt(2)
                directions.append(d)
    values=[np.zeros(4)]
    values.extend(conf["amplitude"]*radius*d for radius in conf["levels"] for d in directions)
    return np.asarray(values,dtype=np.float64)


def configs():
    shared=dict(amplitude=.098,levels=[.5,1.],penalty=.06,epsilon=.72,capacity=32000,
                budget=10000,obs="speed",interval=.5,no_drive=False,axis_only=False)
    changes={
        "low": {},
        "fine_dictionary":dict(amplitude=.18,levels=[.25,.5,.75,1.],penalty=.1),
        "wide":dict(amplitude=.5,levels=[.35,1.],penalty=.3),
        "short_replay":dict(capacity=4000,epsilon=.4,budget=14000,penalty=.15),
        "fast_modes":dict(obs="modes",interval=.01,budget=20000,epsilon=.55),
        "no_drive":dict(no_drive=True,penalty=.015),
    }
    return [dict(shared,name=name,**{k:v for k,v in changes.items()}) for name,changes in changes.items()]


def quantities(task,d,peak,normal):
    if task=="peak":
        return (peak-float(normal["peak_threshold"]))/float(normal["peak_softness"])
    if task=="dissipation":
        return (d-.2)/.04
    return -(d>=DSTAR).astype(np.float32)


def load_npz(path):
    with np.load(path,allow_pickle=False) as record:
        return dict(record)


class Simulator:
    def __init__(self, dt, interval, obs):
        self.flow=flow=Kolmogorov(dt=dt)
        self.dt=dt
        self.interval=interval
        self.steps=round(interval/dt)
        if not math.isclose(self.steps*dt,interval):
            raise ValueError("Action interval must be a multiple of solver dt")
        self.observe=jax.jit(jax.vmap(flow.obs_fn(obs)))
        self.field=jax.jit(flow.vorticity)
        def apply(state, action):
            def scan(w,_):
                w=flow.step(w,action)
                omega=jnp.abs(flow.vorticity(w)).reshape(-1)
                smooth=jnp.sum(jax.nn.softmax(PEAK_BETA*omega)*omega)
                return w,(flow.dissipation(w),smooth,omega.max())
            return jax.lax.scan(scan,state,None,length=self.steps)
        self.advance=jax.jit(jax.vmap(apply))

    def step(self,state,actions):
        w, rec = self.advance(state,actions)
        return np.asarray(w), *(np.asarray(x) for x in rec)


def train(folder,task,conf,seed,states,normal,budget,*,action_values=None):
    folder.mkdir(parents=True,exist_ok=True)
    done=folder/"training_complete.json"
    actions=dictionary(conf) if action_values is None else np.asarray(action_values,dtype=np.float64)
    obs=conf["obs"]
    center=normal[f"obs_{obs}_mean"]
    std=normal[f"obs_{obs}_std"]
    options=AgentConfig(obs_dim=len(center),n_actions=len(actions),
                        gamma=math.exp(-conf["interval"]/LYAPUNOV_TIME),seed=seed,
                        capacity=conf["capacity"],warmup=1024,epsilon_decay=round(budget*conf["epsilon"]))
    identity=dict(task=task,config=conf,seed=seed,budget=budget,agent=file_hash(Path(__import__("agent").__file__)),
                  implementation=file_hash(Path(__file__)))
    identity["action_sha256"]=hashlib.sha256(actions.tobytes()).hexdigest()
    manifest=folder/"manifest.json"
    if manifest.exists() and identity!=read(manifest):
        raise RuntimeError("Training configuration changed")
    if done.exists():
        return folder/"policy.pt"
    atomic(manifest,identity)
    simulator=Simulator(DT,conf["interval"],obs)
    agent=DoubleDQN(options,center,std,actions)
    rng=np.random.default_rng(seed+991)
    n=8
    w=states[rng.integers(len(states),size=n)].astype(np.complex64)
    ages=np.zeros(n,dtype=int)
    # Stagger resets to diversify replay, with a fixed physical episode horizon.
    horizon=round(24/conf["interval"])
    ages[:]=rng.integers(horizon,size=n)
    history=[]
    elapsed=0.
    checkpoint=folder/"resume.pt"
    if checkpoint.exists():
        saved=torch.load(checkpoint,weights_only=False)
        agent=DoubleDQN.from_state(saved["agent"],full=True)
        w,ages,elapsed,history=saved["w"],saved["ages"],saved["elapsed"],saved["history"]
        rng.bit_generator.state=saved["rng"]
    began=time.monotonic()
    counts=np.zeros(len(actions),dtype=int)
    rewards=[]
    while agent.transitions < budget:
        original=np.asarray(simulator.observe(w))
        chosen=agent.select(original,training=True)
        commands=actions[chosen]
        w,d,peak,_=simulator.step(w,commands)
        after=np.asarray(simulator.observe(w))
        if not np.isfinite(w).all() or not np.isfinite(after).all():
            raise FloatingPointError("Training simulation became non-finite")
        task_reward=quantities(task,d,peak,normal).mean(axis=-1)
        effort=(commands**2).sum(-1)
        shape=effort/A_REF**2
        reward=(task_reward-conf["penalty"]*shape)*conf["interval"]/.5
        agent.observe_batch(original,chosen,reward,after,np.zeros(n,dtype=bool))
        stats=agent.update()
        ages+=1
        reset=ages>=horizon
        if reset.any():
            w=w.copy()
            w[reset]=states[rng.integers(len(states),size=reset.sum())]
            ages[reset]=0
        counts+=np.bincount(chosen,minlength=len(actions))
        rewards.extend(reward.tolist())
        if agent.transitions%2000==0 or agent.transitions>=budget:
            with torch.no_grad():
                q=agent.online(torch.as_tensor(agent.normalize(original))).numpy()
            history.append(dict(transitions=agent.transitions,eps=agent.epsilon,
                                loss=stats[0] if stats else None,reward=float(np.mean(rewards)),
                                active=float(1-counts[0]/counts.sum()),q_advantage=float(np.mean(q.max(-1)-q[:,0])),
                                replay_size=agent.size,action_counts=counts.tolist(),
                                update_count=agent.updates))
            state=dict(agent=agent.state(),w=w,ages=ages,history=history,
                       elapsed=elapsed+time.monotonic()-began,rng=rng.bit_generator.state)
            tmp=checkpoint.with_suffix(".tmp")
            torch.save(state,tmp)
            tmp.replace(checkpoint)
            atomic(folder/"training_history.json",history)
            print("training",task,conf["name"],seed,agent.transitions,flush=True)
            counts[:]=0
            rewards=[]
    tmp=folder/"policy.tmp"
    torch.save(agent.state(full=False),tmp)
    tmp.replace(folder/"policy.pt")
    atomic(done,dict(seconds=elapsed+time.monotonic()-began,transitions=agent.transitions,
                     solver_steps=agent.transitions*simulator.steps,gamma=options.gamma))
    return folder/"policy.pt"


def evaluate(simulator,states,agent=None,schedule=None,frames=False,checkpoints=None):
    times=round(DURATION/simulator.interval)
    records=[]
    if checkpoints is not None:
        checkpoints.mkdir(exist_ok=True)
    for offset in range(0,len(states),8):
        batch_path=checkpoints/f"{offset:04}.npz" if checkpoints is not None else None
        if batch_path is not None and batch_path.exists():
            records.append(load_npz(batch_path))
            continue
        batch_started=time.monotonic()
        inference=0.
        w=states[offset:offset+8].astype(np.complex64)
        safe=w.copy()
        live=np.ones(len(w),dtype=bool)
        ds,ps,ms,acts,images=[],[],[],[],[]
        for step in range(times):
            if frames and offset==0 and step%max(1,round(2/simulator.interval))==0:
                field=np.asarray(simulator.field(w[0]))
                images.append(field if live[0] else np.full_like(field,np.nan))
            if schedule is not None:
                a=schedule[offset:offset+len(w),step,:]
            elif agent is not None:
                t0=time.monotonic()
                obs=np.asarray(simulator.observe(w))
                a=agent.actions[agent.select(obs)]
                inference+=time.monotonic()-t0
            else:
                a=np.zeros((len(w),4))
            w,d,p,m=simulator.step(w,a)
            valid_steps=np.logical_and.accumulate(np.isfinite(d)&np.isfinite(p)&np.isfinite(m),axis=1)
            valid_steps &= live[:,None]
            valid_next=valid_steps[:,-1]&np.isfinite(w).all(axis=(1,2))
            d,p,m=(np.where(valid_steps,x,np.nan) for x in (d,p,m))
            ds.append(d)
            ps.append(p)
            ms.append(m)
            acts.append(np.where(live[:,None],a,np.nan))
            w=np.where(valid_next[:,None,None],w,safe)
            live=valid_next
        batch=dict(D=np.concatenate(ds,axis=1),peak=np.concatenate(ps,axis=1),
                   absolute_peak=np.concatenate(ms,axis=1),action=np.stack(acts,axis=1),
                   seconds=time.monotonic()-batch_started,inference_seconds=inference)
        if images:
            batch["frames"]=np.asarray(images)
        if batch_path is not None:
            save(batch_path,**batch)
        records.append(batch)
    output={key:np.concatenate([r[key] for r in records]) for key in ("D","peak","absolute_peak","action")}
    if frames:
        output["frames"]=records[0]["frames"]
    for key in ("seconds","inference_seconds"):
        output[key]=float(sum(r[key] for r in records))
    return output


def score(task,record):
    d=record["D"]
    completion=np.isfinite(d).all(axis=1)&np.isfinite(record["peak"]).all(axis=1)
    physical=(record["action"]**2).sum(axis=-1).mean(axis=-1)/2
    if task=="peak":
        y=record["peak"].mean(axis=-1)
    elif task=="dissipation":
        y=d.mean(axis=-1)
    else:
        y=(d<DSTAR).mean(axis=-1)
    return y,physical,completion


def summarize(task,record,zero):
    y,e,ok=score(task,record)
    z,_,zero_ok=score(task,zero)
    eligible=bool(ok.all() and zero_ok.all())
    stat=paired_ci(y,z) if eligible else None
    return dict(completed=int(ok.sum()), total=len(ok),score=float(y.mean()) if eligible else None,
                zero=float(z.mean()) if zero_ok.all() else None, effort=float(e.mean()) if eligible else None,
                duty=float(np.any(record["action"]!=0,axis=-1).mean()) if eligible else None,paired=stat,
                mean_D=float(record["D"].mean()) if eligible else None,
                mean_literal_peak=float(record["absolute_peak"].mean()) if eligible else None)


def cached(path,make):
    with path.with_suffix(".lock").open("a") as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        if not path.exists():
            save(path,**make())
        return load_npz(path)


def zero_rollout(root,simulator,states):
    root.mkdir(parents=True,exist_ok=True)
    return rollout(root/f"uncontrolled_{simulator.interval:g}.npz",simulator,states,frames=True)


def rollout(path,simulator,states,**kwargs):
    return cached(path,lambda:evaluate(simulator,states,checkpoints=path.with_suffix(".batches"),**kwargs))


def matched(actions,task,seed):
    force=np.sqrt(np.sum(actions**2,axis=-1).mean(axis=-1))
    const=np.zeros_like(actions)
    const[:,:,0]=(-1 if task=="low_occupancy" else 1)*force[:,None]
    rng=np.random.default_rng(seed)
    random=np.stack([a[rng.permutation(len(a))] for a in actions])
    for x in (const,random):
        np.testing.assert_allclose((x*x).sum((1,2)),(actions*actions).sum((1,2)),atol=1e-12)
    return {"constant":const,"random":random}


def pilot(root, task,conf,seed,fit,dev,normal):
    target=root/"development"/task/conf["name"]
    model=train(target,task,conf,seed,fit,normal,conf["budget"])
    sim=Simulator(DT,conf["interval"],conf["obs"])
    reset=zero_rollout(root/"development",sim,dev)
    policy=DoubleDQN.from_state(torch.load(model,weights_only=False))
    r=rollout(target/"rollout.npz",sim,dev,agent=policy)
    metrics=summarize(task,r,reset)
    atomic(target/"metrics.json",metrics)
    return metrics


def score_gate(task, metrics, inference):
    p=metrics["paired"]
    return (p is not None and p["lower" if inference else "mean"]>0 and metrics["effort"]<=CAP
            and (task!="low_occupancy" or metrics["score"]>=.51))


def qualify(root,task,candidates,fit,dev,normal):
    gate=root/"prospective"/task
    gate.mkdir(parents=True,exist_ok=True)
    outcome=gate/"outcome.json"
    if outcome.exists():
        return
    good=[(conf,m) for conf,m in candidates if score_gate(task,m,False)]
    if not good:
        rescue=dict(configs()[0],name="attenuation_refinement",amplitude=.098,levels=[.25,.5,.75,1.],
                    penalty=.025,budget=24000,axis_only=True,drive_only=True,
                    signs=[-1] if task=="low_occupancy" else [1])
        m=pilot(root,task,rescue,DEV_SEED,fit,dev,normal)
        if score_gate(task,m,False):
            good.append((rescue,m))
    if not good:
        atomic(outcome,dict(state="development gate not met after refinement"))
        return
    config,_=max(good,key=lambda v:(v[1]["paired"]["lower"],-v[1]["effort"]))
    devdir=root/"development"/task/config["name"]
    sim=Simulator(DT,config["interval"],config["obs"])
    r=load_npz(devdir/"rollout.npz")
    zero=zero_rollout(root/"development",sim,dev)
    d=score(task,r)[0]-score(task,zero)[0]
    effect={"peak":1.,"dissipation":.015,"low_occupancy":.06}[task]
    paired_sd=1.2*float(d.std(ddof=1))
    sample=max(24,8*math.ceil(((norm.ppf(.975)+norm.ppf(1-.2/3))*paired_sd/effect)**2/8))
    # Separate RNG streams and fixed sample sizes recorded before confirmatory training.
    index=TASKS.index(task)
    proto=dict(task=task,config=config,development_seed=DEV_SEED,train_seeds=TRAINING_SEEDS,
               locked_seed=TRAINING_SEEDS[0],training_budget=2*config["budget"],sample=sample,
               confirm_seed=9721+index,heldout_seed=9841+index,design_effect=effect,
               development_sd=paired_sd,dt=DT,fine_dt=.001,duration=DURATION,
               low_dissipation_threshold=DSTAR,physical_effort_cap=CAP)
    identity=gate/"protocol.json"
    if identity.exists():
        if json.loads(identity.read_text())!=json.loads(json.dumps(proto)):
            raise RuntimeError("Prospective protocol changed")
    else:
        atomic(identity,proto)
    print("prospective",task,config["name"],sample,flush=True)
    confirm=gate/"confirmation"
    confirm.mkdir(exist_ok=True)
    starts=make_panel(gate,"confirmation_starts",sample,proto["confirm_seed"])
    czero=zero_rollout(confirm,sim,starts)
    verdict={}
    for seed in TRAINING_SEEDS:
        path=train(confirm/str(seed),task,config,seed,fit,normal,proto["training_budget"])
        policy=DoubleDQN.from_state(torch.load(path,weights_only=False))
        r=rollout(confirm/f"{seed}.npz",sim,starts,agent=policy)
        verdict[str(seed)]=summarize(task,r,czero)
        print("confirm",task,seed,verdict[str(seed)],flush=True)
    confirm_summary=confirm/"metrics.json"
    atomic(confirm_summary,verdict)
    if not all(score_gate(task,m,True) for m in verdict.values()):
        atomic(outcome,dict(state="confirmation gate not met",confirmation=verdict))
        return
    model=confirm/str(proto["locked_seed"])/"policy.pt"
    lock=dict(protocol=file_hash(identity),confirmation=file_hash(confirm_summary),policy=file_hash(model))
    lockpath=gate/"locked.json"
    if lockpath.exists() and read(lockpath)!=lock:
        raise RuntimeError("Held-out lock changed")
    if not lockpath.exists():
        atomic(lockpath,lock)
    held=gate/"heldout"
    held.mkdir(exist_ok=True)
    starts=make_panel(gate,"heldout_starts",sample,proto["heldout_seed"])
    hz=zero_rollout(held,sim,starts)
    agent=DoubleDQN.from_state(torch.load(model,weights_only=False))
    h=rollout(held/"dqn.npz",sim,starts,agent=agent,frames=True)
    result={"dqn":summarize(task,h,hz)}
    comparators=(matched(h["action"],task,proto["heldout_seed"])
                 if result["dqn"]["completed"]==sample else {})
    for name,schedule in comparators.items():
        arm=rollout(held/f"{name}.npz",sim,starts,schedule=schedule,frames=True)
        m=summarize(task,arm,hz)
        dy,_,valid=score(task,h)
        y,_,ok=score(task,arm)
        m["dqn_minus_baseline"]=paired_ci(dy,y) if valid.all() and ok.all() else None
        result[name]=m
    # Re-evaluate the locked policy on a prespecified prefix at a finer step.
    fine=Simulator(proto["fine_dt"],config["interval"],config["obs"])
    prefix=starts[:8]
    finezero=rollout(held/"fine_zero.npz",fine,prefix)
    fr=rollout(held/"fine_dqn.npz",fine,prefix,agent=agent)
    result["fine_step_prefix"]=summarize(task,fr,finezero)
    fields=("D","peak","absolute_peak","action")
    result["coarse_same_prefix"]=summarize(task,{k:h[k][:8] for k in fields},
                                         {k:hz[k][:8] for k in fields})
    atomic(outcome,dict(state="held-out gate passed" if score_gate(task,result["dqn"],True) else "held-out gate not met",
                        confirmation=verdict,heldout=result))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("--task",choices=TASKS)
    args=parser.parse_args()
    root=args.root
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with (root/(".lock_"+str(args.task))).open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fit=load_npz(root/"data/fit.npz")["omega_hat"]
        dev=load_npz(root/"data/development.npz")["omega_hat"]
        normal=load_npz(root/"data/normalization.npz")
        for task in (TASKS if args.task is None else (args.task,)):
            candidates=[]
            for conf in configs():
                m=pilot(root,task,conf,DEV_SEED,fit,dev,normal)
                candidates.append((conf,m))
                print("development",task,conf["name"],m,flush=True)
            qualify(root,task,candidates,fit,dev,normal)


if __name__=="__main__":
    main()
