"""Protocol arithmetic and policy-independent statistics."""
import numpy as np
import itertools

def action_table(amplitude, modes=(4,5,6,7), levels=(.2,.5,1.), geometry="axis_selective"):
    """Nested single-mode and simultaneous dictionaries with identical L2 radii."""
    if not (0<amplitude<=.5 and modes and len(set(modes))==len(modes)
            and all(4<=k<=7 for k in modes) and all(0<x<=1 for x in levels)
            and len(set(levels))==len(levels)
            and geometry in ("axis_selective","simultaneous")):
        raise ValueError("invalid modal action dictionary")
    dirs=[]
    for signs in itertools.product((-1.,0.,1.), repeat=len(modes)):
        count=np.count_nonzero(signs)
        if not count or (geometry=="axis_selective" and count!=1): continue
        v=np.zeros(4); v[np.array(modes)-4]=signs
        dirs.append(v/np.linalg.norm(v))
    a=[np.zeros(4)]
    for level in sorted(levels): a.extend(amplitude*level*v for v in dirs)
    return np.stack(a)

def gamma_for_horizon(interval,lyapunov,lookahead=1.):
    """Discount e-folding time = lookahead * locally estimated Lyapunov time."""
    if interval<=0 or lyapunov<=0 or lookahead<0: raise ValueError("invalid horizon")
    return 0. if lookahead==0 else float(np.exp(-interval/(lookahead*lyapunov)))

def reward(d,action,threshold,scale,penalty,reference=.5,kind="tanh",gate_price=0.):
    """Mean dimensionless state cost, quadratic effort and optional duty price."""
    if scale<=0 or reference<=0 or penalty<0 or gate_price<0: raise ValueError("invalid reward scale")
    if kind=="tanh": state=np.tanh((threshold-d)/scale).mean(axis=-1)
    elif kind=="hinge": state=-np.maximum(0.,(d-threshold)/scale).mean(axis=-1)
    elif kind=="occupancy": state=-(d>=threshold).mean(axis=-1).astype(float)
    else: raise ValueError("invalid state cost")
    return state-penalty*np.sum(action**2,axis=-1)/reference**2-gate_price*np.any(action!=0,axis=-1)

def metrics(d,actions,threshold):
    return {"occupancy":(d<threshold).mean(-1),"mean_D":d.mean(-1),
            "p95_D":np.quantile(d,.95,axis=-1),
            "sampled_upcrossings":np.sum((d[...,1:]>=threshold)&(d[...,:-1]<threshold),axis=-1),
            "effort":np.mean(np.sum(actions**2,axis=-1)/2,axis=-1),
            "active":np.mean(np.any(actions!=0,axis=-1),axis=-1)}

def paired_ci(a,b,seed=997,draws=10000):
    """Bootstrap unit = independent starting condition (not individual timesteps)."""
    x=np.asarray(a)-np.asarray(b)
    if x.ndim!=1 or len(x)<2: raise ValueError("need at least two paired starts")
    rng=np.random.default_rng(seed)
    v=x[rng.integers(len(x),size=(draws,len(x)))].mean(-1)
    return {"mean":float(x.mean()),"lower":float(np.quantile(v,.025)),
            "upper":float(np.quantile(v,.975)),"n":len(x)}
