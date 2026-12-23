"""Build deterministic, checkpointed data with Patrick's unchanged flow solver."""
import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from kolmogorov import Kolmogorov


def save(path, **arrays):
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)


def make_panel(root, name, count, seed, start=0):
    folder = root / name
    folder.mkdir(parents=True, exist_ok=True)
    flow = Kolmogorov(dtype=jnp.float64)
    rollout = jax.jit(jax.vmap(lambda x: flow.rollout(x, 3000)))
    initial = jax.jit(jax.vmap(flow.random_state))
    # For seed 0 the exact upstream 256-way key split preserves start identities.
    keys = jax.random.split(jax.random.PRNGKey(seed), 256 if seed == 0 else count)
    keys = keys[start:start+count]
    result = []
    for offset in range(0, count, 8):
        dest = folder / f"batch_{offset:04}.npz"
        if dest.exists():
            with np.load(dest, allow_pickle=False) as checkpoint:
                state, blocks = checkpoint["omega_hat"], int(checkpoint["blocks"])
                if (int(checkpoint["seed"]), int(checkpoint["index"])) != (seed,start+offset):
                    raise RuntimeError("Start identity changed")
        else:
            blocks = 0
            state = initial(keys[offset:offset+8])
        for block in range(blocks, 10):
            state = np.asarray(rollout(state))
            if not np.isfinite(state).all():
                raise RuntimeError("Uncontrolled burn became non-finite")
            save(dest, omega_hat=state, blocks=block+1, seed=seed,index=start+offset)
        result.append(np.asarray(state))
        print(name, min(offset+8,count), "/", count, flush=True)
    return np.concatenate(result)


def normalize(root):
    path = root/"normalization.npz"
    if path.exists():
        return
    with np.load(root/"fit.npz",allow_pickle=False) as record:
        starts=record["omega_hat"]
    flow=Kolmogorov()
    def step(state):
        return flow.rollout(state,100)
    sample=jax.jit(jax.vmap(step))
    probes=jax.jit(jax.vmap(lambda w:(flow.probe_speed(w),flow.probe_uv(w),flow.low_modes(w))))
    peak=jax.jit(jax.vmap(Kolmogorov(dtype=jnp.float64).peak_vorticity))
    batches=[[],[],[]]
    for offset in range(0,len(starts),8):
        state=jnp.asarray(starts[offset:offset+8],flow.cdtype)
        for _ in range(80):
            state=sample(state)
            for i,obs in enumerate(probes(state)):
                batches[i].append(np.asarray(obs))
        print("normalization fit trajectories",offset+len(state),flush=True)
    values={}
    for key,group in zip(("speed","uv","modes"),batches):
        x=np.concatenate(group)
        values[f"obs_{key}_mean"]=x.mean(0)
        std=x.std(0)
        values[f"obs_{key}_std"]=np.where(std>0,std,1.)
    q=np.asarray(peak(starts))
    values.update(peak_threshold=float(f"{np.quantile(q,.95):.3g}"),
                  peak_softness=float(f"{q.std():.3g}"))
    save(path,**values)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    root=args.out
    root.mkdir(parents=True,exist_ok=True)
    import fcntl
    with (root/".prepare.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for name,first,count in (("fit",16,40),("development",0,16)):
            path=root/f"{name}.npz"
            if not path.exists():
                save(path,omega_hat=make_panel(root,name,count,0,start=first),
                     upstream_start_ids=np.arange(first,first+count))
        normalize(root)
        (root/"complete.json").write_text(json.dumps({"fit_indices":[16,55],"development_indices":[0,15],
                                                      "burn_time":300,"fit_normalization_time":80,
                                                      "burn_dtype":"float64","burn_dt":.01}, indent=2))


if __name__=="__main__":
    main()
