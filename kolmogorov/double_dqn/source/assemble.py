"""Assemble frozen outputs from existing arrays, without running a rollout."""
from pathlib import Path
import sys

import numpy as np

from protocol import paired_ci
from run import atomic, file_hash, load_npz, read, score, score_gate, summarize

trial=Path(sys.argv[1])
plan=read(trial/"protocol.json")
task=plan["task"]
held=trial/"heldout"
assert not (trial/"outcome.json").exists()
lock=read(trial/"locked.json")
assert lock["protocol"]==file_hash(trial/"protocol.json")
confirm=trial/"confirmation/metrics.json"
assert lock["confirmation"]==file_hash(confirm)
seed=plan.get("locked_seed",plan.get("fixed_heldout_seed"))
assert lock["policy"]==file_hash(trial/"confirmation"/str(seed)/"policy.pt")
assert (trial/"locked.json").stat().st_mtime_ns < (held/"dqn.npz").stat().st_mtime_ns
zero=load_npz(next(held.glob("uncontrolled_*.npz")))
dqn=load_npz(held/"dqn.npz")
assert len(dqn["D"])==plan.get("sample",plan.get("evaluation_starts"))
out={"dqn":summarize(task,dqn,zero)}
true,effort,ok=score(task,dqn)
for arm in ("constant","random"):
    path=held/f"{arm}.npz"
    if path.exists():
        r=load_npz(path)
        v,e,other=score(task,r)
        np.testing.assert_allclose(e,effort,atol=1e-12)
        m=summarize(task,r,zero)
        m["dqn_minus_baseline"]=paired_ci(true,v) if ok.all() and other.all() else None
        out[arm]=m
out["fine_step_prefix"]=summarize(task,load_npz(held/"fine_dqn.npz"),load_npz(held/"fine_zero.npz"))
fields=("D","peak","absolute_peak","action")
out["coarse_same_prefix"]=summarize(task,{k:dqn[k][:8] for k in fields},{k:zero[k][:8] for k in fields})
verdict="held-out gate passed" if score_gate(task,out["dqn"],True) else "held-out gate not met"
atomic(trial/"outcome.json",dict(state=verdict,confirmation=read(confirm),heldout=out,
                               recovery="Summary reconstructed from complete locked arrays after missing field in postprocessing"))
print(task,verdict,out["dqn"],flush=True)
