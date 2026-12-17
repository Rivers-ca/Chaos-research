"""Verify final held-out artifacts and export per-start results."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

from run import file_hash, load_npz, read, score
from protocol import paired_ci

out=Path(sys.argv[1])
trials={task:out/"prospective"/task for task in ("peak","low_occupancy")}
trials["dissipation"]=out/"refinement/prospective/dissipation"
rows=[]
summary={}
for task,trial in trials.items():
    outcome=read(trial/"outcome.json")
    if "heldout" not in outcome:
        continue
    lock_path=trial/"locked.json"
    lock=read(lock_path)
    p=read(trial/"protocol.json")
    seed=p.get("locked_seed",p.get("fixed_heldout_seed"))
    policy=trial/"confirmation"/str(seed)/"policy.pt"
    assert lock=={"protocol":file_hash(trial/"protocol.json"),
                  "confirmation":file_hash(trial/"confirmation/metrics.json"),"policy":file_hash(policy)}
    for field in (trial/"heldout_starts").glob("*.npz"):
        assert lock_path.stat().st_mtime_ns < field.stat().st_mtime_ns
    confirmation={file_hash(f) for f in (trial/"confirmation_starts").glob("*.npz")}
    assert not confirmation.intersection(file_hash(f) for f in (trial/"heldout_starts").glob("*.npz"))
    folder=trial/"heldout"
    zero=load_npz(next(folder.glob("uncontrolled_*.npz")))
    z=score(task,zero)[0]
    dqn=load_npz(folder/"dqn.npz")
    _,energy,complete=score(task,dqn)
    assert complete.all()
    for arm in ("dqn","constant","random"):
        r=load_npz(folder/f"{arm}.npz")
        y,e,stable=score(task,r)
        np.testing.assert_allclose(energy,e,atol=1e-12)
        match=paired_ci(y,z)
        metrics=outcome["heldout"][arm]
        for k in ("mean","lower","upper"):
            np.testing.assert_allclose(match[k],metrics["paired"][k],atol=1e-10)
        for i in range(len(y)):
            rows.append(dict(task=task,arm=arm,start=i,objective=float(y[i]),zero=float(z[i]),
                             physical_effort=float(e[i]),completed=bool(stable[i])))
    a=dqn["action"]
    modal=np.mean(a*a,axis=(0,1))
    summary[task]={"heldout_starts":len(complete),"mean_mode4":float(a[:,:,0].mean()),
                   "rms_mode4":float(np.sqrt(modal[0])),"mode4_effort_fraction":float(modal[0]/modal.sum()),
                   "policy":lock["policy"],"paired_n":int(complete.sum())}
    print(task,summary[task])
with (out/"heldout_per_start.csv").open("w",newline="") as handle:
    writer=csv.DictWriter(handle,list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
(out/"Heldout_audit.json").write_text(json.dumps(summary,indent=2)+"\n")
