"""Use the existing campaign identities and locks for the priority burst docket."""
import fcntl
import json
from pathlib import Path
import subprocess
import sys

import followup_queue as campaign


HERE = Path(__file__).resolve().parent
DESIGN = json.loads((HERE / "design.json").read_text())
OUT = campaign.OUT / "burst_suppression"


def is_requested(job):
    return (job["group"] in ("artifact_seed1", "artifact_seed2", "artifact_seed3")
            and job.get("method", "dqn") == "dqn" and job.get("start") == "preburst"
            and job.get("measure") == "D" and job.get("kind") == "below"
            and job.get("threshold") == 0.2 and job.get("softness") == 0.04
            and job.get("modes") in DESIGN["modes"] and job.get("penalty") in DESIGN["penalties"]
            and job.get("seed") in DESIGN["training_seeds"])


def persist(**status):
    campaign.write(OUT / "status.json", dict(timestamp=campaign.stamp(), **status))


def main():
    OUT.mkdir(exist_ok=True)
    jobs = [job for job in campaign.PLAN["jobs"] if is_requested(job)]
    identities = {(j["modes"], j["penalty"], j["seed"]) for j in jobs}
    assert len(jobs) == len(identities) == 18
    design_copy = OUT / "design.json"
    if design_copy.exists():
        assert json.loads(design_copy.read_text()) == DESIGN
    else:
        campaign.write(design_copy, DESIGN)
    persist(phase="waiting for existing campaign locks", jobs=len(jobs))
    # Match the existing locked supervisor's acquisition order.
    with (campaign.OUT / "followup_queue.lock").open("a") as follow, (campaign.OUT / "checkpoint_queue.lock").open("a") as cfd:
        fcntl.flock(follow, fcntl.LOCK_EX)
        fcntl.flock(cfd, fcntl.LOCK_EX)
        persist(phase="reward/solver smoke check", jobs=len(jobs))
        if not (OUT / "smoke_passed.json").exists():
            rc = campaign.command("test_campaign_smoke.py", [], "burst_suppression/smoke.log")
            if rc:
                raise RuntimeError("Existing campaign smoke test failed")
            campaign.write(OUT / "smoke_passed.json", {"passed": True})
        persist(phase="pre-burst generation", jobs=len(jobs))
        matched = campaign.panels()["preburst"]
        stage = DESIGN["initial_exposure_solver_steps"]
        state_path = OUT / "diagnostics.json"
        state = json.loads(state_path.read_text()) if state_path.exists() else {}
        for job in jobs:
            name = job["id"]
            key = f"{name}:{stage}"
            if key in state and state[key] == "completed":
                continue
            persist(phase="four-Lyapunov-time development diagnostic", current=name,
                    completed=sum(s == "completed" for s in state.values()), jobs=len(jobs))
            state[key] = campaign.train_eval(job, stage, matched, True)
            campaign.write(state_path, state)
        persist(phase="four-Lyapunov-time diagnostic docket ended", results=state)
        extension = HERE / "long_evaluation.py"
        if extension.exists():
            subprocess.run([sys.executable, str(extension)], check=True)
        else:
            persist(phase="diagnostics saved; awaiting long evaluation executor", results=state)


if __name__ == "__main__":
    main()
