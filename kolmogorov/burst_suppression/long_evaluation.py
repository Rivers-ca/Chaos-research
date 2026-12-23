"""Locked 25/50-TL evaluation of the priority campaign without opening old holdouts."""
import itertools
import json
from pathlib import Path

import jax
import numpy as np
import torch

from agent import DoubleDQN
from core import coefficient_effort, matched_schedules
from eval_campaign import hashfile, load, write
from kolmogorov import LYAPUNOV_TIME
from prepare import make_panel, save
from priority_diagnostic import campaign, DESIGN, is_requested, OUT, persist
from task_model import Simulator, Task

THRESHOLD = DESIGN["task"]["threshold"]
DT = 0.01
INTERVAL = 0.5
REPLAY_TOLERANCE = 2e-5
METRICS = ("occupancy", "onsets_per_TL", "max_D", "p95_D", "p99_D", "burst_time",
           "integrated_excess", "mean_action_norm", "rms_action_norm", "physical_effort")


def onset_indices(trace):
    above = ~(np.asarray(trace) <= THRESHOLD)
    return np.flatnonzero(above[1:] & ~above[:-1]) + 1


def arm_metrics(data):
    rows = []
    for d, a, ok in zip(data["D"], data["action"], data["completed"]):
        above = d[1:] > THRESHOLD
        onsets = onset_indices(d)
        ends = np.flatnonzero(np.diff(np.r_[False, above, False].astype(int)) == -1)
        starts = np.flatnonzero(np.diff(np.r_[False, above, False].astype(int)) == 1)
        effort = coefficient_effort(a)
        horizon = (len(d) - 1) * DT / LYAPUNOV_TIME
        row = dict(completed=bool(ok), onsets_per_TL=float(len(onsets) / horizon),
                   occupancy=float((d[1:] < THRESHOLD).mean()),
                   onset_times_TL=(onsets * DT / LYAPUNOV_TIME).tolist(),
                   burst_segment_durations=((ends - starts) * DT).tolist(),
                   initially_above=bool(d[0] > THRESHOLD), terminally_above=bool(above[-1]))
        if ok:
            row.update(max_D=float(d[1:].max()), p95_D=float(np.quantile(d[1:], .95)),
                       p99_D=float(np.quantile(d[1:], .99)), burst_time=float(above.sum() * DT),
                       integrated_excess=float(np.maximum(d[1:] - THRESHOLD, 0).sum() * DT),
                       mean_action_norm=float(np.sqrt(effort).mean()),
                       rms_action_norm=float(np.sqrt(effort.mean())), physical_effort=float(effort.mean() / 2))
        rows.append(row)
    return rows


def run_one(folder, name, sim, starts, horizon, *, agent=None, schedule=None):
    length = round(horizon * LYAPUNOV_TIME / INTERVAL)
    folder = folder / name
    folder.mkdir(parents=True, exist_ok=True)
    initial_d = jax.jit(jax.vmap(sim.flow.dissipation))
    all_records = []
    for offset in range(0, len(starts), 8):
        dest = folder / f"batch_{offset:04d}.npz"
        if dest.exists():
            all_records.append(load(dest))
            continue
        w = starts[offset:offset + 8].astype(np.complex64)
        active = np.ones(len(w), dtype=bool)
        d = [np.asarray(initial_d(w))[:, None]]
        actions, tails = [], []
        for step in range(length):
            if agent is not None:
                a = agent.actions[agent.select(sim.observe(w, step))]
            elif schedule is not None:
                a = schedule[offset:offset + len(w), step]
            else:
                a = np.zeros((len(w), 4))
            wn, next_d, _, _, _, tail = sim.step(w, np.where(active[:, None], a, 0))
            finite = np.logical_and.accumulate(np.isfinite(next_d), axis=1) & active[:, None]
            next_active = finite[:, -1] & np.isfinite(wn).all((1, 2)) & np.isfinite(tail) & (tail <= .25)
            next_d = np.where(finite, next_d, np.nan)
            next_d[active & ~next_active, -1] = np.nan
            d.append(next_d)
            actions.append(np.where(active[:, None], a, np.nan))
            tails.append(tail)
            w = np.where(next_active[:, None, None], wn, w)
            active = next_active
        result = dict(D=np.concatenate(d, axis=1), action=np.stack(actions, axis=1),
                      completed=active, final_state=w, tail=np.stack(tails, axis=1))
        save(dest, **result)
        all_records.append(result)
    return {key: np.concatenate([r[key] for r in all_records]) for key in all_records[0]}


def hold(vectors, horizon):
    return np.broadcast_to(vectors[:, None], (len(vectors), round(horizon * LYAPUNOV_TIME / INTERVAL), 4))


def choose_constant(mode, sim, dev):
    folder = OUT / "constant_selection" / mode
    result_file = folder / "choice.json"
    if result_file.exists():
        return np.asarray(json.loads(result_file.read_text())["coefficients"])
    # Small, prospectively fixed actuator-matched candidate set. No test data here.
    dims = [int(k) - 4 for k in mode]
    directions = []
    for count in (1, len(dims)):
        for available in itertools.combinations(dims, count):
            for signs in itertools.product((-1, 1), repeat=count):
                v = np.zeros(4)
                v[list(available)] = np.array(signs) / np.sqrt(count)
                directions.append(v)
    candidates = np.vstack([np.zeros(4)] + [r * v for r in (.025, .05, .1) for v in directions])
    scores = []
    for index in range(0, len(candidates), 8):
        # Each candidate in the block sees all eight development starts.
        block = candidates[index:index + 8]
        fields = np.tile(dev[:8], (len(block), 1, 1))
        values = np.repeat(block, 8, axis=0)
        rec = run_one(folder, f"candidates_{index:03d}", sim, fields, 4, schedule=hold(values, 4))
        scores += [arm_metrics({k:r[i:i+8] for k,r in rec.items()}) for i in range(0,len(fields),8)]
    def rank(k):
        rows = scores[k]
        if not all(r["completed"] for r in rows):
            return (np.inf, np.inf, np.inf)
        return (np.mean([r["integrated_excess"] for r in rows]),
                np.mean([r["onsets_per_TL"] for r in rows]), float(np.sum(candidates[k]**2)))
    best = min(range(len(scores)), key=rank)
    write(result_file, dict(coefficients=candidates[best].tolist(), all_candidates=candidates.tolist(), metrics=scores))
    return candidates[best]


def diagnostic_ranking(stage_path):
    arm_dir = stage_path / "matched_evaluation"
    live_path = arm_dir / "live.npz"
    if not live_path.is_file() or not (arm_dir / "artifact_complete.json").is_file():
        return None
    live = load(live_path)
    zero = load(arm_dir / "zero.npz")
    if not live["completed"].all() or not zero["completed"].all():
        return None
    effort = float(coefficient_effort(live["action"]).mean() / 2)
    def severity(rec):
        return float(np.maximum(rec["D"] - THRESHOLD, 0).mean())
    return (severity(live), effort, severity(zero) - severity(live))


def lock_policies():
    lockfile = OUT / "policy_lock.json"
    if lockfile.exists():
        lock = json.loads(lockfile.read_text())
        for row in lock["policies"]:
            assert hashfile(Path(row["policy"])) == row["sha256"]
        return lock["policies"]
    initial = DESIGN["initial_exposure_solver_steps"]
    jobs = [j for j in campaign.PLAN["jobs"] if is_requested(j)]
    paths = {j["id"]: campaign.OUT / "corrected" / j["id"] for j in jobs}
    selected = []
    for job in jobs:
        base = paths[job["id"]]
        ranked = []
        for exposure in campaign.PLAN["exposures"]:
            path = base / f"stage_{exposure}"
            score = diagnostic_ranking(path)
            if score is not None:
                ranked.append((score, exposure, path))
        if not ranked or all(s[0][2] <= 0 or s[0][1] > DESIGN["effort_preference_physical_mean_square"] for s in ranked):
            # Same identities and checkpoint prefix. If the initial run failed,
            # retain the failure and advance only the still-resumable campaigns.
            panel = campaign.panels()["preburst"]
            for exposure in campaign.PLAN["exposures"]:
                if exposure == initial or any(x[1] == exposure for x in ranked):
                    continue
                persist(phase="pre-burst development exposure extension", current=job["id"], exposure=exposure)
                campaign.train_eval(job, exposure, panel, True)
                path = base / f"stage_{exposure}"
                score = diagnostic_ranking(path)
                if score is not None:
                    ranked.append((score, exposure, path))
                    if score[2] > 0 and score[1] <= DESIGN["effort_preference_physical_mean_square"]:
                        break
        if ranked:
            score, exposure, path = min(ranked, key=lambda x: (
                x[0][1] > DESIGN["effort_preference_physical_mean_square"], x[0][0], x[0][1], x[1]))
            policy = path / "policy.pt"
            selected.append(dict(job=job, exposure=exposure, policy=str(policy), sha256=hashfile(policy),
                                 development_severity=score[0], development_effort=score[1]))
    recorded = {x["job"]["id"] for x in selected}
    write(lockfile, dict(policies=selected, unavailable=[j["id"] for j in jobs if j["id"] not in recorded],
                        source_sha256=hashfile(Path(__file__))))
    return selected


def evaluate(out, row, starts, horizon, vector):
    job = row["job"]
    obj = Task("D", "below", THRESHOLD, DESIGN["task"]["softness"], job["penalty"])
    sim = Simulator(DT, INTERVAL, obj)
    policy = DoubleDQN.from_state(torch.load(row["policy"], weights_only=False, map_location="cpu"))
    excluded = [i for i in range(4) if str(i + 4) not in job["modes"]]
    assert not np.any(policy.actions[:, excluded])
    zero = run_one(out.parent, "shared_zero", sim, starts, horizon)
    live = run_one(out, "live", sim, starts, horizon, agent=policy)
    results = {"live": arm_metrics(live), "zero": arm_metrics(zero)}
    if not live["completed"].all():
        write(out / "metrics.json", dict(arms=results, state="incomplete live rollout"))
        return
    schedules, valid = matched_schedules(live["action"], obj, job["seed"])
    own = run_one(out, "own_replay", sim, starts, horizon, schedule=live["action"])
    max_d = float(np.max(np.abs(own["D"] - live["D"]))) if own["completed"].all() else None
    # Both traces and the final spectral field must survive replay.
    terminal = float(np.max(np.abs(own["final_state"] - live["final_state"]))) if max_d is not None else None
    gate = max_d is not None and max_d <= REPLAY_TOLERANCE
    write(out / "own_replay_check.json", dict(max_D_error=max_d, max_final_state_error=terminal,
                                             D_tolerance=REPLAY_TOLERANCE, passed=gate))
    schedules["flat_eq"][~valid] = 0
    commands = {k:schedules[k] for k in ("flat","flat_eq","throttle")}
    commands["best_constant"] = hold(np.broadcast_to(vector, (len(starts),4)), horizon)
    # One preregistered cyclic donor on independent long panels. The short
    # pre-burst comparison already evaluates every donor/receiver pair.
    if gate:
        commands["cross_replay"] = np.roll(live["action"], 1, axis=0)
        e = coefficient_effort(live["action"]).mean(axis=1)
        donor = np.roll(e, 1)
        eligible = (donor > 0) | (e == 0)
        factors = np.sqrt(np.divide(e, donor, out=np.zeros_like(e), where=donor > 0))
        commands["cross_replay_eq"] = commands["cross_replay"] * factors[:, None, None]
        np.testing.assert_allclose(coefficient_effort(commands["cross_replay_eq"]).mean(axis=1)[eligible],
                                   e[eligible], atol=1e-12, rtol=1e-12)
    for name, schedule in commands.items():
        rec = run_one(out, name, sim, starts, horizon, schedule=schedule)
        results[name] = arm_metrics(rec)
        if name in ("flat_eq", "cross_replay_eq"):
            usable = valid if name=="flat_eq" else eligible
            for lane in np.flatnonzero(~usable):
                results[name][lane] = {"completed":False, "undefined_effort_match":True}
    precursor = []
    for i, d in enumerate(zero["D"]):
        for start in onset_indices(d):
            # Commands in the preceding half Lyapunov time, aligned to the
            # counterfactual zero trajectory's first crossing instant.
            tick = int(np.ceil(start * DT / INTERVAL))
            low = tick - int(.5 * LYAPUNOV_TIME / INTERVAL)
            if low >= 0:
                precursor.append(dict(start=i, zero_onset_TL=float(start*DT/LYAPUNOV_TIME),
                    precursor_action_norm=float(np.linalg.norm(live["action"][i, low:tick], axis=-1).mean())))
    write(out / "metrics.json", dict(arms=results, own_replay_passed=gate, precursor_events=precursor,
                                    state="complete"))


def summarize_panel(folder, policies):
    """Paired crossed seed/start bootstrap. Failures remain visible in denominators."""
    groups = {}
    for policy in policies:
        job = policy["job"]
        path = folder / job["id"] / "metrics.json"
        if path.exists():
            key = f'{job["modes"]}_lambda_{job["penalty"]:g}'
            groups.setdefault(key, []).append(json.loads(path.read_text())["arms"])
    summary = {}
    for group, seeds in groups.items():
        size = len(seeds[0]["live"])
        rng = np.random.default_rng(503017)
        index_s = rng.integers(len(seeds), size=(10000,len(seeds),1))
        index_i = rng.integers(size, size=(10000,1,size))
        arms = sorted(set().union(*(set(s) for s in seeds)))
        pairs = {}
        for arm in arms:
            if arm == "live":
                continue
            pairs[arm] = {}
            for name in METRICS:
                first = np.array([[r.get(name,np.nan) for r in s["live"]] for s in seeds])
                second = np.array([[r.get(name,np.nan) for r in s.get(arm,[{}]*size)] for s in seeds])
                diff = first - second
                good = np.isfinite(diff)
                record = dict(n_seeds=len(seeds), n_starts=size, pairs_complete=int(good.sum()),
                              pairs_expected=int(good.size), dqn_mean=float(first[np.isfinite(first)].mean()) if np.isfinite(first).any() else None,
                              comparator_mean=float(second[np.isfinite(second)].mean()) if np.isfinite(second).any() else None)
                if good.all():
                    dist = diff[index_s,index_i].mean(axis=(1,2))
                    record.update(dqn_minus_comparator=float(diff.mean()), ci95=np.quantile(dist,[.025,.975]).tolist())
                pairs[arm][name] = record
        summary[group] = pairs
    write(folder / "aggregate.json", summary)


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    policies = lock_policies()
    if not policies:
        persist(phase="no stable development policy; independent panels sealed")
        return
    base_solver=Simulator(DT,INTERVAL,Task("D","below",THRESHOLD,DESIGN["task"]["softness"],0.1))
    dev=load(campaign.OLD/"development.npz")["omega_hat"]
    constants={m:choose_constant(m,base_solver,dev) for m in DESIGN["modes"]}
    for name,horizon,n,seed in (
        ("evaluation25",DESIGN["policy_selection_horizon_TL"],DESIGN["selection_starts"],DESIGN["selection_attractor_rng"]),
        ("confirmation50",DESIGN["confirmation_horizon_TL"],DESIGN["confirmation_starts"],DESIGN["confirmation_attractor_rng"])):
        folder=OUT/name
        folder.mkdir(exist_ok=True)
        starts=make_panel(folder,"starts",n,seed)
        for policy in policies:
            job=policy["job"]
            dest=folder/job["id"]
            persist(phase=name,current=job["id"],horizon_TL=horizon)
            if not (dest/"metrics.json").exists():
                evaluate(dest,policy,starts,horizon,constants[job["modes"]])
        summarize_panel(folder,policies)
    from burst_figures import make_figures
    make_figures(OUT,policies,DESIGN)
    persist(phase="complete",n_locked=len(policies),n_prespecified=18)


if __name__ == "__main__":
    main()
