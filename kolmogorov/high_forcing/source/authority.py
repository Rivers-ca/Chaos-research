"""Checkpointed, forward-solver-only high-authority Double DQN experiments."""
import argparse
import fcntl
import itertools
import math
from pathlib import Path
import traceback

import numpy as np
import torch

from agent import DoubleDQN
from prepare import make_panel
from protocol import paired_ci
from run import Simulator, atomic, dictionary, file_hash, load_npz, read, rollout, score, summarize, train


HERE = Path(__file__).resolve().parent
QUEUE = read(HERE / "queue.json")
REFERENCE = read(HERE / "reference.json")
INTERVAL = QUEUE["control_interval"]
DT = QUEUE["dt"]


def action_table(cap):
    axes_pairs = dictionary(dict(amplitude=1, levels=[1], no_drive=False, axis_only=False))[1:]
    quadruples = np.asarray(list(itertools.product((-0.5, 0.5), repeat=4)))
    directions = np.concatenate([axes_pairs, quadruples])
    radii = sorted({round(x, 4) for x in (0.28, 0.56, 0.80, 0.90, 1.05, 1.20, cap)
                    if x <= cap} | {round(0.72 * cap, 4)})
    return np.concatenate([np.zeros((1, 4)), (np.asarray(radii)[:, None, None]
                           * directions[None]).reshape(-1, 4)])


def stress(sim, initial, schedule):
    state = initial.copy().astype(np.complex64)
    max_dissipation = maximum_peak = 0.0
    for action in schedule:
        state, d, _, peak = sim.step(state, action)
        if not np.isfinite(state).all() or not np.isfinite(d).all() or not np.isfinite(peak).all():
            return {"stable": False}
        max_dissipation = max(max_dissipation, float(d.max()))
        maximum_peak = max(maximum_peak, float(peak.max()))
    return {"stable": True, "max_D": max_dissipation, "max_abs_vorticity": maximum_peak}


def qualify_dictionary(out, dev):
    path = out / "stability.json"
    if path.exists():
        record = read(path)
        if record["selected_radius"] is None:
            raise RuntimeError("No radius passed the fixed stability checks")
        return action_table(record["selected_radius"])
    results = []
    sim = Simulator(DT, INTERVAL, "speed")
    fine = Simulator(DT / 2, INTERVAL, "speed")
    rng = np.random.default_rng(7322)
    steps = int(32 / INTERVAL)
    for cap in QUEUE["stability_radii"]:
        actions = action_table(cap)
        extreme = actions[np.isclose(np.linalg.norm(actions, axis=1), cap)]
        starts = dev[np.arange(len(extreme)) % len(dev)]
        sustained = stress(sim, starts, itertools.repeat(extreme, steps))
        draws = rng.integers(len(actions), size=(steps, len(dev)))
        switching = stress(sim, dev, actions[draws])
        fine_switching = stress(fine, dev, actions[draws[:16]])
        results.append(dict(radius=cap, held_extremes=sustained, switching=switching,
                            fine_switching=fine_switching, action_count=len(actions)))
        print("stability", results[-1], flush=True)
        if all(x["stable"] for x in (sustained, switching, fine_switching)):
            atomic(path, dict(selected_radius=cap, candidates=results))
            np.save(out / "action_dictionary.npy", actions, allow_pickle=False)
            return actions
    atomic(path, dict(selected_radius=None, candidates=results))
    raise RuntimeError("No radius passed the fixed stability checks")


def resume_identity(path, value):
    if path.exists():
        if read(path) != value:
            raise RuntimeError(f"Frozen experiment record differs: {path}")
    else:
        atomic(path, value)


def config(penalty, cap):
    return dict(name="lambda_" + f"{penalty:.5f}".replace(".", "p"), penalty=penalty,
                amplitude=cap, epsilon=0.72, capacity=32000, obs="speed", interval=INTERVAL)


def policy(path):
    return DoubleDQN.from_state(torch.load(path, weights_only=False, map_location="cpu"))


def control_metrics(task, controlled, zero):
    result = summarize(task, controlled, zero)
    if result["completed"] != result["total"] or result["paired"] is None:
        return result
    coeff = controlled["action"]
    per_start = np.sum(coeff * coeff, axis=-1).mean(axis=-1)
    norms = np.linalg.norm(coeff, axis=-1)
    result.update(rms_action=float(np.sqrt(per_start.mean())), mean_square_action=float(per_start.mean()),
                  max_action_norm=float(norms.max()), p95_action_norm=float(np.percentile(norms, 95)),
                  max_abs_coefficient=float(np.max(np.abs(coeff))),
                  mean_mode_coefficients=coeff.mean(axis=(0, 1)).tolist(),
                  fraction_multimode=float((np.count_nonzero(coeff, axis=-1) > 1).mean()))
    return result


def inside_target(metrics, target):
    rms = metrics.get("rms_action")
    return rms is not None and abs(rms / target - 1) <= QUEUE["relative_target_tolerance"]


def dev_arm(root, task, penalty, job, actions, fit, dev, normal, baseline):
    cap = float(np.linalg.norm(actions, axis=1).max())
    cfg = config(penalty, cap)
    folder = root / "development" / cfg["name"]
    folder.mkdir(parents=True, exist_ok=True)
    metric_file = folder / "metrics.json"
    if metric_file.exists():
        return read(metric_file)
    try:
        saved = train(folder, task, cfg, job["seed_base"], fit, normal, QUEUE["pilot_transitions"],
                      action_values=actions)
        trial = rollout(folder / "rollout.npz", Simulator(DT, INTERVAL, "speed"), dev,
                        agent=policy(saved))
        metrics = control_metrics(task, trial, baseline)
    except FloatingPointError as exc:
        metrics = {"failure": str(exc)}
    record = dict(config=cfg, metrics=metrics)
    atomic(metric_file, record)
    print("development", task, cfg["name"], metrics, flush=True)
    return record


def next_penalties(arms, target):
    measured = [(a["config"]["penalty"], a["metrics"]["rms_action"])
                for a in arms if "rms_action" in a["metrics"]]
    if not measured:
        return []
    above = [(p, r) for p, r in measured if r > target]
    below = [(p, r) for p, r in measured if r < target]
    if above and below:
        left = min(above, key=lambda a: a[1] - target)
        right = min(below, key=lambda a: target - a[1])
        return [math.sqrt(left[0]*right[0]), (2*left[0]+right[0])/3, (left[0]+2*right[0])/3]
    if above:
        return [max(p for p, _ in measured)*1.6]
    return [min(p for p, _ in measured)*0.45]


def select_penalty(root, task, job, actions, fit, dev, normal, zero, target):
    calibrated = root / "calibration.json"
    if calibrated.exists():
        return read(calibrated)["selected"]
    arms = [dev_arm(root, task, p, job, actions, fit, dev, normal, zero)
            for p in QUEUE["initial_penalties"]]
    for _ in range(QUEUE["max_extra_penalties"]):
        if any(inside_target(a["metrics"], target) for a in arms):
            break
        existing = {a["config"]["penalty"] for a in arms}
        proposed = [round(p, 5) for p in next_penalties(arms, target)]
        penalty = next((p for p in proposed if p > 0 and p not in existing), None)
        if penalty is None:
            break
        arms.append(dev_arm(root, task, penalty, job, actions, fit, dev, normal, zero))
    eligible = [a for a in arms if inside_target(a["metrics"], target)]
    stable = [a for a in arms if "rms_action" in a["metrics"]]
    closest = min(stable, key=lambda a: abs(a["metrics"]["rms_action"] - target), default=None)
    selection = max(eligible, key=lambda a: a["metrics"]["score"], default=None)
    atomic(calibrated, dict(rms_target=target, arms=arms, selected=selection, closest=closest))
    return selection


def constant_schedule(actions):
    force_squared = np.sum(actions * actions, axis=-1)
    if not np.isfinite(force_squared).all():
        raise FloatingPointError("Cannot form a matched baseline for incomplete trajectories")
    matched = np.zeros_like(actions)
    matched[:, :, 0] = np.sqrt(force_squared.mean(axis=1))[:, None]
    np.testing.assert_allclose(np.sum(matched ** 2, axis=(1, 2)), force_squared.sum(axis=1), rtol=1e-12)
    return matched


def old_policy_path(original, task):
    low = original if task == "peak" else original / "refinement"
    prior = low / "prospective" / task
    locked = read(prior / "locked.json")
    design = read(prior / "protocol.json")
    seed = design.get("locked_seed", design.get("fixed_heldout_seed"))
    path = prior / "confirmation" / str(seed) / "policy.pt"
    if file_hash(path) != locked["policy"]:
        raise RuntimeError("Original low-forcing policy no longer matches its archived lock")
    return path


def compare(task, arm, comparator):
    a, _, a_ok = score(task, arm)
    b, _, b_ok = score(task, comparator)
    return paired_ci(a, b) if a_ok.all() and b_ok.all() else None


def movie_trial(out, task, dev, normal, chosen, original):
    from visualize_runs import deliver_movie, render_comparison
    movie = out / "movie_seed1"
    movie.mkdir(exist_ok=True)
    simulator = Simulator(DT, INTERVAL, "speed")
    start = dev[1:2]
    data = {
        "Uncontrolled": rollout(movie / "zero.npz", simulator, start),
        "High-authority DQN": rollout(movie / "dqn.npz", simulator, start, agent=policy(chosen)),
        "Original low-forcing DQN": rollout(movie / "low.npz", simulator, start,
                                            agent=policy(old_policy_path(original, task))),
    }
    if score(task, data["High-authority DQN"])[2].all():
        commands = constant_schedule(data["High-authority DQN"]["action"])
        data["Matched constant"] = rollout(movie / "constant.npz", simulator, start, schedule=commands)
    render_comparison(out, task, data, REFERENCE[task]["rms"], normal)
    deliver_movie(out, task, data, start, normal)


def run_task(root, original, job, actions, fit, dev, normal, zero_dev):
    task = job["task"]
    target = math.sqrt(REFERENCE[task]["mean_square"])
    out = root / task
    out.mkdir(exist_ok=True)
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        outcome_file = out / "outcome.json"
        if outcome_file.exists():
            return read(outcome_file)["state"]
        selected = select_penalty(out, task, job, actions, fit, dev, normal, zero_dev, target)
        if selected is None:
            closest = read(out / "calibration.json")["closest"]
            if closest is not None:
                ckpt = out / "development" / closest["config"]["name"] / "policy.pt"
                movie_trial(out, task, dev, normal, ckpt, original)
            atomic(outcome_file, dict(state="development RMS gate not met", closest=closest))
            return "development RMS gate not met"
        cfg = selected["config"]
        simulator = Simulator(DT, INTERVAL, "speed")
        seeds = [job["seed_base"] + i for i in (1, 2, 3)]
        plan = dict(config=cfg, seeds=seeds, fixed_policy_seed=seeds[0], reference=REFERENCE[task],
                    rms_tolerance=QUEUE["relative_target_tolerance"], protocol=job,
                    action_sha=file_hash(root / "action_dictionary.npy"), development_selection=selected)
        resume_identity(out / "protocol.json", plan)
        confirm = out / "confirmation"
        confirm.mkdir(exist_ok=True)
        confirmation_starts = make_panel(confirm, "starts", QUEUE["confirmation_starts"], job["seed_base"] + 500)
        zero_confirm = rollout(confirm / "zero.npz", simulator, confirmation_starts)
        confirmations = {}
        for seed in seeds:
            try:
                ckpt = train(confirm / str(seed), task, cfg, seed, fit, normal, QUEUE["confirmation_transitions"],
                             action_values=actions)
                result = rollout(confirm / f"{seed}.npz", simulator, confirmation_starts, agent=policy(ckpt))
                confirmations[str(seed)] = control_metrics(task, result, zero_confirm)
            except FloatingPointError as exc:
                confirmations[str(seed)] = {"failure": str(exc)}
            print("confirmation", task, seed, confirmations[str(seed)], flush=True)
        atomic(confirm / "metrics.json", confirmations)
        chosen = confirm / str(seeds[0]) / "policy.pt"
        measured = [x.get("rms_action") for x in confirmations.values()]
        if (not all(x is not None for x in measured)
                or not inside_target(confirmations[str(seeds[0])], target)
                or not inside_target({"rms_action": float(np.median(measured))}, target)):
            stable_candidate = out / "development" / cfg["name"] / "policy.pt"
            movie_trial(out, task, dev, normal, stable_candidate, original)
            atomic(outcome_file, dict(state="independent RMS/stability gate not met", confirmation=confirmations))
            return "independent RMS/stability gate not met"
        resume_identity(out / "locked.json", dict(policy=file_hash(chosen),
                        protocol=file_hash(out / "protocol.json"), confirmation=file_hash(confirm / "metrics.json")))
        held = out / "heldout"
        held.mkdir(exist_ok=True)
        field = make_panel(held, "starts", QUEUE["holdout_starts"], job["holdout_rng"])
        z = rollout(held / "zero.npz", simulator, field)
        dqn = rollout(held / "dqn.npz", simulator, field, agent=policy(chosen))
        low = rollout(held / "low.npz", simulator, field, agent=policy(old_policy_path(original, task)))
        results = dict(dqn=control_metrics(task, dqn, z), low=control_metrics(task, low, z),
                       dqn_minus_low=compare(task, dqn, low))
        if score(task, dqn)[2].all():
            const = rollout(held / "constant.npz", simulator, field, schedule=constant_schedule(dqn["action"]))
            results.update(constant=control_metrics(task, const, z), dqn_minus_constant=compare(task, dqn, const))
        state = "held-out evaluation complete"
        atomic(out / "evaluation.json", dict(state=state, target_met=inside_target(results["dqn"], target),
               rms_target=target, confirmation=confirmations, heldout=results))
        movie_trial(out, task, dev, normal, chosen, original)
        atomic(outcome_file, read(out / "evaluation.json"))
        return state


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("original", type=Path)
    args = parser.parse_args()
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    data = args.original / "data"
    if not (data / "complete.json").is_file():
        raise RuntimeError("The original preprocessing checkpoint is incomplete")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with (root / ".queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        files = {p.name: file_hash(p) for p in (HERE / n for n in
                 ("authority.py", "run.py", "agent.py", "protocol.py", "prepare.py", "visualize_runs.py",
                  "reference.json", "queue.json"))}
        files.update({n: file_hash(data / n) for n in ("fit.npz", "development.npz", "normalization.npz")})
        resume_identity(root / "manifest.json", dict(config=QUEUE, references=REFERENCE, sha256=files))
        dev = load_npz(data / "development.npz")["omega_hat"]
        fit = load_npz(data / "fit.npz")["omega_hat"]
        normal = load_npz(data / "normalization.npz")
        print("starting authority queue; original case is read-only:", args.original, flush=True)
        actions = qualify_dictionary(root, dev)
        if not (root / "action_dictionary.npy").exists():
            np.save(root / "action_dictionary.npy", actions, allow_pickle=False)
        np.testing.assert_array_equal(actions, np.load(root / "action_dictionary.npy", allow_pickle=False))
        zero_dev = rollout(root / "development_zero.npz", Simulator(DT, INTERVAL, "speed"), dev)
        outcomes = {}
        for job in QUEUE["jobs"]:
            task = job["task"]
            print("starting", task, flush=True)
            try:
                outcomes[task] = run_task(root, args.original, job, actions, fit, dev, normal, zero_dev)
            except Exception:
                traceback.print_exc()
                outcomes[task] = "error; see queue.log"
            atomic(root / "queue_status.json", outcomes)


if __name__ == "__main__":
    main()
