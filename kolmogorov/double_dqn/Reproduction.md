# Reproduction

The experiments used Patrick’s solver from [the pinned upstream checkout](https://github.com/pf0010/Chaos-Research/tree/eda889810269ea1fa7edfca498d007feec74cc5a/kolmogorov). The execution platform was an Apple Silicon Mac with Python 3.12.16, PyTorch 2.15.0 and CPU JAX 0.10.2. The full environment freeze is in `source/mac-verified-freeze.txt`.

Download the five data archives from the [experiment release](https://github.com/Rivers-ca/Chaos-research/releases/tag/kolmogorov-dqn-25tl-v1) and unpack them into a single experiment output directory. This restores the prepared inputs, all run checkpoints, per-batch trajectories, and the MIT-licensed HydroGym snapshot used by the runs. Match downloads against [SHA256SUMS](https://github.com/Rivers-ca/Chaos-research/releases/download/kolmogorov-dqn-25tl-v1/SHA256SUMS).

Clone Patrick’s repository and check out `eda889810269ea1fa7edfca498d007feec74cc5a`. Set `PYTHONPATH` to include its `kolmogorov` directory, the unpacked `vendor/hydrogym` directory, and this folder’s `source` directory. Install the Mac dependency versions for full replay. Select the CPU backend with `JAX_PLATFORMS=cpu`, set `OMP_NUM_THREADS=1` and `OPENBLAS_NUM_THREADS=1`, and use `MPLBACKEND=Agg` for file-only rendering.

Use a fresh output directory for a clean rerun. From this folder, set `RUN` to its absolute path and invoke:

```sh
python source/check_adapter.py
python source/prepare.py "$RUN/data"
python source/run.py "$RUN" --task peak
python source/run.py "$RUN" --task dissipation
python source/run.py "$RUN" --task low_occupancy
python source/refine.py "$RUN" dissipation
python source/audit.py "$RUN"
python source/report.py "$RUN"
python source/report.py "$RUN/refinement"
python source/heldout_figure.py "$RUN"
```

Only invoke the refinement after a failed first independent confirmation without a held-out lock. To inspect the published evidence, render or audit the unpacked saved arrays. The policy and validation scripts hold immutable protocol and policy identities. `source/as_executed/` preserves the two original driver versions. The current drivers also fix an omitted field in the coarse-versus-fine summary. `source/assemble.py` reconstructs that summary from locked arrays without rerunning a held-out trajectory.

The five downloads group fitting data and source dependencies, development runs, and each objective’s prospective evaluation. Checkpoints retain the optimizer, replay, RNG states and environment state where applicable. Evaluation archives include the start panels, controlled and uncontrolled arrays, commands, and the finer-timestep checks. Local caches and process lock files are unnecessary for replay.
