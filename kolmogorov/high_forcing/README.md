# Double DQN at movie-reference forcing levels

This follow-up uses the original Double DQN architecture and HydroGym flow solver. The 385-action dictionary includes zero, single modes, mode pairs, and four-mode actions with instantaneous coefficient norm up to 2.8. Development calibrated the effort penalty to the RMS actuator norms displayed in Patrick’s 25-Lyapunov-time movies.

| Objective | Reference RMS | Outcome |
|---|---:|---|
| Peak vorticity | 0.861 | Passed confirmation. Held-out RMS 0.852 across 24 starting fields. |
| Dissipation | 0.871 | Completed confirmation. All three seed RMS values, 0.975–1.013, exceeded the upper bound of 0.958. The independent holdout stayed sealed. |

Peak-vorticity means were 8.22 uncontrolled, 8.47 with the original low-forcing DQN, 12.39 with the high-forcing DQN, and 13.05 with the effort-matched constant. The paired high-forcing DQN difference against the constant was −0.65 with a bootstrap 95% interval of [−0.91, −0.40].

## Figures

- [Forcing calibration and independent confirmation](figures/forcing_calibration_and_confirmation.svg)
- [Peak-vorticity held-out comparison](figures/peak_heldout_comparison.svg)
- [Dissipation confirmation effects](figures/dissipation_confirmation_effect.svg)
- [Peak-vorticity time series](figures/peak_25tl_time_series.svg) and [dissipation time series](figures/dissipation_25tl_time_series.svg) from the regenerated development movie start

![Peak-vorticity held-out comparison](figures/peak_heldout_comparison.svg)

## Code and reproduction

The [high-forcing source](source/) contains the queue, modified trainer, plotting scripts, and verified movie-reference metadata. The controller, preprocessing and statistics modules are shared with the [original DQN source](../double_dqn/source/). See the [protocol](Protocol.md) and [exact aggregate metrics](metrics.json).

Use the [original environment and solver setup](../double_dqn/Reproduction.md). Restore the original data and locked checkpoints from the [experiment release](https://github.com/Rivers-ca/Chaos-research/releases/tag/kolmogorov-dqn-25tl-v1). With the original experiment data in `LOW_FORCE`, a new output directory in `OUT`, a checkout of Patrick’s pinned solver in `SOLVER`, and the released HydroGym tree in `HYDROGYM`, run from this folder. Install FFmpeg on the executable search path for movie rendering.

```bash
export PYTHONPATH="$PWD/source:$PWD/../double_dqn/source:$SOLVER/kolmogorov:$HYDROGYM"
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
python -u source/authority.py "$OUT" "$LOW_FORCE"
python source/plot_completed_results.py "$OUT"
```
