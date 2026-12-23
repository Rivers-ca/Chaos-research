# Double DQN at movie-reference forcing levels

## Reference and units

The original 25-Lyapunov-time dissipation and peak-vorticity movies in Downloads display positive constant mode-4 amplitudes of 0.871 and 0.861. The upstream constant uses the square root of time-averaged squared actuator norm. The movies show three decimals. Rivers supplied mean-square actuator norms of 0.75864 and 0.74132, corresponding to physical mean-square control forcing of 0.37932 and 0.37066 for the orthogonal sine modes. The run records the unsigned action norm, each signed mode coefficient, and both effort conventions. Patrick’s movie uses λ = 1 and instantaneous commands larger than the displayed RMS.

## Locked experimental design

The solver and references are pinned to Patrick’s original local checkout for the earlier DQN study. Use Re = 40, a 64 × 64 grid, the corrected RK4/Crank–Nicolson solver at dt = 0.01, the existing speed probes and DQN reward definitions, and an action held for 0.5 flow-time units. One Lyapunov time is eight flow-time units. The DQN keeps its two 64-unit tanh layers, target network, replay and exponential discount.

The expanded dictionary includes zero, both signs on all four modes, simultaneous mode pairs, and signed four-mode combinations. It has multiple amplitude levels, including levels above both RMS targets. Choose the largest candidate radius that passes the fixed development stress tests. Test every extreme direction with a 32-unit constant action, a 32-unit switching schedule at the primary timestep, and an eight-unit switching schedule at half that timestep.

Calibrate only on the original development starts with λ values 0.10, 0.35, 0.75, 1.0, 1.6 and 3.0. If none qualifies, evaluate up to three additional penalties proposed from the measured effort bracket. Choose the highest objective value among stable policies with realized RMS within 10% of target. Evaluate three fresh training seeds on 16 independently generated confirmation fields. Require finite confirmation on all seeds and in-band RMS for both the fixed first seed and the median seed RMS. If the gate fails, preserve the results and render the development policy as a development illustration. The independent holdout remains sealed.

Lock the fixed seed’s checkpoint before testing the 24 fresh held-out starts. Compare 25-Lyapunov-time paired trajectories from the same starting fields against zero forcing, a positive mode-4 constant matched to each DQN trajectory’s measured RMS, and the original locked low-forcing DQN. Record paired confidence intervals, stability, and realized RMS. A held-out RMS miss remains in the record without retuning.

## Movie comparison

The movie panel uses development start 1, regenerated through the original seed mapping on the local CPU. It shows the two vorticity fields, objective traces, and signed actuator histories on the 25-Lyapunov-time axis at Patrick’s 30 fps and one frame per ten solver steps. The CPU regeneration and the DQN's action hold can lead to different trajectories from Patrick’s BPTT movies. The held-out statistics use their own independent starts.

The archived low-forcing artifacts and checkpoints are read-only inputs. The queue uses the original solver source without running BPTT. Output folders include the action table, calibration metrics, policy checkpoints, rollout batches, actuator CSV, static plots and MP4 where the corresponding stages complete.
