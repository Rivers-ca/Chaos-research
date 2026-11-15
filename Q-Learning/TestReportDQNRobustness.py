"""Check paired statistics and cost accounting used by the final report."""
from dataclasses import replace
import unittest

import numpy as np

import QLearning as qlearning
import ReportDQNRobustness as report


class ReportTests(unittest.TestCase):
    def test_paired_interval_preserves_constant_improvement(self):
        result = report.paired_summary([.1, .2, .3, .4], [.2, .3, .4, .5])
        self.assertEqual(result["ics_improved"], 4)
        self.assertEqual(result["ics_worsened"], 0)
        np.testing.assert_allclose(result["descriptive_bootstrap_95_interval"], [.1, .1])

    def test_recomputed_cost_matches_actual_environment_rewards(self):
        settings = replace(qlearning.EXPERIMENT_DEFAULTS, evaluation_lyapunov_times=.05)
        env = qlearning.LorenzEnvEuler(settings, training=False)
        evaluation = {"trajectories": [], "control_values": [], "episode_lengths": [], "horizon_steps": env.horizon}
        measured = []
        for start in (qlearning.TARGET_FIXED_POINT, qlearning.POSITIVE_FIXED_POINT, [.1, -10., 27.]):
            state = env.reset(x0=start)
            trajectory, controls, total = [state.copy()], [], 0.
            for _ in range(env.horizon):
                state, reward, _, _ = env.step(7)
                trajectory.append(state.copy())
                controls.append(env.actions[7])
                total -= reward
            measured.append(total)
            evaluation["trajectories"].append(np.asarray(trajectory))
            evaluation["control_values"].append(np.asarray(controls))
            evaluation["episode_lengths"].append(env.horizon)
        self.assertAlmostEqual(report.unshaped_episode_cost(evaluation, settings), np.mean(measured))


if __name__ == "__main__":
    unittest.main()
