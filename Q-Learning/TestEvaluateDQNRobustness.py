"""Accounting checks for long-horizon evaluation and its references."""
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

import DeepQLearning as deep
import EvaluateDQNRobustness as robustness
import QLearning as qlearning


class RobustnessTests(unittest.TestCase):
    def test_frozen_policy_matches_checkpoint_greedy_actions(self):
        from TestDeepQLearning import tiny_settings
        settings = tiny_settings()
        agent = deep.DoubleDQNAgent(settings, deep.torch.device("cpu"))
        policy = robustness.FrozenDQNPolicy(agent.checkpoint(0), settings)
        for state in ([-8., -9., 27.], [8., 9., 27.], [0., 0., 0.]):
            state = np.asarray(state)
            self.assertEqual(policy.select_action(state, training=False), agent.select_action(state, training=False))
        with self.assertRaises(ValueError):
            policy.select_action(np.zeros(3), training=True)

    def test_holdout_is_balanced_and_does_not_reuse_original_eight_training_ics(self):
        starts = robustness.make_holdout_initial_states(10)
        self.assertEqual(starts.shape, (10, 3))
        self.assertEqual(np.count_nonzero(starts[:, 0] < 0), 5)
        training = qlearning.make_attractor_initial_states((0, 1, 1.05), 4)
        distances = np.linalg.norm(starts[:, None] - training[None], axis=2)
        self.assertGreater(np.min(distances), 1e-10)
        with self.assertRaises(ValueError):
            robustness.make_holdout_initial_states(9)

    def test_vectorized_constant_reference_matches_scalar_environment(self):
        settings = replace(deep.DEEP_EXPERIMENT_DEFAULTS, evaluation_lyapunov_times=.2)
        starts = np.array([[-8., -9., 27.], [8., 9., 27.], [.1, -10., 27.]])
        sweep = robustness.constant_forcing_sweep(settings, starts)
        for index, item in enumerate(sweep):
            env = qlearning.LorenzEnvEuler(settings.environment_settings(), training=False)
            per_trial = []
            for start in starts:
                state = env.reset(x0=start)
                trajectory = [state.copy()]
                for _ in range(env.horizon):
                    state, _, _, _ = env.step(index)
                    trajectory.append(state.copy())
                per_trial.append(qlearning.lobe_time_percentages([np.asarray(trajectory)])[0] / 100)
            self.assertAlmostEqual(item["mean_fraction"], np.mean(per_trial))

    def test_histogram_includes_boundaries_and_rejects_missing_trials(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "histogram.png"
            robustness.plot_histogram({"Test": {"episode_negative_lobe_percentages": [0., 51., 100.]}}, path)
            with Image.open(path) as image:
                image.verify()
            with self.assertRaises(ValueError):
                robustness.plot_histogram({"Test": {"episode_negative_lobe_percentages": [np.nan]}}, path)
        deep.plt.close("all")


if __name__ == "__main__":
    unittest.main()
