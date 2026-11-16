"""Check batched calibration against the original scalar simulation path."""
from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np

import DeepQLearning as deep
import EvaluateDQNRobustness as robust
import MinimizeDQNLookahead as experiment


class LowLookaheadTests(unittest.TestCase):
    def policy_and_settings(self):
        settings = replace(deep.DEEP_EXPERIMENT_DEFAULTS, hidden_layers=(8, 8),
                           discount_factor=0., potential_shaping_weight=0.,
                           evaluation_lyapunov_times=.2)
        network = deep.QNetwork(9, settings.hidden_layers)
        for parameter in network.parameters():
            parameter.data.zero_()
        network.layers[-1].bias.data[7] = 1.
        return robust.FrozenDQNPolicy({"online_network_state": network.state_dict()}, settings), settings

    def test_batch_matches_scalar_dynamics_rewards_and_scaled_forcing(self):
        policy, settings = self.policy_and_settings()
        starts = np.array([[-8., -9., 27.], [8., 9., 27.], [.1, -10., 27.]])
        batch = experiment.evaluate_batch(settings, policy, starts, gain=.25)
        scaled = replace(settings, action_low=settings.action_low * .25, action_high=settings.action_high * .25)
        scalar = robust.evaluate_in_chunks(scaled, policy, starts, label="Unit test", chunk_size=3)
        np.testing.assert_allclose(batch["trajectories"], scalar["trajectories"], atol=1e-12)
        np.testing.assert_allclose(batch["episode_rewards"], scalar["episode_rewards"], atol=1e-12)
        np.testing.assert_allclose(batch["control_values"], scalar["control_values"])
        self.assertEqual(experiment.summarize(batch, starts)["negative_sample_count"],
                         experiment.summarize(scalar, starts)["negative_sample_count"])

    def test_zero_gain_needs_no_network_and_applies_exactly_zero_forcing(self):
        policy, settings = self.policy_and_settings()
        starts = np.array([[-8., -9., 27.], [8., 9., 27.]])
        with patch.object(policy, "select_actions", side_effect=AssertionError("zero reference called network")):
            result = experiment.evaluate_batch(settings, policy, starts, gain=0.)
        np.testing.assert_array_equal(result["control_values"], np.zeros_like(result["control_values"]))

    def test_mirror_paired_zero_reference_is_exactly_fifty_percent(self):
        policy, settings = self.policy_and_settings()
        negative = np.array([[-8., -9., 27.], [-.1, -10., 27.]])
        starts = np.concatenate((negative, negative * [-1., -1., 1.]))
        result = experiment.evaluate_batch(settings, policy, starts, gain=0.)
        summary = experiment.summarize(result, starts)
        self.assertEqual(2 * summary["negative_sample_count"], summary["total_sample_count"])
        self.assertFalse(summary["strictly_above_50"])

    def test_calibrated_controller_returns_scaled_actuator_forcing(self):
        policy, settings = self.policy_and_settings()
        controller = experiment.CalibratedDQNPolicy(policy, .25)
        state = np.array([-8., -9., 27.])
        self.assertEqual(controller.select_action(state), 7)
        self.assertAlmostEqual(controller.select_forcing(state), 1.875 * .25)
        self.assertAlmostEqual(controller.settings.action_high, settings.action_high * .25)


if __name__ == "__main__":
    unittest.main()
