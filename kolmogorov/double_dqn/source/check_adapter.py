"""Validate the forward-path adapter without executing Patrick's controller."""
import jax
import numpy as np

from kolmogorov import Kolmogorov
from run import Simulator, configs, dictionary, matched

flow = Kolmogorov()
field = np.asarray(flow.random_state(jax.random.PRNGKey(11)))[None]
action = np.array([[.02,-.03,.01,0]])
target = Simulator(.01,.01,"speed")
state,d,peak,absolute = target.step(field,action)
np.testing.assert_allclose(state[0], flow.step(field[0],action[0]), rtol=3e-7, atol=2e-5)
np.testing.assert_allclose(d.item(), flow.dissipation(state[0]), rtol=1e-6)
np.testing.assert_allclose(peak.item(), flow.peak_vorticity(state[0]), rtol=1e-6)
assert absolute.item() >= peak.item()
for config in configs():
    actions = dictionary(config)
    np.testing.assert_array_equal(actions[0], np.zeros(4))
    np.testing.assert_array_less(np.linalg.norm(actions,axis=1),config["amplitude"]+1e-12)
assert len(matched(np.tile(action[:,None,:],(2,8,1)),"peak",4)) == 2
print("Passed solver-step, dissipation, smooth-peak, action-bound and matched-effort checks")
