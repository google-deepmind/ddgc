# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

# pylint:disable=g-multiple-import
"""Multi-goal Ant environment."""

from typing import List

from brax import base
from brax import math
from brax.envs import ant as brax_ant
import brax.envs.base
from brax.io import html
import jax
from jax import numpy as jp
import numpy as np

from ddgc.jaxmgrl.envs import utils


State = brax.envs.base.State

_NUM_GOALS = 10
_THRESHOLD = 0.2

_GOALS = [
    [3.0, 0.0],
    [-3.0, 0.0],
    [0.0, 3.0],
    [0.0, -3.0],
    [2.0, 2.0],
    [-2.0, 2.0],
    [2.0, -2.0],
    [-2.0, -2.0],
    [4.0, 1.0],
    [-1.0, 4.0],
]


class Ant(brax_ant.Ant):
  """Multi-goal Ant: binary reward based on torso xy proximity to nearest goal."""

  def __init__(self, rng: jax.Array, backend: str = 'spring', **kwargs):
    del rng
    super().__init__(backend=backend, **kwargs)
    self._goals = jp.array(_GOALS)
    self._num_goals = _NUM_GOALS
    self._threshold = _THRESHOLD
    goal_positions = np.column_stack(
        [np.array(_GOALS), np.full(len(_GOALS), 0.1)]
    )
    self._render_sys = utils.sys_with_goal_spheres(
        self.sys, 'envs/assets/ant.xml', goal_positions, radius=_THRESHOLD
    )

  def step(self, state: State, action: jax.Array) -> State:
    pipeline_state0 = state.pipeline_state
    assert pipeline_state0 is not None
    pipeline_state = self.pipeline_step(pipeline_state0, action)

    torso_xy = pipeline_state.x.pos[0, :2]
    dists = jax.vmap(lambda g: math.safe_norm(torso_xy - g))(self._goals)
    min_dist = jp.min(dists)
    reward = jp.where(min_dist < self._threshold, 1.0, 0.0)

    min_z, max_z = self._healthy_z_range
    is_healthy = jp.where(pipeline_state.x.pos[0, 2] < min_z, 0.0, 1.0)
    is_healthy = jp.where(pipeline_state.x.pos[0, 2] > max_z, 0.0, is_healthy)
    done = 1.0 - is_healthy if self._terminate_when_unhealthy else 0.0

    obs = self._get_obs(pipeline_state)
    state.metrics.update(
        reward_forward=jp.zeros(()),
        reward_survive=jp.zeros(()),
        reward_ctrl=jp.zeros(()),
        reward_contact=jp.zeros(()),
        x_position=pipeline_state.x.pos[0, 0],
        y_position=pipeline_state.x.pos[0, 1],
        distance_from_origin=math.safe_norm(pipeline_state.x.pos[0]),
        x_velocity=jp.zeros(()),
        y_velocity=jp.zeros(()),
        forward_reward=jp.zeros(()),
    )
    return state.replace(  # pylint: disable=attribute-error
        pipeline_state=pipeline_state, obs=obs, reward=reward, done=done
    )

  def render(
      self,
      trajectory: List[base.State],
      height: int = 480,
      camera: str | None = None,
  ) -> str:
    """Returns an HTML string visualizing the trajectory with goal markers."""
    return html.render(self._render_sys, trajectory, height=height)
