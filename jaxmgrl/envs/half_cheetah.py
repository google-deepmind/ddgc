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
"""Multi-goal HalfCheetah environment."""

from typing import List

from brax import base
from brax.envs import half_cheetah as brax_half_cheetah
import brax.envs.base
from brax.io import html
import jax
from jax import numpy as jp
import numpy as np

from ddgc.jaxmgrl.envs import utils


State = brax.envs.base.State

_NUM_GOALS = 6
_THRESHOLD = 0.15

_GOALS = [
    [1.0],
    [3.0],
    [5.0],
    [7.0],
    [9.0],
    [10.0],
]


class Halfcheetah(brax_half_cheetah.Halfcheetah):
  """Multi-goal HalfCheetah: binary reward based on x-position proximity to nearest goal."""

  def __init__(self, rng: jax.Array, backend: str = 'generalized', **kwargs):
    del rng
    super().__init__(backend=backend, **kwargs)
    self._goals = jp.array(_GOALS)
    self._num_goals = _NUM_GOALS
    self._threshold = _THRESHOLD
    goals = np.array(_GOALS)
    goal_positions = np.column_stack(
        [goals[:, 0], np.zeros(len(goals)), np.full(len(goals), 0.5)]
    )
    self._render_sys = utils.sys_with_goal_spheres(
        self.sys,
        'envs/assets/half_cheetah.xml',
        goal_positions,
        radius=_THRESHOLD,
    )

  def step(self, state: State, action: jax.Array) -> State:
    pipeline_state0 = state.pipeline_state
    assert pipeline_state0 is not None
    pipeline_state = self.pipeline_step(pipeline_state0, action)

    torso_x = pipeline_state.x.pos[0, 0]
    dists = jax.vmap(lambda g: jp.abs(torso_x - g[0]))(self._goals)
    min_dist = jp.min(dists)
    reward = jp.where(min_dist < self._threshold, 1.0, 0.0)

    obs = self._get_obs(pipeline_state)
    state.metrics.update(
        x_position=torso_x,
        x_velocity=jp.zeros(()),
        reward_run=jp.zeros(()),
        reward_ctrl=jp.zeros(()),
    )
    return state.replace(pipeline_state=pipeline_state, obs=obs, reward=reward)  # pylint: disable=attribute-error

  def render(
      self,
      trajectory: List[base.State],
      height: int = 480,
      camera: str | None = None,
  ) -> str:
    """Returns an HTML string visualizing the trajectory with goal markers."""
    return html.render(self._render_sys, trajectory, height=height)
