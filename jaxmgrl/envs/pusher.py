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
"""Multi-goal Pusher environment."""

from typing import List

from brax import base
from brax import math
from brax.envs import pusher as brax_pusher
import brax.envs.base
from brax.io import html
import jax
from jax import numpy as jp
import numpy as np

from ddgc.jaxmgrl.envs import utils


State = brax.envs.base.State
_NUM_GOALS = 5
_THRESHOLD = 0.03

_GOALS = [
    [0.45, -0.05],
    [0.3, 0.2],
    [0.4, -0.25],
    [0.2, -0.1],
    [0.35, 0.15],
]


class Pusher(brax_pusher.Pusher):
  """Multi-goal Pusher: binary reward based on object proximity to nearest goal."""

  def __init__(
      self,
      rng: jax.Array,
      backend: str = 'generalized',
      kind: str = 'easy',
      **kwargs,
  ):
    del rng, kind
    super().__init__(backend=backend, **kwargs)
    self._goals = jp.array(_GOALS)
    self._num_goals = _NUM_GOALS
    self._threshold = _THRESHOLD
    goal_positions = np.column_stack(
        [np.array(_GOALS), np.full(len(_GOALS), -0.323)]
    )
    self._render_sys = utils.sys_with_goal_spheres(
        self.sys, 'envs/assets/pusher.xml', goal_positions, radius=_THRESHOLD
    )

  def step(self, state: State, action: jax.Array) -> State:
    action_min = self.sys.actuator.ctrl_range[:, 0]
    action_max = self.sys.actuator.ctrl_range[:, 1]
    action = (action + 1) * (action_max - action_min) * 0.5 + action_min

    pipeline_state = self.pipeline_step(state.pipeline_state, action)

    x_i = pipeline_state.x.vmap().do(
        base.Transform.create(pos=self.sys.link.inertia.transform.pos)
    )
    object_xy = x_i.pos[self._object_idx, :2]

    dists = jax.vmap(lambda g: math.safe_norm(object_xy - g))(self._goals)
    min_dist = jp.min(dists)
    reward = jp.where(min_dist < self._threshold, 1.0, 0.0)

    obs = self._get_obs(pipeline_state)
    state.metrics.update(
        reward_near=jp.zeros(()),
        reward_dist=jp.zeros(()),
        reward_ctrl=jp.zeros(()),
    )
    return state.replace(pipeline_state=pipeline_state, obs=obs, reward=reward)  # pylint: disable=attribute-error

  def _get_obs(self, pipeline_state: base.State) -> jax.Array:
    x_i = pipeline_state.x.vmap().do(
        base.Transform.create(pos=self.sys.link.inertia.transform.pos)
    )
    return jp.concatenate([
        pipeline_state.q[:7],
        pipeline_state.qd[:7],
        x_i.pos[self._tips_arm_idx],
        x_i.pos[self._object_idx],
    ])

  def render(
      self,
      trajectory: List[base.State],
      height: int = 480,
      camera: str | None = None,
  ) -> str:
    """Returns an HTML string visualizing the trajectory with goal markers."""
    return html.render(self._render_sys, trajectory, height=height)
