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
"""Multi-goal Reacher environment."""

from typing import List

from brax import base
from brax import math
from brax.envs import reacher as brax_reacher
import brax.envs.base
from brax.io import html
import jax
from jax import numpy as jp
import numpy as np

from ddgc.jaxmgrl.envs import utils

State = brax.envs.base.State
_NUM_GOALS = 10
_THRESHOLD = 0.01

_GOALS = [
    [0.15, 0.0],
    [-0.15, 0.0],
    [0.0, 0.15],
    [0.0, -0.15],
    [0.1, 0.1],
    [-0.1, 0.1],
    [0.1, -0.1],
    [-0.1, -0.1],
    [0.18, 0.05],
    [-0.05, 0.18],
]


class Reacher(brax_reacher.Reacher):
  """Multi-goal Reacher: binary reward based on fingertip proximity to nearest goal."""

  def __init__(self, rng: jax.Array, backend: str = 'generalized', **kwargs):
    del rng
    super().__init__(backend=backend, **kwargs)
    self._goals = jp.array(_GOALS)
    self._num_goals = _NUM_GOALS
    self._threshold = _THRESHOLD
    goal_positions = np.column_stack(
        [np.array(_GOALS), np.full(len(_GOALS), 0.01)]
    )
    self._render_sys = utils.sys_with_goal_spheres(
        self.sys, 'envs/assets/reacher.xml', goal_positions, radius=_THRESHOLD
    )

  def reset(self, rng: jax.Array) -> State:
    _, rng1, rng2 = jax.random.split(rng, 3)

    q = self.sys.init_q + jax.random.uniform(
        rng1, (self.sys.q_size(),), minval=-0.1, maxval=0.1
    )
    qd = jax.random.uniform(
        rng2, (self.sys.qd_size(),), minval=-0.005, maxval=0.005
    )

    q = q.at[2:].set(jp.array([0.0, 0.0]))
    qd = qd.at[2:].set(0)

    pipeline_state = self.pipeline_init(q, qd)

    obs = self._get_obs(pipeline_state)
    reward, done, zero = jp.zeros(3)
    metrics = {
        'reward': zero,
    }
    return State(pipeline_state, obs, reward, done, metrics)

  def step(self, state: State, action: jax.Array) -> State:
    pipeline_state = self.pipeline_step(state.pipeline_state, action)
    obs = self._get_obs(pipeline_state)

    tip_pos = (
        pipeline_state.x.take(1)
        .do(base.Transform.create(pos=jp.array([0.11, 0, 0])))
        .pos
    )
    tip_xy = tip_pos[:2]

    dists = jax.vmap(lambda g: math.safe_norm(tip_xy - g))(self._goals)
    min_dist = jp.min(dists)
    reward = jp.where(min_dist < self._threshold, 1.0, 0.0)

    state.metrics.update(reward=reward)
    return state.replace(pipeline_state=pipeline_state, obs=obs, reward=reward)  # pylint: disable=attribute-error

  def _get_obs(self, pipeline_state: base.State) -> jax.Array:
    theta = pipeline_state.q[:2]
    tip_vel = (
        base.Transform.create(pos=jp.array([0.11, 0, 0]))
        .do(pipeline_state.xd.take(1))
        .vel
    )
    return jp.concatenate([
        jp.cos(theta),
        jp.sin(theta),
        tip_vel[:2],
    ])

  def render(
      self,
      trajectory: List[base.State],
      height: int = 480,
      camera: str | None = None,
  ) -> str:
    """Returns an HTML string visualizing the trajectory with goal markers."""
    return html.render(self._render_sys, trajectory, height=height)
