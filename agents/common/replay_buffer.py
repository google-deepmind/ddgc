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

"""Replay buffer implementations for RL agents."""

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np


class Transition(NamedTuple):
  obs: jax.Array
  action: jax.Array
  reward: jax.Array
  next_obs: jax.Array
  done: jax.Array


class ReplayBuffer:
  """Circular replay buffer backed by numpy arrays."""

  def __init__(self, obs_dim: int, action_dim: int, capacity: int):
    self._capacity = capacity
    self._size = 0
    self._ptr = 0
    self._obs = np.zeros((capacity, obs_dim), dtype=np.float32)
    self._action = np.zeros((capacity, action_dim), dtype=np.float32)
    self._reward = np.zeros((capacity,), dtype=np.float32)
    self._next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
    self._done = np.zeros((capacity,), dtype=np.float32)

  def add(self, obs, action, reward, next_obs, done):  # pylint: disable=missing-function-docstring
    n = obs.shape[0] if obs.ndim > 1 else 1
    if obs.ndim == 1:
      obs = obs[None]
      action = action[None]
      reward = np.array([reward])
      next_obs = next_obs[None]
      done = np.array([done])
    idxs = np.arange(self._ptr, self._ptr + n) % self._capacity
    self._obs[idxs] = obs
    self._action[idxs] = action
    self._reward[idxs] = reward
    self._next_obs[idxs] = next_obs
    self._done[idxs] = done
    self._ptr = (self._ptr + n) % self._capacity
    self._size = min(self._size + n, self._capacity)

  def sample(self, rng: jax.Array, batch_size: int) -> Transition:
    key = jax.random.randint(rng, (batch_size,), 0, self._size)
    idxs = np.array(key)
    return Transition(
        obs=jnp.array(self._obs[idxs]),
        action=jnp.array(self._action[idxs]),
        reward=jnp.array(self._reward[idxs]),
        next_obs=jnp.array(self._next_obs[idxs]),
        done=jnp.array(self._done[idxs]),
    )

  @property
  def size(self) -> int:
    return self._size

  def get_all_obs(self) -> np.ndarray:
    return self._obs[: self._size]

  def state_dict(self) -> dict[str, Any]:
    return {
        'obs': self._obs,
        'action': self._action,
        'reward': self._reward,
        'next_obs': self._next_obs,
        'done': self._done,
        'ptr': self._ptr,
        'size': self._size,
    }

  def load_state_dict(self, d: dict[str, Any]):
    self._obs = d['obs']
    self._action = d['action']
    self._reward = d['reward']
    self._next_obs = d['next_obs']
    self._done = d['done']
    self._ptr = int(d['ptr'])
    self._size = int(d['size'])


class TrajectoryBuffer:
  """Stores full trajectories (lists of Transition) for DDGC goal buffer."""

  def __init__(self, max_trajectories: int = 10000):
    self._max = max_trajectories
    self._trajectories: list[list[Transition]] = []

  def add_trajectory(self, trajectory: list[Transition]):
    if len(self._trajectories) >= self._max:
      self._trajectories.pop(0)
    self._trajectories.append(trajectory)

  def get_all_transitions(self) -> list[Transition]:
    result = []
    for traj in self._trajectories:
      result.extend(traj)
    return result

  @property
  def num_trajectories(self) -> int:
    return len(self._trajectories)

  def state_dict(self) -> dict[str, Any]:
    return {'trajectories': self._trajectories}

  def load_state_dict(self, d: dict[str, Any]):
    self._trajectories = d['trajectories']
