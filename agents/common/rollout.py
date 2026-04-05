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

"""Vectorized environment rollout utilities."""

from typing import Any, Callable, Union

import jax
import jax.numpy as jnp


def collect_rollout(
    env_step_fn: Callable[..., Any],
    policy_fn: Callable[..., Any],
    init_state: Any,
    rng: jax.Array,
    horizon: int,
    num_envs: int,
) -> tuple[Any, dict[str, Any]]:
  """Collect a rollout using jax.lax.scan over horizon steps.

  Args:
    env_step_fn: JIT-compiled vmapped env.step function.
    policy_fn: Function (obs, rng) -> action.
    init_state: Initial environment state (batched over num_envs).
    rng: Random key.
    horizon: Number of steps to collect.
    num_envs: Number of parallel environments.

  Returns:
    (final_state, trajectory_dict) where trajectory_dict has keys:
    obs, action, reward, next_obs, done, each of shape (horizon, num_envs, ...).
  """

  def step_fn(carry, _):
    state, rng = carry
    rng, rng_action = jax.random.split(rng)
    rng_actions = jax.random.split(rng_action, num_envs)
    obs = state.obs
    action = jax.vmap(policy_fn)(obs, rng_actions)
    next_state = env_step_fn(state, action)
    transition = {
        'obs': obs,
        'action': action,
        'reward': next_state.reward,
        'next_obs': next_state.obs,
        'done': next_state.done,
    }
    return (next_state, rng), transition

  (final_state, _), trajectory = jax.lax.scan(
      step_fn, (init_state, rng), None, length=horizon
  )
  return final_state, trajectory


def eval_policy(
    env_reset_fn: Callable[..., Any],
    env_step_fn: Callable[..., Any],
    policy_fn: Callable[..., Any],
    rng: jax.Array,
    num_episodes: int,
    episode_length: int,
) -> dict[str, Union[float, Any]]:
  """Evaluate policy over num_episodes episodes.

  Args:
    env_reset_fn: JIT-compiled vmapped env.reset(rng) -> state.
    env_step_fn: JIT-compiled vmapped env.step(state, action) -> state.
    policy_fn: Function (obs, rng) -> action.
    rng: JAX random key.
    num_episodes: Number of parallel episodes to evaluate.
    episode_length: Fixed episode horizon.

  Returns:
    Dict with 'mean_reward', 'goals_visited', 'episode_reward'.
  """
  rng, rng_reset = jax.random.split(rng)
  rng_resets = jax.random.split(rng_reset, num_episodes)
  init_states = jax.vmap(env_reset_fn)(rng_resets)

  def step_fn(carry, _):
    state, rng, ep_reward, goals = carry
    rng, rng_action = jax.random.split(rng)
    rng_actions = jax.random.split(rng_action, num_episodes)
    action = jax.vmap(policy_fn)(state.obs, rng_actions)
    next_state = env_step_fn(state, action)
    ep_reward = ep_reward + next_state.reward
    goals = goals + (next_state.reward > 0.5).astype(jnp.float32)
    return (next_state, rng, ep_reward, goals), None

  ep_reward_init = jnp.zeros(num_episodes)
  goals_init = jnp.zeros(num_episodes)
  (_, _, ep_rewards, goals), _ = jax.lax.scan(
      step_fn,
      (init_states, rng, ep_reward_init, goals_init),
      None,
      length=episode_length,
  )
  return {
      'mean_reward': float(jnp.mean(ep_rewards)),
      'goals_visited': float(jnp.sum(goals > 0)),
      'episode_reward': ep_rewards,
  }
