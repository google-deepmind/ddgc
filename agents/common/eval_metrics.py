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

"""Evaluation metrics for RL agents: Return, Partial Entropy, Partial Gini."""

import csv
import datetime
import os
from typing import Any, Callable

from absl import logging
import numpy as np


_EPS = 1e-8


def compute_eval_metrics(
    env_reset_fn: Callable[..., Any],
    env_step_fn: Callable[..., Any],
    policy_fn: Callable[..., Any],
    gamma: float,
    episode_length: int,
    num_episodes: int,
    goal_key_fn: Callable[..., Any],
    stochastic: bool,
    rng: Any,
) -> dict[str, float]:
  """Compute Return, Partial Entropy, and Modified Partial Gini.

  Args:
    env_reset_fn: JIT-compiled vmapped env.reset(rng) -> state.
    env_step_fn: JIT-compiled vmapped env.step(state, action) -> state.
    policy_fn: (obs_batch, rng, stochastic) -> action_batch (numpy arrays).
    gamma: Discount factor.
    episode_length: Fixed episode horizon H.
    num_episodes: Number of episodes N to roll out in parallel.
    goal_key_fn: Maps next_obs[i] -> hashable bin key, or None if not a goal.
    stochastic: If True, use stochastic policy; else deterministic.
    rng: JAX random key.

  Returns:
    Dict with keys: return_mean, return_std, partial_entropy_mean,
    partial_entropy_std, partial_gini_mean, partial_gini_std.
  """
  import jax  # pylint: disable=g-import-not-at-top

  rng, rng_reset = jax.random.split(rng)
  rng_resets = jax.random.split(rng_reset, num_episodes)
  states = env_reset_fn(rng_resets)

  episode_returns = np.zeros(num_episodes, dtype=np.float64)
  bin_counts = {}
  total_weight = 0.0

  for t in range(episode_length):
    rng, rng_act = jax.random.split(rng)
    actions = policy_fn(states.obs, rng_act, stochastic)
    next_states = env_step_fn(states, actions)

    rewards_np = np.array(next_states.reward)
    discount = gamma**t
    episode_returns += discount * rewards_np

    for i in range(num_episodes):
      if rewards_np[i] > 0.5:
        key = goal_key_fn(np.array(next_states.obs[i]))
        bin_counts[key] = bin_counts.get(key, 0.0) + discount
        total_weight += discount

    states = next_states

  if total_weight > 0:
    d = {k: v / total_weight for k, v in bin_counts.items()}
  else:
    d = {}

  partial_entropy = -sum(p * np.log(p + _EPS) for p in d.values())
  partial_gini = -sum(p**2 for p in d.values())

  return_mean = float(np.mean(episode_returns))
  return_std = float(np.std(episode_returns))

  return {
      'return_mean': return_mean,
      'return_std': return_std,
      'partial_entropy_mean': partial_entropy,
      'partial_entropy_std': 0.0,
      'partial_gini_mean': partial_gini,
      'partial_gini_std': 0.0,
  }


def run_final_eval(
    env_reset_fn: Callable[..., Any],
    env_step_fn: Callable[..., Any],
    policy_fn: Callable[..., Any],
    gamma: float,
    episode_length: int,
    num_episodes: int,
    goal_key_fn: Callable[..., Any],
    rng: Any,
) -> dict[str, float]:
  """Run final evaluation with both deterministic and stochastic policies.

  Args:
    env_reset_fn: JIT-compiled vmapped env.reset(rng) -> state.
    env_step_fn: JIT-compiled vmapped env.step(state, action) -> state.
    policy_fn: (obs_batch, rng, stochastic) -> action_batch.
    gamma: Discount factor.
    episode_length: Fixed episode horizon H.
    num_episodes: Number of episodes N to roll out in parallel.
    goal_key_fn: Maps next_obs[i] -> hashable bin key.
    rng: JAX random key.

  Returns:
    Flat dict with metric keys suffixed _det and _stoch for each variant.
  """
  import jax  # pylint: disable=g-import-not-at-top

  _, rng_det, rng_stoch = jax.random.split(rng, 3)

  det_metrics = compute_eval_metrics(
      env_reset_fn,
      env_step_fn,
      policy_fn,
      gamma,
      episode_length,
      num_episodes,
      goal_key_fn,
      stochastic=False,
      rng=rng_det,
  )
  stoch_metrics = compute_eval_metrics(
      env_reset_fn,
      env_step_fn,
      policy_fn,
      gamma,
      episode_length,
      num_episodes,
      goal_key_fn,
      stochastic=True,
      rng=rng_stoch,
  )

  result = {}
  for k, v in det_metrics.items():
    result[f'{k}_det'] = v
  for k, v in stoch_metrics.items():
    result[f'{k}_stoch'] = v
  return result


def write_datatable_row(row: dict[str, Any]) -> None:
  """Append one row to a local CSV leaderboard file.

  Args:
    row: Dict containing at minimum 'agent' (str), plus any hyperparameters and
      metric values.
  """
  row = dict(row)
  row['timestamp'] = datetime.datetime.now(datetime.timezone.utc).isoformat()

  output_dir = row.pop('checkpoint_dir', '/tmp')
  csv_path = os.path.join(output_dir, 'leaderboard.csv')

  try:
    file_exists = os.path.exists(csv_path)
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    with open(csv_path, 'a', newline='') as f:
      writer = csv.DictWriter(f, fieldnames=sorted(row.keys()))
      if not file_exists:
        writer.writeheader()
      writer.writerow(row)
    logging.info('Wrote leaderboard row to %s', csv_path)
  except Exception as e:  # pylint: disable=broad-except
    logging.warning('Failed to write leaderboard row: %s', e)


def get_run_ids() -> tuple[int, int]:
  """Return (run_id, worker_id). Returns (0, 0) by default."""
  return 0, 0


def set_work_unit_note(note: str) -> None:
  """Log a note. No-op outside Google infrastructure."""
  logging.info('Note: %s', note)
