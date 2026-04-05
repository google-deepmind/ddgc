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

"""SAC with SimHash Pseudo-Count intrinsic reward."""

from collections.abc import Sequence
from typing import Any

from absl import app
from absl import flags
from absl import logging
import jax
import jax.numpy as jnp
import numpy as np

from ddgc.agents.common import checkpointing
from ddgc.agents.common import eval_metrics as eval_lib
from ddgc.agents.common import logging_utils
from ddgc.agents.common import networks
from ddgc.agents.common import replay_buffer as rb
from ddgc.agents.sac import sac as sac_lib
from ddgc.jaxmgrl import utils as env_utils

_ENV_NAME = flags.DEFINE_string('env_name', 'ant', 'Environment name.')
_SEED = flags.DEFINE_integer('seed', 0, 'Random seed.')
_TOTAL_ENV_STEPS = flags.DEFINE_integer(
    'total_env_steps', 5_000_000, 'Total env steps.'
)
_NUM_ENVS = flags.DEFINE_integer('num_envs', 64, 'Number of parallel envs.')
_EPISODE_LENGTH = flags.DEFINE_integer('episode_length', 500, 'Episode length.')
_BATCH_SIZE = flags.DEFINE_integer(
    'batch_size', 1024, 'Replay buffer batch size.'
)
_REPLAY_BUFFER_SIZE = flags.DEFINE_integer(
    'replay_buffer_size', 1_000_000, 'Replay buffer capacity.'
)
_ACTOR_LR = flags.DEFINE_float('actor_lr', 3e-4, 'Actor learning rate.')
_CRITIC_LR = flags.DEFINE_float('critic_lr', 3e-4, 'Critic learning rate.')
_ALPHA_LR = flags.DEFINE_float('alpha_lr', 3e-4, 'Alpha learning rate.')
_DISCOUNT = flags.DEFINE_float('discount', 0.99, 'Discount factor.')
_TAU = flags.DEFINE_float('tau', 0.005, 'Soft update coefficient.')
_HIDDEN_DIM = flags.DEFINE_integer('hidden_dim', 256, 'Hidden layer size.')
_NUM_LAYERS = flags.DEFINE_integer('num_layers', 2, 'Number of hidden layers.')
_REWARD_SCALING = flags.DEFINE_float('reward_scaling', 5.0, 'Reward scaling.')
_EVAL_EVERY = flags.DEFINE_integer('eval_every', 10_000, 'Eval frequency.')
_EVAL_EPISODES = flags.DEFINE_integer(
    'eval_episodes', 10, 'Number of eval episodes.'
)
_CHECKPOINT_DIR = flags.DEFINE_string(
    'checkpoint_dir', '', 'Checkpoint directory.'
)
_MIN_REPLAY_SIZE = flags.DEFINE_integer(
    'min_replay_size', 10_000, 'Min replay size.'
)
_UPDATES_PER_STEP = flags.DEFINE_integer(
    'updates_per_step', 1, 'Updates per step.'
)
_PC_BETA = flags.DEFINE_float(
    'pc_beta', 0.1, 'Pseudo-count intrinsic reward scale.'
)
_HASH_DIM = flags.DEFINE_integer(
    'hash_dim', 16, 'SimHash projection dimension.'
)
_HASH_TABLE_SIZE = flags.DEFINE_integer(
    'hash_table_size', 100_000, 'Hash table size.'
)
_FINAL_EVAL_EPISODES = flags.DEFINE_integer(
    'final_eval_episodes', 1000, 'Episodes for final eval.'
)


class SimHashCounts:
  """SimHash-based pseudo-count density model."""

  def __init__(
      self, obs_dim: int, hash_dim: int, table_size: int, rng: jax.Array
  ):
    self._table_size = table_size
    self._hash_dim = hash_dim
    self._a_mat = np.array(jax.random.normal(rng, (hash_dim, obs_dim)))
    self._counts = np.zeros(table_size, dtype=np.int64)

  def _hash(self, obs: np.ndarray) -> np.ndarray:
    projected = obs @ self._a_mat.T
    bits = (projected > 0).astype(np.int64)
    keys = np.zeros(obs.shape[0], dtype=np.int64)
    for i in range(self._hash_dim):
      keys = keys * 2 + bits[:, i]
    return keys % self._table_size

  def update(self, obs: np.ndarray) -> None:
    keys = self._hash(obs)
    np.add.at(self._counts, keys, 1)

  def bonus(self, obs: np.ndarray) -> np.ndarray:
    keys = self._hash(obs)
    counts = self._counts[keys].clip(1)
    return 1.0 / np.sqrt(counts)

  def state_dict(self) -> dict[str, Any]:
    return {'counts': self._counts, 'A': self._a_mat}

  def load_state_dict(self, d: dict[str, Any]) -> None:
    self._counts = d['counts']
    self._a_mat = d['A']


_MAX_RETRIES = 3


def _train(argv: Sequence[str]) -> None:  # pylint: disable=missing-function-docstring
  del argv

  logger = logging_utils.MetricsLogger.from_xmanager()
  rng = jax.random.PRNGKey(_SEED.value)

  rng, rng_env = jax.random.split(rng)
  env = env_utils.create_env(_ENV_NAME.value, rng_env)

  obs_dim = env.observation_size  # pylint: disable=attribute-error
  action_dim = env.action_size  # pylint: disable=attribute-error
  hidden_dims = tuple([_HIDDEN_DIM.value] * _NUM_LAYERS.value)

  config = sac_lib.SACConfig(
      actor_lr=_ACTOR_LR.value,
      critic_lr=_CRITIC_LR.value,
      alpha_lr=_ALPHA_LR.value,
      discount=_DISCOUNT.value,
      tau=_TAU.value,
      target_entropy=-action_dim / 2.0,
      hidden_dims=hidden_dims,
      reward_scaling=_REWARD_SCALING.value,
  )

  rng, rng_init, rng_hash = jax.random.split(rng, 3)
  sac_state = sac_lib.create_sac_state(rng_init, obs_dim, action_dim, config)
  pseudo_counts = SimHashCounts(
      obs_dim, _HASH_DIM.value, _HASH_TABLE_SIZE.value, rng_hash
  )

  start_step = 0
  buffer = rb.ReplayBuffer(obs_dim, action_dim, _REPLAY_BUFFER_SIZE.value)
  if _CHECKPOINT_DIR.value:
    ckpt_path = f'{_CHECKPOINT_DIR.value}/checkpoint.npz'
    ckpt = checkpointing.load_full_checkpoint(ckpt_path)
    if ckpt is not None:
      sac_state = sac_state.replace(  # pylint: disable=attribute-error
          actor_state=sac_state.actor_state.replace(
              step=ckpt['actor_step'],
              params=ckpt['actor_params'],
              opt_state=ckpt['actor_opt_state'],
              target_params=ckpt['actor_target_params'],
          ),
          critic_state=sac_state.critic_state.replace(
              step=ckpt['critic_step'],
              params=ckpt['critic_params'],
              opt_state=ckpt['critic_opt_state'],
              target_params=ckpt['critic_target_params'],
          ),
          log_alpha=ckpt['log_alpha'],
          alpha_opt_state=ckpt['alpha_opt_state'],
          step=ckpt['sac_step'],
      )
      buffer.load_state_dict(ckpt['buffer'])
      pseudo_counts.load_state_dict(ckpt['pseudo_counts'])
      start_step = int(ckpt['total_steps'])
      logging.info('Resumed from checkpoint at step %d', start_step)

  env_reset = jax.jit(jax.vmap(env.reset))  # pylint: disable=attribute-error
  env_step = jax.jit(jax.vmap(env.step))  # pylint: disable=attribute-error

  rng, rng_reset = jax.random.split(rng)
  rng_resets = jax.random.split(rng_reset, _NUM_ENVS.value)
  env_state = env_reset(rng_resets)

  total_steps = start_step
  episode_steps = jnp.zeros(_NUM_ENVS.value, dtype=jnp.int32)
  actor = networks.Actor(hidden_dims, action_dim)

  while total_steps < _TOTAL_ENV_STEPS.value:
    rng, rng_actions = jax.random.split(rng)
    rng_action_batch = jax.random.split(rng_actions, _NUM_ENVS.value)
    current_params = sac_state.actor_state.params
    obs_batch = env_state.obs

    def get_action(obs, rng_a):
      mean, log_std = actor.apply(current_params, obs[None])
      std = jnp.exp(log_std[0])
      eps = jax.random.normal(rng_a, mean[0].shape)
      x_t = mean[0] + std * eps
      return jnp.tanh(x_t)

    actions = jax.vmap(get_action)(obs_batch, rng_action_batch)
    next_env_state = env_step(env_state, actions)

    obs_np = np.array(env_state.obs)
    action_np = np.array(actions)
    reward_np = np.array(next_env_state.reward)
    next_obs_np = np.array(next_env_state.obs)
    done_np = np.array(next_env_state.done)

    intrinsic_bonus = pseudo_counts.bonus(next_obs_np)
    augmented_reward = reward_np + _PC_BETA.value * intrinsic_bonus

    episode_steps = episode_steps + 1
    reset_mask = (episode_steps >= _EPISODE_LENGTH.value) | (done_np > 0.5)
    buffer.add(obs_np, action_np, augmented_reward, next_obs_np, done_np)
    pseudo_counts.update(next_obs_np)

    if reset_mask.any():
      rng, rng_reset2 = jax.random.split(rng)
      reset_rngs = jax.random.split(rng_reset2, _NUM_ENVS.value)
      new_states = env_reset(reset_rngs)
      reset_indices = np.where(np.array(reset_mask))[0]
      env_state = jax.tree_util.tree_map(
          lambda new, old: old.at[reset_indices].set(new[reset_indices]),
          new_states,
          next_env_state,
      )
      episode_steps = episode_steps.at[reset_indices].set(0)
    else:
      env_state = next_env_state

    total_steps += _NUM_ENVS.value
    train_metrics = {}

    if buffer.size >= _MIN_REPLAY_SIZE.value:
      for _ in range(_UPDATES_PER_STEP.value):
        rng, rng_sample, rng_update = jax.random.split(rng, 3)
        batch = buffer.sample(rng_sample, _BATCH_SIZE.value)
        sac_state, train_metrics = sac_lib.sac_update(
            sac_state, batch, config, rng_update
        )

      if total_steps % 1000 == 0:
        train_metrics['train/step'] = total_steps
        train_metrics['train/intrinsic_reward'] = float(
            np.mean(intrinsic_bonus)
        )
        train_metrics['train/extrinsic_reward'] = float(np.mean(reward_np))
        train_metrics['train/replay_buffer_size'] = buffer.size
        logger.log_scalars(train_metrics, total_steps)

    if total_steps % _EVAL_EVERY.value == 0:
      rng, rng_eval = jax.random.split(rng)
      eval_rng_resets = jax.random.split(rng_eval, _EVAL_EPISODES.value)
      eval_states = env_reset(eval_rng_resets)
      eval_rewards = jnp.zeros(_EVAL_EPISODES.value)
      eval_goals = jnp.zeros(_EVAL_EPISODES.value)
      current_params_eval = sac_state.actor_state.params

      for _ in range(_EPISODE_LENGTH.value):
        rng, rng_eval_a = jax.random.split(rng)
        eval_rngs = jax.random.split(rng_eval_a, _EVAL_EPISODES.value)

        def eval_action(obs, _):
          mean, _ = actor.apply(current_params_eval, obs[None])
          return jnp.tanh(mean[0])

        eval_actions = jax.vmap(eval_action)(eval_states.obs, eval_rngs)
        eval_states = env_step(eval_states, eval_actions)
        eval_rewards = eval_rewards + eval_states.reward
        eval_goals = eval_goals + (eval_states.reward > 0.5).astype(jnp.float32)

      eval_metrics = {
          'eval/mean_reward': float(jnp.mean(eval_rewards)),
          'eval/goals_visited': float(jnp.sum(eval_goals > 0)),
      }
      logger.log_scalars(eval_metrics, total_steps)

      if _CHECKPOINT_DIR.value:
        ckpt_path = f'{_CHECKPOINT_DIR.value}/checkpoint.npz'
        checkpointing.save_full_checkpoint(
            {
                'actor_params': sac_state.actor_state.params,
                'actor_opt_state': sac_state.actor_state.opt_state,
                'actor_target_params': sac_state.actor_state.target_params,
                'actor_step': sac_state.actor_state.step,
                'critic_params': sac_state.critic_state.params,
                'critic_opt_state': sac_state.critic_state.opt_state,
                'critic_target_params': sac_state.critic_state.target_params,
                'critic_step': sac_state.critic_state.step,
                'log_alpha': sac_state.log_alpha,
                'alpha_opt_state': sac_state.alpha_opt_state,
                'sac_step': sac_state.step,
                'buffer': buffer.state_dict(),
                'pseudo_counts': pseudo_counts.state_dict(),
                'total_steps': total_steps,
            },
            ckpt_path,
        )

  logging.info('Training complete. Total steps: %d', total_steps)

  final_actor_params = sac_state.actor_state.params

  def final_policy_fn(obs_batch, rng_act, stochastic):
    rng_acts = jax.random.split(rng_act, obs_batch.shape[0])

    def _act(obs, rng_a):
      mean, log_std = actor.apply(final_actor_params, obs[None])
      if stochastic:
        std = jnp.exp(log_std[0])
        eps = jax.random.normal(rng_a, mean[0].shape)
        return jnp.tanh(mean[0] + std * eps)
      return jnp.tanh(mean[0])

    return jax.vmap(_act)(obs_batch, rng_acts)

  def goal_key_fn(obs):
    return tuple(np.round(obs[:2], 1).tolist())

  _, rng_final = jax.random.split(rng)
  final_metrics = eval_lib.run_final_eval(
      env_reset,
      env_step,
      final_policy_fn,
      gamma=_DISCOUNT.value,
      episode_length=_EPISODE_LENGTH.value,
      num_episodes=_FINAL_EVAL_EPISODES.value,
      goal_key_fn=goal_key_fn,
      rng=rng_final,
  )
  logger.log_scalars(
      {f'final_eval/{k}': v for k, v in final_metrics.items()}, total_steps
  )

  run_id, worker_id = eval_lib.get_run_ids()
  eval_lib.write_datatable_row({
      'agent': 'sac_pc',
      'run_id': run_id,
      'worker_id': worker_id,
      'env_name': _ENV_NAME.value,
      'seed': _SEED.value,
      'total_env_steps': _TOTAL_ENV_STEPS.value,
      'discount': _DISCOUNT.value,
      'hidden_dim': _HIDDEN_DIM.value,
      'num_layers': _NUM_LAYERS.value,
      'actor_lr': _ACTOR_LR.value,
      'critic_lr': _CRITIC_LR.value,
      'pc_beta': _PC_BETA.value,
      'hash_dim': _HASH_DIM.value,
      'checkpoint_dir': _CHECKPOINT_DIR.value,
      'final_eval_episodes': _FINAL_EVAL_EPISODES.value,
      **final_metrics,
  })


def main(argv: Sequence[str]) -> None:
  for attempt in range(1, _MAX_RETRIES + 1):
    try:
      _train(argv)
      return
    except Exception as e:  # pylint: disable=broad-except
      note = f'Attempt {attempt}/{_MAX_RETRIES} failed: {type(e).__name__}: {e}'
      logging.warning(note)
      eval_lib.set_work_unit_note(note)
      if attempt == _MAX_RETRIES:
        raise


if __name__ == '__main__':
  app.run(main)
