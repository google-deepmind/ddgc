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

"""GFlowNet agent for continuous action spaces.

Implements a GFlowNet-style policy that samples trajectories proportional
to a reward function. Uses a flow-matching objective to train the policy.

In continuous action spaces, we use a trajectory balance objective:
  L = (log Z + log P_F(tau) - log R(tau) - log P_B(tau))^2

where:
  P_F = forward policy (our actor)
  P_B = backward policy (uniform or learned)
  R(tau) = trajectory reward (sum of goal rewards)
  Z = partition function (learned scalar)
"""

from collections.abc import Sequence

from absl import app
from absl import flags
from absl import logging
import jax
import jax.numpy as jnp
import numpy as np
import optax

from ddgc.agents.common import checkpointing
from ddgc.agents.common import eval_metrics as eval_lib
from ddgc.agents.common import logging_utils
from ddgc.agents.common import networks
from ddgc.agents.common import replay_buffer as rb
from ddgc.jaxmgrl import utils as env_utils

_ENV_NAME = flags.DEFINE_string('env_name', 'ant', 'Environment name.')
_SEED = flags.DEFINE_integer('seed', 0, 'Random seed.')
_TOTAL_ENV_STEPS = flags.DEFINE_integer(
    'total_env_steps', 5_000_000, 'Total env steps.'
)
_NUM_ENVS = flags.DEFINE_integer('num_envs', 64, 'Number of parallel envs.')
_EPISODE_LENGTH = flags.DEFINE_integer('episode_length', 500, 'Episode length.')
_BATCH_SIZE = flags.DEFINE_integer('batch_size', 1024, 'Batch size.')
_REPLAY_BUFFER_SIZE = flags.DEFINE_integer(
    'replay_buffer_size', 1_000_000, 'Replay buffer capacity.'
)
_ACTOR_LR = flags.DEFINE_float('actor_lr', 3e-4, 'Actor learning rate.')
_CRITIC_LR = flags.DEFINE_float('critic_lr', 3e-4, 'Critic learning rate.')
_LOGZ_LR = flags.DEFINE_float('logz_lr', 1e-2, 'Log Z learning rate.')
_DISCOUNT = flags.DEFINE_float('discount', 0.99, 'Discount factor.')
_TAU = flags.DEFINE_float('tau', 0.005, 'Soft update coefficient.')
_HIDDEN_DIM = flags.DEFINE_integer('hidden_dim', 256, 'Hidden layer size.')
_NUM_LAYERS = flags.DEFINE_integer('num_layers', 2, 'Number of hidden layers.')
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
_REWARD_SCALE = flags.DEFINE_float('reward_scale', 5.0, 'Reward scale for GFN.')
_TB_LAMBDA = flags.DEFINE_float('tb_lambda', 0.9, 'Lambda for TB objective.')
_FINAL_EVAL_EPISODES = flags.DEFINE_integer(
    'final_eval_episodes', 1000, 'Episodes for final eval.'
)


def gfn_trajectory_balance_loss(
    actor_params,
    actor_net,
    log_z,
    obs_traj,
    action_traj,
    reward_traj,
    discount,
    reward_scale,
) -> jax.Array:
  """Trajectory balance loss for GFlowNet.

  Args:
    actor_params: Parameters of the GFlowNet actor network.
    actor_net: GFlowNetActor network module.
    log_z: Log partition function (scalar).
    obs_traj: Observations trajectory of shape (T, B, obs_dim).
    action_traj: Actions trajectory of shape (T, B, action_dim).
    reward_traj: Rewards trajectory of shape (T, B).
    discount: Discount factor gamma.
    reward_scale: Scale factor for trajectory reward.

  Returns:
    Scalar TB loss averaged over the batch.
  """
  traj_len = obs_traj.shape[0]

  log_pf = jnp.zeros(obs_traj.shape[1])
  for t in range(traj_len):
    mean, log_std = actor_net.apply(actor_params, obs_traj[t])
    std = jnp.exp(log_std)
    x_t = jnp.arctanh(jnp.clip(action_traj[t], -1 + 1e-6, 1 - 1e-6))
    log_pf_t = (
        jax.scipy.stats.norm.logpdf(x_t, mean, std)
        - jnp.log(1 - action_traj[t] ** 2 + 1e-6)
    ).sum(axis=-1)
    log_pf = log_pf + log_pf_t

  gammas = jnp.array([discount**t for t in range(traj_len)])
  traj_reward = jnp.sum(reward_traj * gammas[:, None], axis=0)
  log_r = jnp.log(reward_scale * traj_reward + 1e-8)

  loss = jnp.mean((log_z + log_pf - log_r) ** 2)
  return loss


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

  actor_net = networks.GFlowNetActor(hidden_dims, action_dim)
  critic_net = networks.DoubleCritic(hidden_dims)

  rng, rng_a, rng_c = jax.random.split(rng, 3)
  dummy_obs = jnp.zeros((1, obs_dim))
  dummy_action = jnp.zeros((1, action_dim))
  actor_params = actor_net.init(rng_a, dummy_obs)
  critic_params = critic_net.init(rng_c, dummy_obs, dummy_action)
  target_critic_params = critic_params

  actor_tx = optax.adam(_ACTOR_LR.value)
  critic_tx = optax.adam(_CRITIC_LR.value)
  logz_tx = optax.adam(_LOGZ_LR.value)

  actor_opt = actor_tx.init(actor_params)
  critic_opt = critic_tx.init(critic_params)
  log_z = jnp.zeros(())
  logz_opt = logz_tx.init(log_z)

  start_step = 0
  buffer = rb.ReplayBuffer(obs_dim, action_dim, _REPLAY_BUFFER_SIZE.value)
  if _CHECKPOINT_DIR.value:
    ckpt_path = f'{_CHECKPOINT_DIR.value}/checkpoint.npz'
    ckpt = checkpointing.load_full_checkpoint(ckpt_path)
    if ckpt is not None:
      actor_params = ckpt['actor_params']
      critic_params = ckpt['critic_params']
      target_critic_params = ckpt['target_critic_params']
      log_z = ckpt['log_z']
      actor_opt = ckpt['actor_opt']
      critic_opt = ckpt['critic_opt']
      logz_opt = ckpt['logz_opt']
      buffer.load_state_dict(ckpt['buffer'])
      start_step = int(ckpt['total_steps'])
      logging.info('Resumed from checkpoint at step %d', start_step)

  env_reset = jax.jit(jax.vmap(env.reset))  # pylint: disable=attribute-error
  env_step = jax.jit(jax.vmap(env.step))  # pylint: disable=attribute-error

  rng, rng_reset = jax.random.split(rng)
  rng_resets = jax.random.split(rng_reset, _NUM_ENVS.value)
  env_state = env_reset(rng_resets)
  episode_steps = jnp.zeros(_NUM_ENVS.value, dtype=jnp.int32)
  episode_obs = [[] for _ in range(_NUM_ENVS.value)]
  episode_actions = [[] for _ in range(_NUM_ENVS.value)]
  episode_rewards = [[] for _ in range(_NUM_ENVS.value)]

  total_steps = start_step

  while total_steps < _TOTAL_ENV_STEPS.value:
    rng, rng_actions = jax.random.split(rng)
    rng_action_batch = jax.random.split(rng_actions, _NUM_ENVS.value)
    obs_batch = env_state.obs

    def get_action(obs, rng_a):
      mean, log_std = actor_net.apply(actor_params, obs[None])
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

    for i in range(_NUM_ENVS.value):
      episode_obs[i].append(obs_np[i])
      episode_actions[i].append(action_np[i])
      episode_rewards[i].append(reward_np[i])

    episode_steps = episode_steps + 1
    reset_mask = (episode_steps >= _EPISODE_LENGTH.value) | (done_np > 0.5)
    buffer.add(obs_np, action_np, reward_np, next_obs_np, done_np)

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
      for i in reset_indices:
        episode_obs[i] = []
        episode_actions[i] = []
        episode_rewards[i] = []
      episode_steps = episode_steps.at[reset_indices].set(0)
    else:
      env_state = next_env_state

    total_steps += _NUM_ENVS.value
    metrics = {}
    c_loss = jax.numpy.nan

    if buffer.size >= _MIN_REPLAY_SIZE.value:
      for _ in range(_UPDATES_PER_STEP.value):
        rng, rng_sample = jax.random.split(rng)
        batch = buffer.sample(rng_sample, _BATCH_SIZE.value)

        def critic_loss_fn(c_params):
          # pylint: disable=cell-var-from-loop
          next_mean, _ = actor_net.apply(actor_params, batch.next_obs)
          next_action = jnp.tanh(next_mean)
          tq1, tq2 = critic_net.apply(
              target_critic_params, batch.next_obs, next_action
          )
          target_q = batch.reward * _REWARD_SCALE.value + (
              1.0 - batch.done
          ) * _DISCOUNT.value * jnp.minimum(tq1, tq2)
          target_q = jax.lax.stop_gradient(target_q)
          q1, q2 = critic_net.apply(c_params, batch.obs, batch.action)
          return jnp.mean((q1 - target_q) ** 2 + (q2 - target_q) ** 2)

        c_loss, c_grads = jax.value_and_grad(critic_loss_fn)(critic_params)
        c_updates, critic_opt = critic_tx.update(c_grads, critic_opt)
        critic_params = optax.apply_updates(critic_params, c_updates)

        target_critic_params = optax.incremental_update(
            critic_params, target_critic_params, _TAU.value
        )

        def actor_and_logz_loss(params_and_logz):
          # pylint: disable=cell-var-from-loop
          a_params, lz = params_and_logz
          q1, q2 = critic_net.apply(critic_params, batch.obs, batch.action)
          min_q = jnp.minimum(q1, q2)
          actor_loss = -jnp.mean(min_q)

          mean, log_std = actor_net.apply(a_params, batch.obs)
          std = jnp.exp(log_std)
          x_t = jnp.arctanh(jnp.clip(batch.action, -1 + 1e-6, 1 - 1e-6))
          log_pf = (
              jax.scipy.stats.norm.logpdf(x_t, mean, std)
              - jnp.log(1 - batch.action**2 + 1e-6)
          ).sum(axis=-1)
          log_r = jnp.log(_REWARD_SCALE.value * batch.reward + 1e-8)
          tb_loss = jnp.mean((lz + log_pf - log_r) ** 2)

          return actor_loss + _TB_LAMBDA.value * tb_loss, {
              'actor_loss': actor_loss,
              'tb_loss': tb_loss,
              'log_z': lz,
          }

        (_, metrics), grads = jax.value_and_grad(
            actor_and_logz_loss, has_aux=True
        )((actor_params, log_z))
        a_grads, lz_grads = grads

        a_updates, actor_opt = actor_tx.update(a_grads, actor_opt)
        actor_params = optax.apply_updates(actor_params, a_updates)

        lz_updates, logz_opt = logz_tx.update(lz_grads, logz_opt)
        log_z = optax.apply_updates(log_z, lz_updates)

      if total_steps % 1000 == 0:
        metrics['train/step'] = total_steps
        metrics['train/critic_loss'] = float(c_loss)
        metrics['train/replay_buffer_size'] = buffer.size
        logger.log_scalars(metrics, total_steps)

    if total_steps % _EVAL_EVERY.value == 0:
      rng, rng_eval = jax.random.split(rng)
      eval_rng_resets = jax.random.split(rng_eval, _EVAL_EPISODES.value)
      eval_states = env_reset(eval_rng_resets)
      eval_rewards = jnp.zeros(_EVAL_EPISODES.value)
      eval_goals = jnp.zeros(_EVAL_EPISODES.value)

      for _ in range(_EPISODE_LENGTH.value):
        rng, rng_eval_a = jax.random.split(rng)
        eval_rngs = jax.random.split(rng_eval_a, _EVAL_EPISODES.value)

        def eval_action(obs, _):
          mean, _ = actor_net.apply(actor_params, obs[None])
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
                'actor_params': actor_params,
                'critic_params': critic_params,
                'target_critic_params': target_critic_params,
                'log_z': log_z,
                'actor_opt': actor_opt,
                'critic_opt': critic_opt,
                'logz_opt': logz_opt,
                'buffer': buffer.state_dict(),
                'total_steps': total_steps,
            },
            ckpt_path,
        )

  logging.info('GFlowNet training complete. Total steps: %d', total_steps)

  def final_policy_fn(obs_batch, rng_act, stochastic):
    rng_acts = jax.random.split(rng_act, obs_batch.shape[0])

    def _act(obs, rng_a):
      mean, log_std = actor_net.apply(actor_params, obs[None])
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
      'agent': 'gflownet',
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
      'tb_lambda': _TB_LAMBDA.value,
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
