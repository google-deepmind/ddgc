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

"""SMM (State Marginal Matching) agent via fictitious play.

Algorithm:
  1. Fit VAE density model q(s) on replay buffer states.
  2. Define intrinsic reward r(s) = -log q(s) (uniform target p*).
  3. Train SAC policy on intrinsic reward for T steps.
  4. Sample transitions, add to replay buffer (never cleared).
  5. Repeat for num_iterations.
  Final policy = uniform mixture of all saved policy checkpoints.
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
from ddgc.agents.sac import sac as sac_lib
from ddgc.jaxmgrl import utils as env_utils

_ENV_NAME = flags.DEFINE_string('env_name', 'ant', 'Environment name.')
_SEED = flags.DEFINE_integer('seed', 0, 'Random seed.')
_TOTAL_ENV_STEPS = flags.DEFINE_integer(
    'total_env_steps', 5_000_000, 'Total env steps.'
)
_NUM_ENVS = flags.DEFINE_integer('num_envs', 64, 'Number of parallel envs.')
_EPISODE_LENGTH = flags.DEFINE_integer('episode_length', 500, 'Episode length.')
_BATCH_SIZE = flags.DEFINE_integer('batch_size', 1024, 'SAC batch size.')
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
_EVAL_EVERY = flags.DEFINE_integer('eval_every', 10_000, 'Eval frequency.')
_EVAL_EPISODES = flags.DEFINE_integer(
    'eval_episodes', 10, 'Number of eval episodes.'
)
_CHECKPOINT_DIR = flags.DEFINE_string(
    'checkpoint_dir', '', 'Checkpoint directory.'
)
_NUM_ITERATIONS = flags.DEFINE_integer('num_iterations', 10, 'SMM iterations.')
_VAE_LR = flags.DEFINE_float('vae_lr', 1e-3, 'VAE learning rate.')
_VAE_LATENT_DIM = flags.DEFINE_integer(
    'vae_latent_dim', 32, 'VAE latent dimension.'
)
_VAE_HIDDEN_DIM = flags.DEFINE_integer(
    'vae_hidden_dim', 256, 'VAE hidden dimension.'
)
_VAE_TRAIN_STEPS = flags.DEFINE_integer(
    'vae_train_steps', 1000, 'VAE training steps per iteration.'
)
_VAE_BATCH_SIZE = flags.DEFINE_integer('vae_batch_size', 256, 'VAE batch size.')
_MIN_REPLAY_SIZE = flags.DEFINE_integer(
    'min_replay_size', 5_000, 'Min replay size before training.'
)
_FINAL_EVAL_EPISODES = flags.DEFINE_integer(
    'final_eval_episodes', 1000, 'Episodes for final eval.'
)


def vae_loss_fn(params, vae, obs_batch, rng):
  """VAE ELBO loss: reconstruction + KL."""
  recon, mean, log_var = vae.apply(params, obs_batch, rng)
  recon_loss = jnp.mean(jnp.sum((obs_batch - recon) ** 2, axis=-1))
  kl_loss = -0.5 * jnp.mean(
      jnp.sum(1 + log_var - mean**2 - jnp.exp(log_var), axis=-1)
  )
  return recon_loss + kl_loss, {
      'vae_recon_loss': recon_loss,
      'vae_kl_loss': kl_loss,
  }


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
  vae_hidden_dims = (_VAE_HIDDEN_DIM.value, _VAE_HIDDEN_DIM.value)

  sac_config = sac_lib.SACConfig(
      actor_lr=_ACTOR_LR.value,
      critic_lr=_CRITIC_LR.value,
      alpha_lr=_ALPHA_LR.value,
      discount=_DISCOUNT.value,
      tau=_TAU.value,
      target_entropy=-action_dim / 2.0,
      hidden_dims=hidden_dims,
      reward_scaling=1.0,
  )

  vae = networks.VAE(vae_hidden_dims, _VAE_LATENT_DIM.value, obs_dim)
  rng, rng_vae_init = jax.random.split(rng)
  dummy_obs = jnp.zeros((1, obs_dim))
  vae_params = vae.init(rng_vae_init, dummy_obs, rng_vae_init)
  vae_tx = optax.adam(_VAE_LR.value)
  vae_opt_state = vae_tx.init(vae_params)

  buffer = rb.ReplayBuffer(obs_dim, action_dim, _REPLAY_BUFFER_SIZE.value)

  env_reset = jax.jit(jax.vmap(env.reset))  # pylint: disable=attribute-error
  env_step = jax.jit(jax.vmap(env.step))  # pylint: disable=attribute-error

  actor = networks.Actor(hidden_dims, action_dim)
  saved_policy_params = []
  total_steps = 0
  start_iteration = 0
  steps_per_iteration = _TOTAL_ENV_STEPS.value // _NUM_ITERATIONS.value

  if _CHECKPOINT_DIR.value:
    ckpt_path = f'{_CHECKPOINT_DIR.value}/checkpoint.npz'
    ckpt = checkpointing.load_full_checkpoint(ckpt_path)
    if ckpt is not None:
      vae_params = ckpt['vae_params']
      vae_opt_state = ckpt['vae_opt_state']
      buffer.load_state_dict(ckpt['buffer'])
      saved_policy_params = list(ckpt['saved_policy_params'])
      total_steps = int(ckpt['total_steps'])
      start_iteration = int(ckpt['iteration']) + 1
      logging.info(
          'Resumed from checkpoint at step %d, iteration %d',
          total_steps,
          start_iteration,
      )

  for iteration in range(start_iteration, _NUM_ITERATIONS.value):
    logging.info('SMM iteration %d/%d', iteration + 1, _NUM_ITERATIONS.value)

    rng, rng_sac_init = jax.random.split(rng)
    sac_state = sac_lib.create_sac_state(
        rng_sac_init, obs_dim, action_dim, sac_config
    )

    if buffer.size >= _MIN_REPLAY_SIZE.value:
      vae_loss = 0.0
      for _ in range(_VAE_TRAIN_STEPS.value):
        _, rng_vae_train = jax.random.split(rng)
        rng = rng_vae_train
        obs_indices = np.random.randint(0, buffer.size, _VAE_BATCH_SIZE.value)
        obs_batch = jnp.array(buffer.get_all_obs()[obs_indices])

        def loss_and_grad(params, ob=obs_batch, rk=rng_vae_train):
          return vae_loss_fn(params, vae, ob, rk)

        (vae_loss, _), grads = jax.value_and_grad(loss_and_grad, has_aux=True)(
            vae_params
        )
        updates, vae_opt_state = vae_tx.update(grads, vae_opt_state)
        vae_params = optax.apply_updates(vae_params, updates)

      if iteration % 2 == 0:
        logger.log_scalars(
            {'smm/vae_loss': float(vae_loss), 'smm/iteration': iteration},
            total_steps,
        )

    rng, rng_reset = jax.random.split(rng)
    rng_resets = jax.random.split(rng_reset, _NUM_ENVS.value)
    env_state = env_reset(rng_resets)
    episode_steps = jnp.zeros(_NUM_ENVS.value, dtype=jnp.int32)
    iter_steps = 0

    while iter_steps < steps_per_iteration:
      rng, rng_actions = jax.random.split(rng)
      rng_action_batch = jax.random.split(rng_actions, _NUM_ENVS.value)
      current_params = sac_state.actor_state.params
      obs_batch = env_state.obs

      def get_action(obs, rng_a, cp=current_params):  # pylint: disable=cell-var-from-loop
        mean, log_std = actor.apply(cp, obs[None])
        std = jnp.exp(log_std[0])
        eps = jax.random.normal(rng_a, mean[0].shape)
        x_t = mean[0] + std * eps
        return jnp.tanh(x_t)

      actions = jax.vmap(get_action)(obs_batch, rng_action_batch)
      next_env_state = env_step(env_state, actions)

      obs_np = np.array(env_state.obs)
      action_np = np.array(actions)
      next_obs_np = np.array(next_env_state.obs)
      done_np = np.array(next_env_state.done)

      if buffer.size >= _MIN_REPLAY_SIZE.value:
        rng, rng_density = jax.random.split(rng)
        next_obs_jnp = jnp.array(next_obs_np)
        log_q = vae.apply(
            vae_params, next_obs_jnp, rng_density, method=vae.log_density
        )
        intrinsic_reward = np.array(-log_q)
      else:
        intrinsic_reward = np.zeros(_NUM_ENVS.value)

      episode_steps = episode_steps + 1
      reset_mask = (episode_steps >= _EPISODE_LENGTH.value) | (done_np > 0.5)
      buffer.add(obs_np, action_np, intrinsic_reward, next_obs_np, done_np)

      if reset_mask.any():
        rng, rng_reset2 = jax.random.split(rng)
        reset_rngs = jax.random.split(rng_reset2, _NUM_ENVS.value)
        new_states = env_reset(reset_rngs)
        reset_indices = np.where(np.array(reset_mask))[0]
        env_state = jax.tree_util.tree_map(
            lambda new, old, ri=reset_indices: old.at[ri].set(new[ri]),  # pylint: disable=cell-var-from-loop
            new_states,
            next_env_state,
        )
        episode_steps = episode_steps.at[reset_indices].set(0)
      else:
        env_state = next_env_state

      iter_steps += _NUM_ENVS.value
      total_steps += _NUM_ENVS.value

      if buffer.size >= _MIN_REPLAY_SIZE.value:
        rng, rng_sample, rng_update = jax.random.split(rng, 3)
        batch = buffer.sample(rng_sample, _BATCH_SIZE.value)
        sac_state, train_metrics = sac_lib.sac_update(
            sac_state, batch, sac_config, rng_update
        )

        if total_steps % 1000 == 0:
          train_metrics['train/step'] = total_steps
          train_metrics['smm/iteration'] = iteration
          train_metrics['smm/replay_buffer_size'] = buffer.size
          train_metrics['smm/saved_policies'] = len(saved_policy_params)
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

          def eval_action(obs, _, cpe=current_params_eval):  # pylint: disable=cell-var-from-loop
            mean, _ = actor.apply(cpe, obs[None])
            return jnp.tanh(mean[0])

          eval_actions = jax.vmap(eval_action)(eval_states.obs, eval_rngs)
          eval_states = env_step(eval_states, eval_actions)
          eval_rewards = eval_rewards + eval_states.reward
          eval_goals = eval_goals + (eval_states.reward > 0.5).astype(
              jnp.float32
          )

        eval_metrics = {
            'eval/mean_reward': float(jnp.mean(eval_rewards)),
            'eval/goals_visited': float(jnp.sum(eval_goals > 0)),
        }
        logger.log_scalars(eval_metrics, total_steps)

    saved_policy_params.append(sac_state.actor_state.params)

    if _CHECKPOINT_DIR.value:
      ckpt_path = f'{_CHECKPOINT_DIR.value}/checkpoint.npz'
      checkpointing.save_full_checkpoint(
          {
              'vae_params': vae_params,
              'vae_opt_state': vae_opt_state,
              'buffer': buffer.state_dict(),
              'saved_policy_params': saved_policy_params,
              'total_steps': total_steps,
              'iteration': iteration,
          },
          ckpt_path,
      )

  logging.info(
      'SMM training complete. %d policies saved.', len(saved_policy_params)
  )

  num_saved = len(saved_policy_params)

  def final_policy_fn(obs_batch, rng_act, stochastic):
    rng_choice, rng_acts = jax.random.split(rng_act)
    pi_idx = int(jax.random.randint(rng_choice, (), 0, num_saved))
    pi_params = saved_policy_params[pi_idx]
    rng_acts_split = jax.random.split(rng_acts, obs_batch.shape[0])

    def _act(obs, rng_a):
      mean, log_std = actor.apply(pi_params, obs[None])
      if stochastic:
        std = jnp.exp(log_std[0])
        eps = jax.random.normal(rng_a, mean[0].shape)
        return jnp.tanh(mean[0] + std * eps)
      return jnp.tanh(mean[0])

    return jax.vmap(_act)(obs_batch, rng_acts_split)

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
      'agent': 'smm',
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
      'num_iterations': _NUM_ITERATIONS.value,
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
