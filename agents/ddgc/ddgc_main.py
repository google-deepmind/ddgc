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

"""DDGC agent - main training loop.

Algorithm:
1. Exploration phase: RND-driven exploration to collect goal trajectories.
2. Iterative policy mixture construction:
   a. Collect trajectories from newest policy only (reuse previous).
   b. Incremental state visitation update: d[s] = (k-1)/(k+1)*d_prev +
   2/(k+1)*d_new.
   c. Build modified dataset: reward = 1-d(s) for goal transitions, 0 otherwise.
      Append all goal buffer transitions (not used for d computation).
   d. Run Fitted Actor-Critic on modified dataset -> new policy pi_k.
   e. Add pi_k to mixture with weight 2/(k+1), decay existing weights.
"""

from collections.abc import Sequence
import functools
from typing import Any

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
from ddgc.jaxmgrl import utils as env_utils

_ENV_NAME = flags.DEFINE_string('env_name', 'ant', 'Environment name.')
_SEED = flags.DEFINE_integer('seed', 0, 'Random seed.')
_TOTAL_ENV_STEPS = flags.DEFINE_integer(
    'total_env_steps', 5_000_000, 'Total env steps.'
)
_NUM_ENVS = flags.DEFINE_integer('num_envs', 64, 'Number of parallel envs.')
_EPISODE_LENGTH = flags.DEFINE_integer('episode_length', 500, 'Episode length.')
_HIDDEN_DIM = flags.DEFINE_integer('hidden_dim', 256, 'Hidden layer size.')
_NUM_LAYERS = flags.DEFINE_integer('num_layers', 2, 'Number of hidden layers.')
_DISCOUNT = flags.DEFINE_float('discount', 0.99, 'Discount factor.')
_ACTOR_LR = flags.DEFINE_float('actor_lr', 3e-4, 'Actor learning rate for FAC.')
_CRITIC_LR = flags.DEFINE_float(
    'critic_lr', 3e-4, 'Critic learning rate for FAC.'
)
_NUM_POLICIES = flags.DEFINE_integer(
    'num_policies', 5, 'Number of policies in mixture.'
)
_FITTED_AC_ITERS = flags.DEFINE_integer(
    'fitted_ac_iters', 50, 'FAC iterations.'
)
_FITTED_AC_BATCH = flags.DEFINE_integer(
    'fitted_ac_batch', 512, 'FAC batch size.'
)
_GOAL_BUFFER_SIZE = flags.DEFINE_integer(
    'goal_buffer_size', 5000, 'Goal buffer max trajectories.'
)
_RND_LR = flags.DEFINE_float('rnd_lr', 1e-3, 'RND learning rate.')
_RND_HIDDEN_DIM = flags.DEFINE_integer('rnd_hidden_dim', 256, 'RND hidden dim.')
_RND_OUTPUT_DIM = flags.DEFINE_integer('rnd_output_dim', 64, 'RND output dim.')
_EXPLORATION_FRACTION = flags.DEFINE_float(
    'exploration_fraction', 0.2, 'Fraction of steps for RND exploration.'
)
_EVAL_EVERY = flags.DEFINE_integer('eval_every', 10_000, 'Eval frequency.')
_EVAL_EPISODES = flags.DEFINE_integer(
    'eval_episodes', 10, 'Number of eval episodes.'
)
_CHECKPOINT_DIR = flags.DEFINE_string(
    'checkpoint_dir', '', 'Checkpoint directory.'
)
_FINAL_EVAL_EPISODES = flags.DEFINE_integer(
    'final_eval_episodes', 1000, 'Episodes for final eval.'
)


class RNDState:
  """Random Network Distillation state."""

  def __init__(self, target_params: Any, predictor_params: Any, opt_state: Any):
    self.target_params = target_params
    self.predictor_params = predictor_params
    self.opt_state = opt_state


def create_rnd_state(rng, obs_dim, hidden_dim, output_dim, lr):
  rng1, rng2 = jax.random.split(rng)
  rnd_net = networks.RNDNetwork((hidden_dim, hidden_dim), output_dim)
  dummy = jnp.zeros((1, obs_dim))
  target_params = rnd_net.init(rng1, dummy)
  predictor_params = rnd_net.init(rng2, dummy)
  tx = optax.adam(lr)
  opt_state = tx.init(predictor_params)
  return RNDState(target_params, predictor_params, opt_state), rnd_net, tx


@functools.partial(jax.jit, static_argnames=('rnd_net', 'tx'))
def rnd_bonus_and_update(
    target_params, predictor_params, opt_state, obs_batch, rnd_net, tx
):
  """Compute RND bonus and update predictor."""

  def loss_fn(pred_params):
    target_out = rnd_net.apply(target_params, obs_batch)
    pred_out = rnd_net.apply(pred_params, obs_batch)
    bonus = jnp.mean((target_out - pred_out) ** 2, axis=-1)
    loss = jnp.mean(bonus)
    return loss, bonus

  (loss, bonus), grads = jax.value_and_grad(loss_fn, has_aux=True)(
      predictor_params
  )
  updates, new_opt_state = tx.update(grads, opt_state)
  new_predictor_params = optax.apply_updates(predictor_params, updates)
  return new_predictor_params, new_opt_state, bonus, loss


def compute_discounted_visitation(trajectories, gamma, goal_key_fn):
  """Compute discounted state visitation frequency for goal states.

  Args:
    trajectories: list of lists of (obs, action, reward, next_obs, done).
    gamma: discount factor.
    goal_key_fn: function mapping next_obs -> hashable key (or None if not
      goal).

  Returns:
    dict mapping goal_key -> discounted visitation frequency.
  """
  counts = {}
  total_weight = 0.0
  for traj in trajectories:
    for t, (_, _, reward_t, next_obs_t, _) in enumerate(traj):
      if reward_t > 0.5:
        key = goal_key_fn(next_obs_t)
        weight = gamma**t
        counts[key] = counts.get(key, 0.0) + weight
        total_weight += weight
  if total_weight > 0:
    return {k: v / total_weight for k, v in counts.items()}
  return {}


def incremental_visitation_update(d_prev, d_new, k):
  """Incremental update: d[s] = (k-1)/(k+1)*d_prev + 2/(k+1)*d_new."""
  alpha = (k - 1) / (k + 1)
  beta = 2 / (k + 1)
  d_merged = {}
  all_keys = set(d_prev.keys()) | set(d_new.keys())
  for key in all_keys:
    d_merged[key] = alpha * d_prev.get(key, 0.0) + beta * d_new.get(key, 0.0)
  return d_merged


def build_modified_dataset(
    trajectories, d, goal_key_fn, goal_buffer_transitions
):
  """Build modified dataset for FAC.

  Args:
    trajectories: List of trajectories (each a list of tuples).
    d: Dict mapping goal key -> visitation frequency.
    goal_key_fn: Maps next_obs -> hashable goal key.
    goal_buffer_transitions: Additional transitions from goal buffer.

  Returns:
    Tuple of (obs, action, reward, next_obs, done) numpy arrays.
  """
  obs_list, action_list, reward_list, next_obs_list, done_list = (
      [],
      [],
      [],
      [],
      [],
  )

  for traj in trajectories:
    for obs, action, reward, next_obs, done in traj:
      if reward > 0.5:
        key = goal_key_fn(next_obs)
        mod_reward = 1.0 - d.get(key, 0.0)
      else:
        mod_reward = 0.0
      obs_list.append(obs)
      action_list.append(action)
      reward_list.append(mod_reward)
      next_obs_list.append(next_obs)
      done_list.append(done)

  for obs, action, reward, next_obs, done in goal_buffer_transitions:
    obs_list.append(obs)
    action_list.append(action)
    reward_list.append(float(reward))
    next_obs_list.append(next_obs)
    done_list.append(done)

  return (
      np.array(obs_list, dtype=np.float32),
      np.array(action_list, dtype=np.float32),
      np.array(reward_list, dtype=np.float32),
      np.array(next_obs_list, dtype=np.float32),
      np.array(done_list, dtype=np.float32),
  )


def run_fitted_ac(
    obs,
    action,
    reward,
    next_obs,
    done,
    obs_dim,
    action_dim,
    hidden_dims,
    actor_lr,
    critic_lr,
    discount,
    n_fqi_iters,
    batch_size,
    rng,
):
  """Fitted Actor-Critic (offline RL).

  Args:
    obs: Observations array of shape (N, obs_dim).
    action: Actions array of shape (N, action_dim).
    reward: Rewards array of shape (N,).
    next_obs: Next observations array of shape (N, obs_dim).
    done: Done flags array of shape (N,).
    obs_dim: Observation dimension.
    action_dim: Action dimension.
    hidden_dims: Hidden layer sizes for actor/critic.
    actor_lr: Actor learning rate.
    critic_lr: Critic learning rate.
    discount: Discount factor.
    n_fqi_iters: Number of FQI iterations.
    batch_size: Minibatch size.
    rng: JAX random key.

  Returns:
    Tuple of (actor_params, critic_params, actor_loss, critic_loss).
  """
  actor_net = networks.Actor(hidden_dims, action_dim)
  critic_net = networks.DoubleCritic(hidden_dims)

  rng, rng_a, rng_c = jax.random.split(rng, 3)
  dummy_obs = jnp.zeros((1, obs_dim))
  dummy_action = jnp.zeros((1, action_dim))
  actor_params = actor_net.init(rng_a, dummy_obs)
  critic_params = critic_net.init(rng_c, dummy_obs, dummy_action)
  prev_critic_params = critic_params  # pylint: disable=unused-variable

  actor_tx = optax.adam(actor_lr)
  critic_tx = optax.adam(critic_lr)
  actor_opt = actor_tx.init(actor_params)
  critic_opt = critic_tx.init(critic_params)

  n = len(obs)
  a_loss, c_loss = jnp.nan, jnp.nan

  for _ in range(n_fqi_iters):
    idxs = np.random.randint(0, n, batch_size)
    obs_b = jnp.array(obs[idxs])
    action_b = jnp.array(action[idxs])
    reward_b = jnp.array(reward[idxs])
    next_obs_b = jnp.array(next_obs[idxs])
    done_b = jnp.array(done[idxs])

    rng, _ = jax.random.split(rng)

    def critic_loss_fn(
        c_params,
        obs_b=obs_b,
        next_obs_b=next_obs_b,
        reward_b=reward_b,
        done_b=done_b,
        action_b=action_b,
    ):
      next_mean, _ = actor_net.apply(actor_params, next_obs_b)
      next_action = jnp.tanh(next_mean)
      tq1, tq2 = critic_net.apply(prev_critic_params, next_obs_b, next_action)
      target_q = reward_b + (1.0 - done_b) * discount * jnp.minimum(tq1, tq2)
      target_q = jax.lax.stop_gradient(target_q)
      q1, q2 = critic_net.apply(c_params, obs_b, action_b)
      return jnp.mean((q1 - target_q) ** 2 + (q2 - target_q) ** 2)

    c_loss, c_grads = jax.value_and_grad(critic_loss_fn)(critic_params)
    c_updates, critic_opt = critic_tx.update(c_grads, critic_opt)
    critic_params = optax.apply_updates(critic_params, c_updates)
    prev_critic_params = critic_params  # pylint: disable=unused-variable

    def actor_loss_fn(a_params, obs_b=obs_b):
      mean, _ = actor_net.apply(a_params, obs_b)
      curr_action = jnp.tanh(mean)
      q1, q2 = critic_net.apply(critic_params, obs_b, curr_action)
      return -jnp.mean(jnp.minimum(q1, q2))

    a_loss, a_grads = jax.value_and_grad(actor_loss_fn)(actor_params)
    a_updates, actor_opt = actor_tx.update(a_grads, actor_opt)
    actor_params = optax.apply_updates(actor_params, a_updates)

  return actor_params, critic_params, float(a_loss), float(c_loss)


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

  num_exploration_steps = int(
      _TOTAL_ENV_STEPS.value * _EXPLORATION_FRACTION.value
  )
  num_policy_steps = _TOTAL_ENV_STEPS.value - num_exploration_steps
  trajectories_per_iter = max(
      1, num_policy_steps // (_NUM_POLICIES.value * _EPISODE_LENGTH.value)
  )

  env_reset = jax.jit(jax.vmap(env.reset))  # pylint: disable=attribute-error
  env_step = jax.jit(jax.vmap(env.step))  # pylint: disable=attribute-error

  rng, rng_rnd = jax.random.split(rng)
  rnd_state, rnd_net, rnd_tx = create_rnd_state(
      rng_rnd,
      obs_dim,
      _RND_HIDDEN_DIM.value,
      _RND_OUTPUT_DIM.value,
      _RND_LR.value,
  )

  goal_buffer = []
  total_steps = 0
  exploration_goals_visited = 0

  policy_mixture_params = []
  policy_mixture_weights = []
  d_visitation = {}
  stored_trajectories_by_policy = []
  start_iteration = 0
  skip_exploration = False

  if _CHECKPOINT_DIR.value:
    ckpt_path = f'{_CHECKPOINT_DIR.value}/checkpoint.npz'
    ckpt = checkpointing.load_full_checkpoint(ckpt_path)
    if ckpt is not None:
      rnd_state.target_params = ckpt['rnd_target_params']
      rnd_state.predictor_params = ckpt['rnd_predictor_params']
      rnd_state.opt_state = ckpt['rnd_opt_state']
      goal_buffer = list(ckpt['goal_buffer'])
      d_visitation = ckpt['d_visitation']
      policy_mixture_params = list(ckpt['policy_mixture_params'])
      policy_mixture_weights = list(ckpt['policy_mixture_weights'])
      stored_trajectories_by_policy = list(
          ckpt['stored_trajectories_by_policy']
      )
      total_steps = int(ckpt['total_steps'])
      start_iteration = int(ckpt['iteration']) + 1
      skip_exploration = True
      logging.info(
          'Resumed from checkpoint at step %d, iteration %d',
          total_steps,
          start_iteration,
      )

  if not skip_exploration:
    logging.info(
        'DDGC: Starting RND exploration phase (%d steps)', num_exploration_steps
    )
    rng, rng_reset = jax.random.split(rng)
    rng_resets = jax.random.split(rng_reset, _NUM_ENVS.value)
    env_state = env_reset(rng_resets)
    episode_steps = jnp.zeros(_NUM_ENVS.value, dtype=jnp.int32)
    episode_trajectories = [[] for _ in range(_NUM_ENVS.value)]
    episode_has_goal = [False] * _NUM_ENVS.value

    while total_steps < num_exploration_steps:
      _, _ = jax.random.split(rng)
      obs_np = np.array(env_state.obs)

      actions_np = np.random.uniform(
          -1, 1, (obs_np.shape[0], action_dim)
      ).astype(np.float32)
      actions = jnp.array(actions_np)
      next_env_state = env_step(env_state, actions)

      next_obs_np = np.array(next_env_state.obs)
      reward_np = np.array(next_env_state.reward)
      done_np = np.array(next_env_state.done)

      rnd_state.predictor_params, rnd_state.opt_state, _, rnd_loss = (
          rnd_bonus_and_update(
              rnd_state.target_params,
              rnd_state.predictor_params,
              rnd_state.opt_state,
              jnp.array(obs_np),
              rnd_net,
              rnd_tx,
          )
      )

      for i in range(_NUM_ENVS.value):
        episode_trajectories[i].append(
            (obs_np[i], actions_np[i], reward_np[i], next_obs_np[i], done_np[i])
        )
        if reward_np[i] > 0.5:
          episode_has_goal[i] = True

      episode_steps = episode_steps + 1
      reset_mask = (episode_steps >= _EPISODE_LENGTH.value) | (done_np > 0.5)

      for i in range(_NUM_ENVS.value):
        if reset_mask[i]:
          if episode_has_goal[i]:
            goal_buffer.append(episode_trajectories[i].copy())
            exploration_goals_visited += 1
            if len(goal_buffer) > _GOAL_BUFFER_SIZE.value:
              goal_buffer.pop(0)
          episode_trajectories[i] = []
          episode_has_goal[i] = False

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

      total_steps += _NUM_ENVS.value

      if total_steps % 10_000 == 0:
        logger.log_scalars(
            {
                'ddgc/exploration_goals_visited': exploration_goals_visited,
                'ddgc/rnd_loss': float(jnp.mean(rnd_loss)),
                'train/step': total_steps,
            },
            total_steps,
        )

    logging.info(
        'DDGC: Exploration done. Goals visited: %d. Goal buffer size: %d',
        exploration_goals_visited,
        len(goal_buffer),
    )

  goal_buffer_transitions = []
  for traj in goal_buffer:
    goal_buffer_transitions.extend(traj)

  def goal_key_fn(next_obs):
    return tuple(np.round(next_obs[:2], 1).tolist())

  actor_net = networks.Actor(hidden_dims, action_dim)

  for k in range(start_iteration + 1, _NUM_POLICIES.value + 1):
    logging.info('DDGC: Policy mixture iteration %d/%d', k, _NUM_POLICIES.value)

    if k == 1:
      new_policy_trajectories = []
      rng, rng_reset3 = jax.random.split(rng)
      rng_resets3 = jax.random.split(rng_reset3, _NUM_ENVS.value)
      env_state = env_reset(rng_resets3)
      episode_steps = jnp.zeros(_NUM_ENVS.value, dtype=jnp.int32)
      episode_traj = [[] for _ in range(_NUM_ENVS.value)]
      episode_has_goal_iter = [False] * _NUM_ENVS.value
      steps_collected = 0
      target_steps = trajectories_per_iter * _EPISODE_LENGTH.value

      while steps_collected < target_steps:
        obs_np = np.array(env_state.obs)
        actions_np = np.random.uniform(
            -1, 1, (obs_np.shape[0], action_dim)
        ).astype(np.float32)
        actions = jnp.array(actions_np)
        next_env_state = env_step(env_state, actions)
        next_obs_np = np.array(next_env_state.obs)
        reward_np = np.array(next_env_state.reward)
        done_np = np.array(next_env_state.done)

        for i in range(_NUM_ENVS.value):
          episode_traj[i].append((
              obs_np[i],
              actions_np[i],
              reward_np[i],
              next_obs_np[i],
              done_np[i],
          ))
          if reward_np[i] > 0.5:
            episode_has_goal_iter[i] = True

        episode_steps = episode_steps + 1
        reset_mask = (episode_steps >= _EPISODE_LENGTH.value) | (done_np > 0.5)

        for i in range(_NUM_ENVS.value):
          if reset_mask[i]:
            new_policy_trajectories.append(episode_traj[i].copy())
            if episode_has_goal_iter[i]:
              goal_buffer.append(episode_traj[i].copy())
              if len(goal_buffer) > _GOAL_BUFFER_SIZE.value:
                goal_buffer.pop(0)
            episode_traj[i] = []
            episode_has_goal_iter[i] = False

        if reset_mask.any():
          rng, rng_reset4 = jax.random.split(rng)
          reset_rngs4 = jax.random.split(rng_reset4, _NUM_ENVS.value)
          new_states = env_reset(reset_rngs4)
          reset_indices = np.where(np.array(reset_mask))[0]
          env_state = jax.tree_util.tree_map(
              lambda new, old, ri=reset_indices: old.at[ri].set(new[ri]),  # pylint: disable=cell-var-from-loop
              new_states,
              next_env_state,
          )
          episode_steps = episode_steps.at[reset_indices].set(0)
        else:
          env_state = next_env_state

        steps_collected += _NUM_ENVS.value
        total_steps += _NUM_ENVS.value

        if total_steps % 10_000 == 0:
          logger.log_scalars(
              {'train/step': total_steps, 'ddgc/iteration': k},
              total_steps,
          )

      stored_trajectories_by_policy.append(new_policy_trajectories)
      all_trajectories = new_policy_trajectories

    else:
      prev_policy_params = policy_mixture_params[-1]

      new_policy_trajectories = []
      rng, rng_reset5 = jax.random.split(rng)
      rng_resets5 = jax.random.split(rng_reset5, _NUM_ENVS.value)
      env_state = env_reset(rng_resets5)
      episode_steps = jnp.zeros(_NUM_ENVS.value, dtype=jnp.int32)
      episode_traj = [[] for _ in range(_NUM_ENVS.value)]
      episode_has_goal_iter = [False] * _NUM_ENVS.value
      steps_collected = 0
      target_steps = trajectories_per_iter * _EPISODE_LENGTH.value

      while steps_collected < target_steps:
        obs_np = np.array(env_state.obs)
        obs_jnp = jnp.array(obs_np)

        def get_action_prev(obs, rng_a, pp=prev_policy_params):  # pylint: disable=cell-var-from-loop
          mean, log_std = actor_net.apply(pp, obs[None])
          std = jnp.exp(log_std[0])
          eps = jax.random.normal(rng_a, mean[0].shape)
          return jnp.tanh(mean[0] + std * eps)

        rng, rng_act = jax.random.split(rng)
        rng_acts = jax.random.split(rng_act, _NUM_ENVS.value)
        actions = jax.vmap(get_action_prev)(obs_jnp, rng_acts)
        actions_np = np.array(actions)
        next_env_state = env_step(env_state, actions)
        next_obs_np = np.array(next_env_state.obs)
        reward_np = np.array(next_env_state.reward)
        done_np = np.array(next_env_state.done)

        for i in range(_NUM_ENVS.value):
          episode_traj[i].append((
              obs_np[i],
              actions_np[i],
              reward_np[i],
              next_obs_np[i],
              done_np[i],
          ))
          if reward_np[i] > 0.5:
            episode_has_goal_iter[i] = True

        episode_steps = episode_steps + 1
        reset_mask = (episode_steps >= _EPISODE_LENGTH.value) | (done_np > 0.5)

        for i in range(_NUM_ENVS.value):
          if reset_mask[i]:
            new_policy_trajectories.append(episode_traj[i].copy())
            if episode_has_goal_iter[i]:
              goal_buffer.append(episode_traj[i].copy())
              if len(goal_buffer) > _GOAL_BUFFER_SIZE.value:
                goal_buffer.pop(0)
            episode_traj[i] = []
            episode_has_goal_iter[i] = False

        if reset_mask.any():
          rng, rng_reset6 = jax.random.split(rng)
          reset_rngs6 = jax.random.split(rng_reset6, _NUM_ENVS.value)
          new_states = env_reset(reset_rngs6)
          reset_indices = np.where(np.array(reset_mask))[0]
          env_state = jax.tree_util.tree_map(
              lambda new, old, ri=reset_indices: old.at[ri].set(new[ri]),  # pylint: disable=cell-var-from-loop
              new_states,
              next_env_state,
          )
          episode_steps = episode_steps.at[reset_indices].set(0)
        else:
          env_state = next_env_state

        steps_collected += _NUM_ENVS.value
        total_steps += _NUM_ENVS.value

        if total_steps % 10_000 == 0:
          logger.log_scalars(
              {'train/step': total_steps, 'ddgc/iteration': k},
              total_steps,
          )

      stored_trajectories_by_policy.append(new_policy_trajectories)

      all_trajectories = []
      for pi_trajs in stored_trajectories_by_policy:
        all_trajectories.extend(pi_trajs)

    d_new = compute_discounted_visitation(
        new_policy_trajectories, _DISCOUNT.value, goal_key_fn
    )
    d_visitation = incremental_visitation_update(d_visitation, d_new, k)

    goal_buffer_transitions = []
    for traj in goal_buffer:
      goal_buffer_transitions.extend(traj)

    obs_arr, action_arr, reward_arr, next_obs_arr, done_arr = (
        build_modified_dataset(
            all_trajectories, d_visitation, goal_key_fn, goal_buffer_transitions
        )
    )

    a_loss, c_loss = float('nan'), float('nan')
    if len(obs_arr) < 10:
      logging.warning('DDGC: Not enough data for FAC at iteration %d', k)
      rng, rng_actor_init = jax.random.split(rng)
      dummy_obs = jnp.zeros((1, obs_dim))
      actor_net_tmp = networks.Actor(hidden_dims, action_dim)
      new_actor_params = actor_net_tmp.init(rng_actor_init, dummy_obs)
    else:
      rng, rng_fac = jax.random.split(rng)
      new_actor_params, _, a_loss, c_loss = run_fitted_ac(
          obs_arr,
          action_arr,
          reward_arr,
          next_obs_arr,
          done_arr,
          obs_dim,
          action_dim,
          hidden_dims,
          _ACTOR_LR.value,
          _CRITIC_LR.value,
          _DISCOUNT.value,
          _FITTED_AC_ITERS.value,
          _FITTED_AC_BATCH.value,
          rng_fac,
      )

    policy_mixture_params.append(new_actor_params)
    new_weight = 2.0 / (k + 1)
    decay = (k - 1) / (k + 1)
    policy_mixture_weights = [w * decay for w in policy_mixture_weights]
    policy_mixture_weights.append(new_weight)

    mixture_entropy = -sum(
        w * np.log(w + 1e-8) for w in policy_mixture_weights if w > 0
    )
    logger.log_scalars(
        {
            'ddgc/iteration': k,
            'ddgc/num_policies': len(policy_mixture_params),
            'ddgc/mixture_entropy': mixture_entropy,
            'ddgc/goal_buffer_size': len(goal_buffer),
            'ddgc/fac_dataset_size': len(goal_buffer_transitions),
            'train/step': total_steps,
        },
        total_steps,
    )
    if len(obs_arr) >= 10:
      logger.log_scalars(
          {'actor_loss': a_loss, 'critic_loss': c_loss},
          total_steps,
      )

    if total_steps % _EVAL_EVERY.value == 0:
      rng, rng_eval = jax.random.split(rng)
      eval_rng_resets = jax.random.split(rng_eval, _EVAL_EPISODES.value)
      eval_states = env_reset(eval_rng_resets)
      eval_rewards = jnp.zeros(_EVAL_EPISODES.value)
      eval_goals = jnp.zeros(_EVAL_EPISODES.value)

      eval_policy_idx = np.random.choice(
          len(policy_mixture_params),
          size=_EVAL_EPISODES.value,
          p=np.array(policy_mixture_weights) / sum(policy_mixture_weights),
      )

      for _ in range(_EPISODE_LENGTH.value):
        rng, rng_eval_a = jax.random.split(rng)
        _ = jax.random.split(rng_eval_a, _EVAL_EPISODES.value)

        eval_actions = []
        for ep_i in range(_EVAL_EPISODES.value):
          pi_params = policy_mixture_params[eval_policy_idx[ep_i]]
          mean, _ = actor_net.apply(pi_params, eval_states.obs[ep_i : ep_i + 1])
          eval_actions.append(jnp.tanh(mean[0]))
        eval_actions = jnp.stack(eval_actions)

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
              'rnd_target_params': rnd_state.target_params,
              'rnd_predictor_params': rnd_state.predictor_params,
              'rnd_opt_state': rnd_state.opt_state,
              'goal_buffer': goal_buffer,
              'd_visitation': d_visitation,
              'policy_mixture_params': policy_mixture_params,
              'policy_mixture_weights': policy_mixture_weights,
              'stored_trajectories_by_policy': stored_trajectories_by_policy,
              'total_steps': total_steps,
              'iteration': k,
          },
          ckpt_path,
      )

  logging.info(
      'DDGC training complete. %d policies in mixture.',
      len(policy_mixture_params),
  )

  weights_arr = np.array(policy_mixture_weights)
  weights_arr = weights_arr / weights_arr.sum()

  def final_policy_fn(obs_batch, rng_act, stochastic):
    rng_choice, rng_acts = jax.random.split(rng_act)
    pi_idx = int(
        jax.random.choice(
            rng_choice,
            len(policy_mixture_params),
            p=jnp.array(weights_arr),
        )
    )
    pi_params = policy_mixture_params[pi_idx]
    rng_acts_split = jax.random.split(rng_acts, obs_batch.shape[0])

    def _act(obs, rng_a):
      mean, log_std = actor_net.apply(pi_params, obs[None])
      if stochastic:
        std = jnp.exp(log_std[0])
        eps = jax.random.normal(rng_a, mean[0].shape)
        return jnp.tanh(mean[0] + std * eps)
      return jnp.tanh(mean[0])

    return jax.vmap(_act)(obs_batch, rng_acts_split)

  def goal_key_fn(obs):  # pylint: disable=function-redefined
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
      'agent': 'ddgc',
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
      'num_policies': _NUM_POLICIES.value,
      'exploration_fraction': _EXPLORATION_FRACTION.value,
      'fitted_ac_iters': _FITTED_AC_ITERS.value,
      'rnd_lr': _RND_LR.value,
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
