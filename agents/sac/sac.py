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

"""SAC (Soft Actor-Critic) with automatic entropy tuning.

Implements standard SAC for multi-goal non-goal-conditioned environments.
"""

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import optax

from ddgc.agents.common import networks
from ddgc.agents.common import train_state as ts


class SACConfig(NamedTuple):
  actor_lr: float = 3e-4
  critic_lr: float = 3e-4
  alpha_lr: float = 3e-4
  discount: float = 0.99
  tau: float = 0.005
  target_entropy: float = -1.0
  hidden_dims: tuple[int, ...] = (256, 256)
  reward_scaling: float = 1.0


class SACState(NamedTuple):
  actor_state: ts.TrainState
  critic_state: ts.TrainState
  log_alpha: jax.Array
  alpha_opt_state: optax.OptState
  step: int


def create_sac_state(
    rng: jax.Array,
    obs_dim: int,
    action_dim: int,
    config: SACConfig,
) -> SACState:
  """Initialize SAC training state."""
  _, rng_actor, rng_critic = jax.random.split(rng, 3)
  dummy_obs = jnp.zeros((1, obs_dim))
  dummy_action = jnp.zeros((1, action_dim))

  actor = networks.Actor(config.hidden_dims, action_dim)
  actor_params = actor.init(rng_actor, dummy_obs)
  actor_tx = optax.adam(config.actor_lr)
  actor_state = ts.TrainState.create(
      apply_fn=actor.apply,
      params=actor_params,
      tx=actor_tx,
      target_params=actor_params,
  )

  critic = networks.DoubleCritic(config.hidden_dims)
  critic_params = critic.init(rng_critic, dummy_obs, dummy_action)
  critic_tx = optax.adam(config.critic_lr)
  critic_state = ts.TrainState.create(
      apply_fn=critic.apply,
      params=critic_params,
      tx=critic_tx,
      target_params=critic_params,
  )

  log_alpha = jnp.zeros(())
  alpha_tx = optax.adam(config.alpha_lr)
  alpha_opt_state = alpha_tx.init(log_alpha)

  return SACState(
      actor_state=actor_state,
      critic_state=critic_state,
      log_alpha=log_alpha,
      alpha_opt_state=alpha_opt_state,
      step=0,
  )


@jax.jit
def sac_update(
    sac_state: SACState,
    batch: Any,
    config: SACConfig,
    rng: jax.Array,
) -> tuple[SACState, dict[str, jax.Array]]:
  """One SAC update step (critic, actor, alpha)."""
  obs = batch.obs
  action = batch.action
  reward = batch.reward * config.reward_scaling
  next_obs = batch.next_obs
  done = batch.done

  alpha = jnp.exp(sac_state.log_alpha)
  alpha_tx = optax.adam(config.alpha_lr)

  _, rng_next, rng_curr = jax.random.split(rng, 3)

  actor_apply = sac_state.actor_state.apply_fn
  critic_apply = sac_state.critic_state.apply_fn

  def critic_loss_fn(critic_params):
    next_action_sample, next_log_prob = jax.vmap(
        lambda o, k: actor_apply(
            sac_state.actor_state.params, o[None], k, method=networks.Actor.sample  # pylint: disable=attribute-error
        )
    )(next_obs, jax.random.split(rng_next, obs.shape[0]))
    next_action_sample = next_action_sample[:, 0]
    next_log_prob = next_log_prob[:, 0]

    tq1, tq2 = critic_apply(
        sac_state.critic_state.target_params, next_obs, next_action_sample
    )
    target_q = jnp.minimum(tq1, tq2) - alpha * next_log_prob
    target_q = reward + (1.0 - done) * config.discount * target_q
    target_q = jax.lax.stop_gradient(target_q)

    q1, q2 = critic_apply(critic_params, obs, action)
    loss = jnp.mean((q1 - target_q) ** 2 + (q2 - target_q) ** 2)
    return loss, {'critic_loss': loss, 'q1': jnp.mean(q1)}

  (_, critic_info), critic_grads = jax.value_and_grad(
      critic_loss_fn, has_aux=True
  )(sac_state.critic_state.params)
  new_critic_state = sac_state.critic_state.apply_gradients(grads=critic_grads)

  def actor_loss_fn(actor_params):
    curr_actions, log_probs = jax.vmap(
        lambda o, k: actor_apply(
            actor_params, o[None], k, method=networks.Actor.sample
        )
    )(obs, jax.random.split(rng_curr, obs.shape[0]))
    curr_actions = curr_actions[:, 0]
    log_probs = log_probs[:, 0]

    q1, q2 = critic_apply(new_critic_state.params, obs, curr_actions)
    min_q = jnp.minimum(q1, q2)
    loss = jnp.mean(alpha * log_probs - min_q)
    return loss, {'actor_loss': loss, 'entropy': -jnp.mean(log_probs)}

  (_, actor_info), actor_grads = jax.value_and_grad(
      actor_loss_fn, has_aux=True
  )(sac_state.actor_state.params)
  new_actor_state = sac_state.actor_state.apply_gradients(grads=actor_grads)

  def alpha_loss_fn(log_alpha):
    _, log_probs = jax.vmap(
        lambda o, k: actor_apply(
            new_actor_state.params, o[None], k, method=networks.Actor.sample
        )
    )(obs, jax.random.split(rng_curr, obs.shape[0]))
    log_probs = log_probs[:, 0]
    loss = jnp.mean(
        jnp.exp(log_alpha) * (-log_probs - config.target_entropy)
    )
    return loss

  alpha_loss, alpha_grads = jax.value_and_grad(alpha_loss_fn)(
      sac_state.log_alpha
  )
  alpha_updates, new_alpha_opt_state = alpha_tx.update(
      alpha_grads, sac_state.alpha_opt_state
  )
  new_log_alpha = optax.apply_updates(sac_state.log_alpha, alpha_updates)

  new_target_params = ts.soft_update(
      new_critic_state.params, new_critic_state.target_params, config.tau
  )
  new_critic_state = new_critic_state.replace(target_params=new_target_params)

  new_sac_state = SACState(
      actor_state=new_actor_state,
      critic_state=new_critic_state,
      log_alpha=new_log_alpha,
      alpha_opt_state=new_alpha_opt_state,
      step=sac_state.step + 1,
  )

  metrics = {
      **critic_info,
      **actor_info,
      'alpha': jnp.exp(new_log_alpha),
      'alpha_loss': alpha_loss,
  }
  return new_sac_state, metrics


def make_policy_fn(
    sac_state: SACState,
    hidden_dims: tuple[int, ...],
    action_dim: int,
    deterministic: bool = False,
):
  """Return a policy function (obs, rng) -> action."""
  actor = networks.Actor(hidden_dims, action_dim)

  def policy_fn_simple(obs, rng):
    mean, log_std = actor.apply(sac_state.actor_state.params, obs[None])
    if deterministic:
      return jnp.tanh(mean[0])
    std = jnp.exp(log_std[0])
    eps = jax.random.normal(rng, mean[0].shape)
    x_t = mean[0] + std * eps
    return jnp.tanh(x_t)

  return policy_fn_simple
