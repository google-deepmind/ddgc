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

"""Shared neural network modules for RL agents."""

from typing import Sequence

import flax.linen as nn
import jax
import jax.numpy as jnp


class MLP(nn.Module):
  features: Sequence[int]
  activate_final: bool = False

  @nn.compact
  def __call__(self, x: jax.Array) -> jax.Array:
    for i, feat in enumerate(self.features):
      x = nn.Dense(feat)(x)
      if i < len(self.features) - 1 or self.activate_final:
        x = nn.tanh(x)
    return x


class Actor(nn.Module):
  """Gaussian actor network for SAC."""
  hidden_dims: Sequence[int]
  action_dim: int
  log_std_min: float = -5.0
  log_std_max: float = 2.0

  @nn.compact
  def __call__(self, obs: jax.Array) -> tuple[jax.Array, jax.Array]:
    x = MLP(self.hidden_dims, activate_final=True)(obs)
    mean = nn.Dense(self.action_dim)(x)
    log_std = nn.Dense(self.action_dim)(x)
    log_std = jnp.clip(log_std, self.log_std_min, self.log_std_max)
    return mean, log_std

  def sample(
      self, obs: jax.Array, rng: jax.Array
  ) -> tuple[jax.Array, jax.Array]:
    mean, log_std = self(obs)
    std = jnp.exp(log_std)
    eps = jax.random.normal(rng, mean.shape)
    x_t = mean + std * eps
    action = jnp.tanh(x_t)
    log_prob = (
        jax.scipy.stats.norm.logpdf(x_t, mean, std)
        - jnp.log(1 - action**2 + 1e-6)
    ).sum(axis=-1)
    return action, log_prob

  def deterministic_action(self, obs: jax.Array) -> jax.Array:
    mean, _ = self(obs)
    return jnp.tanh(mean)


class DoubleCritic(nn.Module):
  hidden_dims: Sequence[int]

  @nn.compact
  def __call__(
      self, obs: jax.Array, action: jax.Array
  ) -> tuple[jax.Array, jax.Array]:
    x = jnp.concatenate([obs, action], axis=-1)
    q1 = MLP((*self.hidden_dims, 1))(x)[..., 0]
    q2 = MLP((*self.hidden_dims, 1))(x)[..., 0]
    return q1, q2


class VAEEncoder(nn.Module):
  hidden_dims: Sequence[int]
  latent_dim: int

  @nn.compact
  def __call__(self, x: jax.Array) -> tuple[jax.Array, jax.Array]:
    for feat in self.hidden_dims:
      x = nn.relu(nn.Dense(feat)(x))
    mean = nn.Dense(self.latent_dim)(x)
    log_var = nn.Dense(self.latent_dim)(x)
    return mean, log_var


class VAEDecoder(nn.Module):
  hidden_dims: Sequence[int]
  obs_dim: int

  @nn.compact
  def __call__(self, z: jax.Array) -> jax.Array:
    x = z
    for feat in self.hidden_dims:
      x = nn.relu(nn.Dense(feat)(x))
    return nn.Dense(self.obs_dim)(x)


class VAE(nn.Module):
  """Variational Autoencoder for state density estimation (SMM)."""
  hidden_dims: Sequence[int]
  latent_dim: int
  obs_dim: int

  def setup(self):
    self.encoder = VAEEncoder(self.hidden_dims, self.latent_dim)
    self.decoder = VAEDecoder(self.hidden_dims[::-1], self.obs_dim)

  def __call__(
      self, x: jax.Array, rng: jax.Array
  ) -> tuple[jax.Array, jax.Array, jax.Array]:
    mean, log_var = self.encoder(x)
    std = jnp.exp(0.5 * log_var)
    eps = jax.random.normal(rng, mean.shape)
    z = mean + std * eps
    recon = self.decoder(z)
    return recon, mean, log_var

  def encode(self, x: jax.Array) -> jax.Array:
    mean, _ = self.encoder(x)
    return mean

  def decode(self, z: jax.Array) -> jax.Array:
    return self.decoder(z)

  def log_density(self, x: jax.Array, rng: jax.Array) -> jax.Array:
    recon, _, _ = self(x, rng)
    return -jnp.sum((x - recon) ** 2, axis=-1)


class RNDNetwork(nn.Module):
  hidden_dims: Sequence[int]
  output_dim: int

  @nn.compact
  def __call__(self, x: jax.Array) -> jax.Array:
    for feat in self.hidden_dims:
      x = nn.relu(nn.Dense(feat)(x))
    return nn.Dense(self.output_dim)(x)


class GFlowNetActor(nn.Module):
  """GFlowNet actor network with trajectory balance training."""
  hidden_dims: Sequence[int]
  action_dim: int
  log_std_min: float = -5.0
  log_std_max: float = 2.0

  @nn.compact
  def __call__(self, obs: jax.Array) -> tuple[jax.Array, jax.Array]:
    x = MLP(self.hidden_dims, activate_final=True)(obs)
    mean = nn.Dense(self.action_dim)(x)
    log_std = nn.Dense(self.action_dim)(x)
    log_std = jnp.clip(log_std, self.log_std_min, self.log_std_max)
    return mean, log_std

  def sample_with_log_prob(
      self, obs: jax.Array, rng: jax.Array
  ) -> tuple[jax.Array, jax.Array]:
    mean, log_std = self(obs)
    std = jnp.exp(log_std)
    eps = jax.random.normal(rng, mean.shape)
    x_t = mean + std * eps
    action = jnp.tanh(x_t)
    log_prob = (
        jax.scipy.stats.norm.logpdf(x_t, mean, std)
        - jnp.log(1 - action**2 + 1e-6)
    ).sum(axis=-1)
    return action, log_prob
