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

"""Environment creation function."""

import jax

from ddgc.jaxmgrl.envs import ant
from ddgc.jaxmgrl.envs import half_cheetah
from ddgc.jaxmgrl.envs import pusher
from ddgc.jaxmgrl.envs import reacher


Reacher = reacher.Reacher
Pusher = pusher.Pusher
Halfcheetah = half_cheetah.Halfcheetah
Ant = ant.Ant

# List of environments supported by the JAX environment.
legal_envs = (
    "ant",
    "reacher",
    "cheetah",
    "pusher",
)


def create_env(
    env_name: str, rng: jax.Array, backend: str | None = None
) -> object:
  """This function creates and returns an appropriate environment object based on the specified environment name and backend.

  Args:
      env_name (str): Name of the environment.
      rng (jax.Array): Random number generator.
      backend (str): Backend to be used for the environment.

  Returns:
      object: The instantiated environment object.

  Raises:
      ValueError: If the specified environment name is unknown.
  """
  if env_name == "reacher":
    env = Reacher(rng, backend=backend or "generalized")
  elif env_name == "ant":
    env = Ant(rng, backend=backend or "spring")
  elif env_name == "cheetah":
    env = Halfcheetah(rng)
  elif env_name == "pusher":
    env = Pusher(rng, backend=backend or "generalized", kind="easy")
  else:
    raise ValueError(f"Unknown environment: {env_name}")
  return env
