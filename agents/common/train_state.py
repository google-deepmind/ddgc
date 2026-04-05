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

"""Training state types for RL agents."""

from flax.training import train_state
import optax


class TrainState(train_state.TrainState):
  """Extended TrainState with target network parameters."""
  target_params: optax.Params


def soft_update(
    params: optax.Params, target_params: optax.Params, tau: float
) -> optax.Params:
  """Polyak soft update: target = tau * params + (1-tau) * target."""
  return optax.incremental_update(params, target_params, tau)
