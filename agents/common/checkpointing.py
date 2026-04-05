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

"""Checkpoint save/load utilities using orbax."""

import os
import pickle
from typing import Any

from absl import logging
import numpy as np
import orbax.checkpoint as ocp


def save_checkpoint(state: Any, path: str, step: int) -> None:
  """Save a pytree checkpoint using orbax."""
  try:
    options = ocp.CheckpointManagerOptions(max_to_keep=3)
    with ocp.CheckpointManager(path, options=options) as mgr:
      mgr.save(step, args=ocp.args.StandardSave(state))
      mgr.wait_until_finished()
    logging.info('Saved checkpoint at step %d to %s', step, path)
  except Exception as e:  # pylint: disable=broad-except
    logging.error('Failed to save checkpoint: %s', e)


def load_checkpoint(path: str, target: Any) -> tuple[Any, int]:
  """Load checkpoint from path. Returns (state, step) or (None, 0)."""
  try:
    if not os.path.exists(path):
      return None, 0
    options = ocp.CheckpointManagerOptions(read_only=True)
    with ocp.CheckpointManager(path, options=options) as mgr:
      step = mgr.latest_step()
      if step is None:
        return None, 0
      state = mgr.restore(step, args=ocp.args.StandardRestore(target))
    logging.info('Loaded checkpoint from step %d at %s', step, path)
    return state, step
  except Exception as e:  # pylint: disable=broad-except
    logging.warning('Could not load checkpoint from %s: %s', path, e)
    return None, 0


def save_numpy_checkpoint(data: dict[str, Any], path: str) -> None:
  """Save a dict of numpy arrays to a .npz file."""
  os.makedirs(os.path.dirname(path), exist_ok=True)
  np.savez(path, **data)


def load_numpy_checkpoint(path: str) -> dict[str, Any] | None:
  """Load a .npz checkpoint. Returns None if not found."""
  if not os.path.exists(path):
    return None
  return dict(np.load(path, allow_pickle=True))


def save_full_checkpoint(state: dict[str, Any], path: str) -> None:
  """Save full training state to a pickle file."""
  os.makedirs(os.path.dirname(path), exist_ok=True)
  with open(path, 'wb') as f:
    pickle.dump(state, f, protocol=4)
  logging.info('Saved full checkpoint to %s', path)


def load_full_checkpoint(path: str) -> dict[str, Any] | None:
  """Load full training state from a pickle file. Returns None if not found."""
  if not os.path.exists(path):
    return None
  try:
    with open(path, 'rb') as f:
      result = pickle.load(f)
    logging.info('Loaded full checkpoint from %s', path)
    return result
  except Exception as e:  # pylint: disable=broad-except
    logging.warning('Could not load full checkpoint from %s: %s', path, e)
    return None
