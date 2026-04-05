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

"""Shared utilities for multi-goal environments."""

from xml.etree import ElementTree

from etils import epath
import mujoco
import numpy as np


def sys_with_goal_spheres(sys, xml_asset_path, goal_positions, radius):
  """Returns a render-only brax System with goal spheres appended to geom arrays.

  Args:
    sys: The brax System to augment.
    xml_asset_path: Path relative to the brax package root, e.g.
      'envs/assets/ant.xml'.
    goal_positions: An (n, 3) array of [x, y, z] positions for each goal.
    radius: Sphere radius for the goal markers.

  Returns:
    A new brax System with goal sphere geoms appended.
  """
  nonzeroindex = lambda a: np.nonzero(a)[0][0] if a.any() else a.size

  path = epath.resource_path('brax') / xml_asset_path
  xml_str = path.read_text()
  root = ElementTree.fromstring(xml_str)
  worldbody = root.find('worldbody')
  for i, pos in enumerate(goal_positions):
    x, y, z = float(pos[0]), float(pos[1]), float(pos[2])
    geom = ElementTree.SubElement(worldbody, 'geom')
    geom.set('name', f'goal_{i}')
    geom.set('type', 'sphere')
    geom.set('size', str(radius))
    geom.set('pos', f'{x} {y} {z}')
    geom.set('rgba', '0 1 0 0.8')
    geom.set('contype', '0')
    geom.set('conaffinity', '0')
  new_mj = mujoco.MjModel.from_xml_string(
      ElementTree.tostring(root, encoding='unicode')
  )

  n = len(goal_positions)
  goal_bodyid = np.zeros(n, dtype=np.int32)
  goal_pos = np.array(goal_positions, dtype=np.float64)
  goal_quat = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (n, 1))
  goal_rgba = np.tile(np.array([0.0, 1.0, 0.0, 0.8]), (n, 1))
  goal_size = np.tile(np.array([radius, 0.0, 0.0]), (n, 1))
  goal_type = np.full(n, 2, dtype=np.int32)

  nz_idx = nonzeroindex(sys.geom_bodyid)

  return sys.tree_replace({
      'mj_model': new_mj,
      'geom_bodyid': np.concatenate([
          sys.geom_bodyid[0:nz_idx, ...],
          goal_bodyid,
          sys.geom_bodyid[nz_idx:, ...],
      ]),
      'geom_pos': np.concatenate(
          [sys.geom_pos[0:nz_idx, ...], goal_pos, sys.geom_pos[nz_idx:, ...]]
      ),
      'geom_quat': np.concatenate(
          [sys.geom_quat[0:nz_idx, ...], goal_quat, sys.geom_quat[nz_idx:, ...]]
      ),
      'geom_rgba': np.concatenate(
          [sys.geom_rgba[0:nz_idx, ...], goal_rgba, sys.geom_rgba[nz_idx:, ...]]
      ),
      'geom_size': np.concatenate(
          [sys.geom_size[0:nz_idx, ...], goal_size, sys.geom_size[nz_idx:, ...]]
      ),
      'geom_type': np.concatenate(
          [sys.geom_type[0:nz_idx, ...], goal_type, sys.geom_type[nz_idx:, ...]]
      ),
      'ngeom': n + sys.ngeom,
  })
