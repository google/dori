# Copyright 2026 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Flags for the conflict resolver agent."""

import dataclasses
import os
from typing import Any

from absl import flags
from absl import logging

import constants as dori_constants
from utils import conflict as conflict_utils
from playbook import playbook

RESOLVER_ENABLE = flags.DEFINE_bool(
    'resolver_enable',
    False,
    'Whether to enable the conflict resolver agent.',
)
RESOLVER_CONFLICT_PATH = flags.DEFINE_list(
    'resolver_conflict_path',
    None,
    'List of files or directories containing the merge conflicts.',
)
RESOLVER_RECURSIVE = flags.DEFINE_bool(
    'resolver_recursive',
    False,
    'Whether to search the directory recursively while resolving conflicts.',
)
RESOLVER_ROOT_DIR = flags.DEFINE_string(
    'resolver_root_dir',
    None,
    'Path to root directory to limit conflict resolver file system search.',
)
RESOLVER_EXTRA_INSTRUCTIONS = flags.DEFINE_string(
    'resolver_extra_instructions',
    None,
    'Extra instructions to pass to the conflict resolver agent.',
)
RESOLVER_ENABLE_PLAYBOOK = flags.DEFINE_bool(
    'resolver_enable_playbook',
    False,
    'Whether to discover and stack playbooks.',
)
RESOLVER_INTERACTIVE_PLAYBOOK_REVIEW = flags.DEFINE_bool(
    'resolver_interactive_playbook_review',
    True,
    'Whether to interactively prompt the user to review matched playbooks '
    'before running.',
)
RESOLVER_MAX_PLAYBOOK_SIZE_KB = flags.DEFINE_integer(
    'resolver_max_playbook_size_kb',
    playbook.DEFAULT_MAX_PLAYBOOK_SIZE_KB,
    'Maximum allowed playbook file size in KB (~2,500 tokens / ~350 lines'
    f' at {playbook.DEFAULT_MAX_PLAYBOOK_SIZE_KB}KB default).',
    lower_bound=1,
)
RESOLVER_AGENT_LOG_PATH = flags.DEFINE_string(
    'resolver_agent_log_path',
    None,
    'File path to save machine-readable structured log items.',
)
RESOLVER_MAX_RETRIES = flags.DEFINE_integer(
    'resolver_max_retries',
    dori_constants.DEFAULT_RESOLVER_MAX_RETRIES,
    'Maximum number of retry attempts for conflict resolution (hard limit of'
    f' {dori_constants.MAX_ALLOWED_RESOLVER_RETRIES}).',
    lower_bound=1,
    upper_bound=dori_constants.MAX_ALLOWED_RESOLVER_RETRIES,
)


flags.register_validator(
    flag_name='resolver_conflict_path',
    checker=lambda value: value is None
    or all(os.path.exists(p) for p in value),
    message=(
        '--resolver_conflict_path must contain valid file or directory paths.'
    ),
)

flags.register_validator(
    flag_name='resolver_root_dir',
    checker=lambda value: value is None or os.path.isdir(value),
    message='--resolver_root_dir must be a valid directory path if provided.',
)


@flags.multi_flags_validator(
    flag_names=[
        'resolver_enable',
        'resolver_conflict_path',
    ],
    message=(
        '--resolver_conflict_path is required when '
        '--resolver_enable is enabled.'
    ),
)
def _check_conflict_resolver_required_flags(flags_dict: dict[str, Any]) -> bool:
  """Validates that required flags for the conflict resolver are present."""
  if not flags_dict['resolver_enable']:
    return True
  return flags_dict['resolver_conflict_path'] is not None


@dataclasses.dataclass(frozen=True)
class ConflictResolverParams:
  """Parameters for the Dori merge conflict resolver agent.

  Attributes:
    conflict_path: The absolute path of the conflict files or directory.
    root_dir: Absolute path to root directory to limit file system search.
    recursive: Whether to search the directory recursively.
    extra_instructions: Extra instructions to pass to the agent.
    conflict_files: List of absolute paths containing merge conflicts. Note:
      Files passed directly via flags are forced and not checked for conflict
      markers.
    enable_playbook: Whether to discover and stack playbooks.
    interactive_playbook_review: Whether to interactively prompt the user to
      review matched playbooks before running.
    max_playbook_size_kb: Maximum allowed playbook file size in KB.
    agent_log_path: The path to the agent log file.
    max_retries: Maximum number of retry attempts for conflict resolution.
  """

  conflict_path: str
  root_dir: str
  recursive: bool
  enable_playbook: bool
  interactive_playbook_review: bool
  max_playbook_size_kb: int = playbook.DEFAULT_MAX_PLAYBOOK_SIZE_KB
  extra_instructions: str | None = None
  conflict_files: list[str] | None = None
  agent_log_path: str | None = None
  max_retries: int = dori_constants.DEFAULT_RESOLVER_MAX_RETRIES


def get_conflict_resolver_params() -> ConflictResolverParams:
  """Returns the parameters for the conflict resolver agent."""
  conflict_paths = RESOLVER_CONFLICT_PATH.value

  if not conflict_paths:
    raise ValueError('--resolver_conflict_path must be provided.')

  abs_all_paths = [os.path.abspath(p) for p in conflict_paths]

  root_dir = RESOLVER_ROOT_DIR.value
  if root_dir is None:
    if len(abs_all_paths) > 1:
      root_dir = os.path.commonpath(abs_all_paths)
      if not os.path.isdir(root_dir):
        root_dir = os.path.dirname(root_dir)
    else:
      path = abs_all_paths[0]
      if os.path.isdir(path):
        root_dir = path
      else:
        root_dir = os.path.dirname(path)
    logging.info('root_dir not provided, defaulted to: %s', root_dir)
  else:
    root_dir = os.path.abspath(root_dir)

  conflict_files = []
  for path in abs_all_paths:
    if os.path.isdir(path):
      expanded_files = conflict_utils.find_conflict_files(
          abs_path=path,
          recursive=RESOLVER_RECURSIVE.value,
      )
      conflict_files.extend(
          [os.path.relpath(f, root_dir) for f in expanded_files]
      )
    elif os.path.isfile(path):
      conflict_files.append(os.path.relpath(path, root_dir))
    else:
      raise ValueError(f'Path not found or not a file/dir: {path}')

  conflict_files = list(dict.fromkeys(conflict_files))

  return ConflictResolverParams(
      conflict_path=root_dir,
      root_dir=root_dir,
      recursive=RESOLVER_RECURSIVE.value,
      extra_instructions=RESOLVER_EXTRA_INSTRUCTIONS.value,
      conflict_files=conflict_files,
      enable_playbook=RESOLVER_ENABLE_PLAYBOOK.value,
      interactive_playbook_review=RESOLVER_INTERACTIVE_PLAYBOOK_REVIEW.value,
      max_playbook_size_kb=RESOLVER_MAX_PLAYBOOK_SIZE_KB.value,
      agent_log_path=RESOLVER_AGENT_LOG_PATH.value,
      max_retries=RESOLVER_MAX_RETRIES.value,
  )
