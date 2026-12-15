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

"""Flags for the build error fixer agent."""

import dataclasses
import os
from typing import Any

from absl import flags


BUILD_ERROR_FIXER_ENABLE = flags.DEFINE_bool(
    'build_error_fixer_enable',
    False,
    'Whether to enable the build error fixer agent.',
)
BUILD_ERROR_FIXER_ROOT_DIR = flags.DEFINE_string(
    'build_error_fixer_root_dir',
    None,
    'Path to root directory to limit build error fixer file system search.'
)
BUILD_ERROR_FIXER_UPLOAD_CL_BRANCH = flags.DEFINE_string(
    'build_error_fixer_upload_cl_branch',
    None,
    'The branch name for uploading a CL.'
)
BUILD_ERROR_FIXER_UPLOAD_CL_REMOTE = flags.DEFINE_string(
    'build_error_fixer_upload_cl_remote',
    'origin',
    'The remote name for uploading a CL.'
)
BUILD_ERROR_FIXER_PREVIOUS_CL_HASHTAGS = flags.DEFINE_list(
    'build_error_fixer_previous_cl_hashtags',
    [],
    'Hashtags which are applied to the CL that exists before the fix.',
)
BUILD_ERROR_FIXER_CL_HASHTAGS = flags.DEFINE_list(
    'build_error_fixer_cl_hashtags',
    None,
    'The list of hashtags of the upload CL.'
)
BUILD_ERROR_FIXER_BUILD_COMMAND = flags.DEFINE_string(
    'build_error_fixer_build_command',
    None,
    'The command for validating the build success or failure.'
)
BUILD_ERROR_FIXER_ERROR_LOG_PATH = flags.DEFINE_string(
    'build_error_fixer_error_log_path',
    None,
    'The path to the error log file for the build error fixer agent.'
)
BUILD_ERROR_FIXER_USE_BUILD_ERROR_PROTO = flags.DEFINE_bool(
    'build_error_fixer_use_build_error_proto',
    True,
    'Whether to try to use the build error proto file if available.',
)
BUILD_ERROR_FIXER_BUILD_ERROR_PROTO_PATH = flags.DEFINE_string(
    'build_error_fixer_build_error_proto_path',
    None,
    'The path to the build error proto file for the build error fixer agent,'
    ' only used if --build_error_fixer_use_build_error_proto is set.',
)
BUILD_ERROR_FIXER_EXTRA_PROMPT_PATH = flags.DEFINE_string(
    'build_error_fixer_extra_prompt_path',
    None,
    'File path to text data containing additional prompt information about the'
    ' causal change of the error.',
)
BUILD_ERROR_FIXER_AGENT_LOG_PATH = flags.DEFINE_string(
    'build_error_fixer_agent_log_path',
    None,
    'The path to the build error fixer agent log file.',
)


flags.register_validator(
    flag_name='build_error_fixer_root_dir',
    checker=lambda value: value is None or os.path.isdir(value),
    message=(
        '--build_error_fixer_root_dir must be a valid directory path if '
        'provided.',
    ),
)


@flags.multi_flags_validator(
    flag_names=[
        'build_error_fixer_enable',
        'build_error_fixer_build_command',
    ],
    message=(
        '--build_error_fixer_build_command is required when '
        '--build_error_fixer_enable is set.'
    ),
)
def _check_build_error_fixer_required_flags(flags_dict: dict[str, Any]) -> bool:
  """Validates that required flags for the build error fixer are present."""
  if not flags_dict['build_error_fixer_enable']:
    return True
  return flags_dict['build_error_fixer_build_command'] is not None


@dataclasses.dataclass(frozen=True)
class BuildErrorFixerParams:
  """Parameters for the Dori build error fixer agent.

  Attributes:
    root_dir: Absolute path to root directory to limit file system search.
    upload_cl_branch: The branch name for uploading a CL.
    upload_cl_remote: The remote name for uploading a CL.
    previous_cl_hashtags: The list of hashtags of the previous CLs.
    cl_hashtags: The list of hashtags of the current CL.
    build_command: The command for validating the build success or failure.
    error_log_path: The path to the error log file for the build error fixer
      agent.
    use_build_error_proto: Whether to try to use the build error proto file if
      available.
    build_error_proto_path: The path to the build error proto file for the
      build error fixer agent.
    extra_prompt_path: File path to text data containing additional prompt
      information about the causal change of the error.
    agent_log_path: The path to the build error fixer agent log file.
  """
  root_dir: str
  upload_cl_branch: str
  upload_cl_remote: str
  previous_cl_hashtags: list[str]
  cl_hashtags: list[str]
  build_command: str
  error_log_path: str | None
  use_build_error_proto: bool
  build_error_proto_path: str | None
  extra_prompt_path: str | None
  agent_log_path: str | None


def get_build_error_fixer_params() -> BuildErrorFixerParams:
  """Returns the parameters for the build error fixer agent."""
  return BuildErrorFixerParams(
      root_dir=BUILD_ERROR_FIXER_ROOT_DIR.value,  # pyrefly: ignore[bad-argument-type]
      upload_cl_branch=BUILD_ERROR_FIXER_UPLOAD_CL_BRANCH.value,  # pyrefly: ignore[bad-argument-type]
      upload_cl_remote=BUILD_ERROR_FIXER_UPLOAD_CL_REMOTE.value,
      previous_cl_hashtags=BUILD_ERROR_FIXER_PREVIOUS_CL_HASHTAGS.value,
      cl_hashtags=BUILD_ERROR_FIXER_CL_HASHTAGS.value,  # pyrefly: ignore[bad-argument-type]
      build_command=BUILD_ERROR_FIXER_BUILD_COMMAND.value,  # pyrefly: ignore[bad-argument-type]
      error_log_path=BUILD_ERROR_FIXER_ERROR_LOG_PATH.value,
      use_build_error_proto=BUILD_ERROR_FIXER_USE_BUILD_ERROR_PROTO.value,
      build_error_proto_path=BUILD_ERROR_FIXER_BUILD_ERROR_PROTO_PATH.value,
      extra_prompt_path=BUILD_ERROR_FIXER_EXTRA_PROMPT_PATH.value,
      agent_log_path=BUILD_ERROR_FIXER_AGENT_LOG_PATH.value,
  )
