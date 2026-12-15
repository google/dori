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

"""Tools for build operations."""
import asyncio
import logging
import os
import subprocess
from typing import Any

from google.adk.tools import tool_context as ToolContext

from tools import build_error_pb2

_LAST_BUILD_ERROR_LOG_LINES_TO_READ = 100
_BUILD_POLL_TIMEOUT_SECONDS = 300

# Dictionary to keep track of background build processes.
# Key is the root_dir or a unique identifier from tool_context.
_active_builds = {}


async def start_build(
    tool_context: ToolContext.ToolContext | dict[str, Any],
) -> dict[str, str | None]:
  """Starts the build process in the background.

  Args:
      tool_context: The tool context or state dictionary.

  Returns:
      Result dictionary indicating build has started.
  """
  state = tool_context if isinstance(tool_context, dict) else tool_context.state
  root_dir = state.get('root_dir', os.getcwd())
  build_command = state.get(
      'build_command',
      'build/soong/soong_ui.bash --make-mode droid',
  )

  if root_dir in _active_builds:
    # If a build is already running, check if it's actually alive.
    if _active_builds[root_dir].returncode is None:
      return {
          'status': 'success',
          'message': (
              'A build is already running. Please call check_build_status().'
          ),
          'result': None,
      }

  logging.info('Starting background build: %s', build_command)

  try:
    # Use asyncio.create_subprocess_shell for a non-blocking start.
    process = await asyncio.create_subprocess_shell(
        build_command,
        stdout=subprocess.DEVNULL,
        # Log to file usually handled by build script
        stderr=subprocess.STDOUT,
        cwd=root_dir,
    )
    _active_builds[root_dir] = process

    return {
        'status': 'success',
        'message': (
            'Build started successfully. You MUST wait and check its status'
            ' periodically using check_build_status().'
        ),
        'result': None,
    }
  except OSError as e:
    return {
        'status': 'failure',
        'message': f'Failed to start build: {str(e)}',
        'result': None,
    }


async def check_build_status(
    tool_context: ToolContext.ToolContext | dict[str, Any],
) -> dict[str, str | None]:
  """Checks the status of the background build process.

  Args:
      tool_context: The tool context or state dictionary.

  Returns:
      Result dictionary with the current status of the build.
  """
  state = tool_context if isinstance(tool_context, dict) else tool_context.state
  root_dir = state.get('root_dir', os.getcwd())
  error_log_path = state.get('error_log_path', 'out/error.log')
  build_error_proto_path = state.get('build_error_proto_path')

  if root_dir not in _active_builds:
    return {
        'status': 'failure',
        'message': 'No active build found. Please call start_build() first.',
        'result': None,
    }

  process = _active_builds[root_dir]

  # Smart Polling: Wait internally for up to the timeout.
  # This allows fast incremental builds to return immediately,
  # while preventing framework timeouts for very long builds.
  try:
    await asyncio.wait_for(process.wait(), timeout=_BUILD_POLL_TIMEOUT_SECONDS)
  except asyncio.TimeoutError:
    pass

  return_code = process.returncode

  if return_code is None:
    # Still running after 5 minutes. Return to agent to keep session alive.
    return {
        'status': 'success',
        'message': (
            'Build is still in progress (running for more than 5 minutes). '
            'Please call check_build_status() again.'
        ),
        'result': 'IN_PROGRESS',
    }

  # Build finished, clean up.
  del _active_builds[root_dir]

  if return_code == 0:
    logging.info('Build succeeded')
    return {
        'status': 'success',
        'message': 'Build succeeded.',
        'result': 'SUCCESS',
    }
  else:
    # Build failed.
    message = f'Build failed with code {return_code}\n\n'

    # Prefer parsing the structured build error proto for detailed failure
    # information; if unavailable, fall back to reading the raw error log.
    message += (
        build_error_proto_path
        and parse_build_error_proto(root_dir, build_error_proto_path)
    ) or read_build_error_log(root_dir, error_log_path)

    logging.info('Build failed')
    return {
        'status': 'failure',
        'message': message,
        'result': 'FAILURE',
    }


def read_build_error_log(root_dir: str, error_log_path: str) -> str:
  """Reads the build error log and returns a formatted message.

  Args:
      root_dir: The root directory of the build.
      error_log_path: The path to the error log file.

  Returns:
      A formatted string containing the build error message and the last few
      lines of the log.
  """
  if os.path.isabs(error_log_path):
    full_error_log_path = error_log_path
  else:
    full_error_log_path = os.path.join(root_dir, error_log_path)
  message = ''
  try:
    with open(
        full_error_log_path, 'r', encoding='utf-8', errors='replace'
    ) as f:
      content_lines = f.readlines()
      last_lines = content_lines[-_LAST_BUILD_ERROR_LOG_LINES_TO_READ:]
      message += (
          f'Last {_LAST_BUILD_ERROR_LOG_LINES_TO_READ} lines of build log:\n'
      )
      message += ''.join(last_lines)
  except IOError as e:
    message += f'Failed to read build error log: {str(e)}'
  return message


def _truncate_text(text: str, max_chars: int, keep_start: int = 2000) -> str:
  """Truncates text by keeping keep_start from beginning and the rest from end.

  Args:
    text: The text to truncate.
    max_chars: The maximum number of characters to keep.
    keep_start: The number of characters to keep from the beginning.

  Returns:
    The truncated text.
  """
  if not text or len(text) <= max_chars:
    return text

  keep_end = max_chars - keep_start
  if keep_end < 0:
    keep_end = 0
    keep_start = max_chars

  truncated_chars = len(text) - max_chars
  truncated_info = f' ... [... truncated {truncated_chars} chars ...] ... '
  return text[:keep_start] + truncated_info + text[len(text) - keep_end:]


def parse_build_error_proto(root_dir: str, file_path: str) -> str:
  """Parses a serialized BuildError proto and returns a formatted string for the agent.

  Args:
      root_dir: The root directory of the build.
      file_path: Path to the serialized BuildError proto file.

  Returns:
      A formatted string containing the parsed error messages and action errors.
  """
  if os.path.isabs(file_path):
    full_file_path = file_path
  else:
    full_file_path = os.path.join(root_dir, file_path)

  try:
    with open(full_file_path, 'rb') as f:
      data = f.read()

    build_error = build_error_pb2.BuildError.FromString(data)

    result = []
    if build_error.error_messages:
      result.append('Overall Error Messages:')
      for msg in build_error.error_messages:
        result.append(f'- {msg}')
      result.append('')

    if build_error.action_errors:
      result.append('Action Errors:')
      for action_error in build_error.action_errors:
        result.append('---------------------------------------')
        if action_error.description:
          result.append(f'Description: {action_error.description}')
        if action_error.command:
          # Truncate command to 12KB, keeping 2KB start
          result.append(f'Command: {_truncate_text(
              action_error.command, max_chars=12*1024, keep_start=2*1024
          )}')
        if action_error.error:
          result.append(f'Error: {action_error.error}')
        if action_error.artifacts:
          result.append(f'Artifacts: {", ".join(action_error.artifacts)}')
        if action_error.output:
          # Truncate output to 50KB, keeping 2KB start
          result.append(f'Output:\n{_truncate_text(
              action_error.output, max_chars=50*1024, keep_start=2*1024
          )}')

    if not result:
      return 'No build error found in build_error proto'

    return '\n'.join(result)
  except FileNotFoundError:
    logging.info(
        'Build error proto file not found: %s, skipping parsing.',
        full_file_path,
    )
    return ''
  except Exception as e:  # pylint: disable=broad-except
    logging.exception('Failed to parse build error proto: %s', e)
    return ''
