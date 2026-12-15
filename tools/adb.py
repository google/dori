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

"""Tools for adb operations."""

import asyncio
import logging
import os
import subprocess

from google.adk.tools import tool_context as ToolContext
from utils import adb as adb_utils

_LAST_LOGCAT_LINES = 1000
_DEFAULT_CUTTLEFISH_TARGET = 'aosp_cf_x86_64_phone-trunk_staging-userdebug'



async def adb_logcat(
    filter_spec: str = '',
    tool_context: ToolContext.ToolContext | None = None,
) -> dict[str, str | None]:
  """Fetches recent adb logcat output.

  Args:
      filter_spec: Optional logcat filter spec (e.g. "*:E" or "MyTag:D *:S").
      tool_context: The tool context.

  Returns:
      Result dictionary containing logcat output.
  """
  root_dir = (
      tool_context.state.get('root_dir', os.getcwd())
      if tool_context
      else os.getcwd()
  )
  target = _DEFAULT_CUTTLEFISH_TARGET
  if tool_context:
    target = tool_context.state.get(
        'cuttlefish_target', _DEFAULT_CUTTLEFISH_TARGET
    )

  # Fetch the last N lines of logcat. We use -d to dump and exit.
  adb_cmd = f'adb logcat -d -t {_LAST_LOGCAT_LINES}'
  if filter_spec:
    adb_cmd += f' {filter_spec}'

  cmd = f'bash -c "source build/envsetup.sh && lunch {target} && {adb_cmd}"'

  logging.info('Running logcat: %s', cmd)

  try:
    process = await asyncio.create_subprocess_shell(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=root_dir,
        env=adb_utils.inject_adb_serial_env(tool_context),
    )
    stdout, stderr = await process.communicate()

    if process.returncode == 0:
      output = stdout.decode(errors='replace')
      if len(output) > 20000:
        output = (
            output[:10000]
            + '\n\n... [TRUNCATED DUE TO LENGTH] ...\n\n'
            + output[-10000:]
        )
      return {
          'status': 'success',
          'message': 'Logcat retrieved successfully.',
          'result': output,
      }
    else:
      return {
          'status': 'failure',
          'message': (
              'Failed to retrieve logcat. returncode:'
              f' {process.returncode}\n{stderr.decode(errors="replace")}'
          ),
          'result': None,
      }
  except OSError as e:
    return {
        'status': 'failure',
        'message': f'Failed to execute adb logcat: {str(e)}',
        'result': None,
    }


async def adb_shell(
    command: str,
    tool_context: ToolContext.ToolContext | None = None,
) -> dict[str, str | None]:
  """Runs a command via adb shell on the Android device/emulator.

  CRITICAL: This tool executes commands INSIDE the Android device.
  It CANNOT see or modify your local source code files (like .java or .kt files)
  on your workstation.
  To modify source code, you MUST use host-side tools like 'replace' or
  'change_file_content_in_range'.

  Args:
      command: The command to run on the device via adb shell.
      tool_context: The tool context.

  Returns:
      Result dictionary containing the command output.
  """
  # Block attempts to edit source code via adb shell
  if any(x in command for x in ['.java', '.kt', 'packages/', 'cts/']):
    return {
        'status': 'failure',
        'message': (
            'CRITICAL ERROR: You are attempting to access or modify local'
            ' source code files via adb_shell. This tool ONLY runs on the'
            ' Android device where these source files do not exist. Use host'
            " tools like 'replace' or 'change_file_content_in_range' instead."
        ),
        'result': 'INVALID_TOOL_USAGE',
    }

  root_dir = (
      tool_context.state.get('root_dir', os.getcwd())
      if tool_context
      else os.getcwd()
  )
  target = _DEFAULT_CUTTLEFISH_TARGET
  if tool_context:
    target = tool_context.state.get(
        'cuttlefish_target', _DEFAULT_CUTTLEFISH_TARGET
    )

  cmd = (
      f'bash -c "source build/envsetup.sh && lunch {target} && adb shell'
      f' {command}"'
  )
  logging.info('Running adb shell: %s', cmd)

  try:
    process = await asyncio.create_subprocess_shell(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=root_dir,
        env=adb_utils.inject_adb_serial_env(tool_context),
    )
    stdout, stderr = await process.communicate()

    if process.returncode == 0:
      return {
          'status': 'success',
          'message': (
              'Command executed'
              f' successfully:\n{stdout.decode(errors="replace")}'
          ),
          'result': 'SUCCESS',
      }
    else:
      return {
          'status': 'failure',
          'message': (
              'Command failed with code'
              f' {process.returncode}\nStdout:\n{stdout.decode(errors="replace")}\nStderr:\n{stderr.decode(errors="replace")}'
          ),
          'result': 'FAILURE',
      }
  except OSError as e:
    return {
        'status': 'failure',
        'message': f'Failed to execute adb shell: {str(e)}',
        'result': None,
    }


async def get_ui_tree(
    tool_context: ToolContext.ToolContext | None = None,
) -> dict[str, str | None]:
  """Retrieves the current UI hierarchy of the device as an XML string.

  Use this tool when a UI element is not found during a test (e.g. "Photos" tab
  missing).
  It dumps the current window state so you can inspect the actual properties of
  UI elements,
  such as their text, content-desc, resource-id, and bounds, to write correct
  selectors.

  Args:
      tool_context: The tool context.

  Returns:
      Result dictionary containing the XML string of the UI tree.
  """
  root_dir = (
      tool_context.state.get('root_dir', os.getcwd())
      if tool_context
      else os.getcwd()
  )
  target = _DEFAULT_CUTTLEFISH_TARGET
  if tool_context:
    target = tool_context.state.get(
        'cuttlefish_target', _DEFAULT_CUTTLEFISH_TARGET
    )

  cmd = (
      f'bash -c "source build/envsetup.sh && lunch {target} && adb shell'
      ' uiautomator dump /data/local/tmp/window_dump.xml && adb shell cat'
      ' /data/local/tmp/window_dump.xml"'
  )
  logging.info('Running get_ui_tree: %s', cmd)

  try:
    process = await asyncio.create_subprocess_shell(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=root_dir,
        env=adb_utils.inject_adb_serial_env(tool_context),
    )
    stdout, stderr = await process.communicate()

    if process.returncode == 0:
      return {
          'status': 'success',
          'message': 'UI hierarchy retrieved successfully.',
          'result': stdout.decode(errors='replace'),
      }
    else:
      return {
          'status': 'failure',
          'message': (
              'Failed to dump UI. returncode:'
              f' {process.returncode}\nStderr:\n{stderr.decode(errors="replace")}'
          ),
          'result': None,
      }
  except OSError as e:
    return {
        'status': 'failure',
        'message': f'Failed to execute get_ui_tree: {str(e)}',
        'result': None,
    }
