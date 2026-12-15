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

"""Tools for cuttlefish operations."""

import asyncio
import json
import logging
import os
import subprocess

from google.adk.tools import tool_context as ToolContext

_CUTTLEFISH_POLL_TIMEOUT_SECONDS = 300

# Dictionary to keep track of background cuttlefish processes.
# Key is the root_dir or a unique identifier from tool_context.
_active_cuttlefish = {}


async def get_adb_serial_from_podcvd(group_name: str) -> str | None:
  """Retrieves the adb serial for a given podcvd group."""
  try:
    process = await asyncio.create_subprocess_shell(
        'podcvd fleet',
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    stdout, _ = await process.communicate()
    if process.returncode != 0:
      return None
    data = json.loads(stdout.decode(errors='replace'))
    groups = data.get('groups', [])
    for g in groups:
      if isinstance(g, dict) and g.get('group_name') == group_name:
        instances = g.get('instances', [])
        for inst in instances:
          if isinstance(inst, dict):
            serial = inst.get('adb_serial')
            if serial:
              return str(serial)
            port = inst.get('adb_port')
            if port:
              return f'127.0.0.1:{port}'
  except Exception as e:  # pylint: disable=broad-exception-caught
    logging.warning('Failed to query podcvd fleet: %s', e)
  return None


async def start_cuttlefish(
    tool_context: ToolContext.ToolContext,
) -> dict[str, str | None]:
  """Starts cuttlefish (cvd start) in the background.

  Args:
      tool_context: The tool context.

  Returns:
      Result dictionary indicating cuttlefish has started.
  """
  root_dir = tool_context.state.get('root_dir', os.getcwd())
  launch_command = tool_context.state.get(
      'cuttlefish_launch_command',
      'launch_cvd',
  )

  if root_dir in _active_cuttlefish:
    if _active_cuttlefish[root_dir].returncode is None:
      return {
          'status': 'success',
          'message': (
              'Cuttlefish is already launching/running. '
              'Please call check_cuttlefish_status().'
          ),
          'result': None,
      }

  logging.info('Starting background cuttlefish: %s', launch_command)

  try:
    process = await asyncio.create_subprocess_shell(
        launch_command,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.STDOUT,
        cwd=root_dir,
    )
    _active_cuttlefish[root_dir] = process

    return {
        'status': 'success',
        'message': (
            'Cuttlefish started successfully. You MUST wait and check its'
            ' status periodically using check_cuttlefish_status().'
        ),
        'result': None,
    }
  except OSError as e:
    return {
        'status': 'failure',
        'message': f'Failed to start cuttlefish: {str(e)}',
        'result': None,
    }


async def check_cuttlefish_status(
    tool_context: ToolContext.ToolContext,
) -> dict[str, str | None]:
  """Checks the status of the background cuttlefish launch process.

  Args:
      tool_context: The tool context.

  Returns:
      Result dictionary with the current status.
  """
  root_dir = tool_context.state.get('root_dir', os.getcwd())

  if root_dir not in _active_cuttlefish:
    return {
        'status': 'failure',
        'message': (
            'No active cuttlefish launch found. Call start_cuttlefish() first.'
        ),
        'result': None,
    }

  process = _active_cuttlefish[root_dir]

  try:
    await asyncio.wait_for(
        process.wait(), timeout=_CUTTLEFISH_POLL_TIMEOUT_SECONDS
    )
  except asyncio.TimeoutError:
    pass

  return_code = process.returncode

  if return_code is None:
    return {
        'status': 'success',
        'message': (
            'Cuttlefish launch is still in progress (running for more than 5'
            ' minutes). Please call check_cuttlefish_status() again.'
        ),
        'result': 'IN_PROGRESS',
    }

  del _active_cuttlefish[root_dir]

  if return_code == 0:
    logging.info('Cuttlefish launch succeeded')
    group_name = tool_context.state.get('group_name')
    if tool_context.state.get('use_podcvd') and group_name:
      serial = await get_adb_serial_from_podcvd(group_name)
      if serial:
        tool_context.state['adb_serial'] = serial
        logging.info(
            'Resolved adb_serial: %s for group %s', serial, group_name
        )
    return {
        'status': 'success',
        'message': 'Cuttlefish launch succeeded.',
        'result': 'SUCCESS',
    }
  else:
    logging.info('Cuttlefish launch failed')
    return {
        'status': 'failure',
        'message': (
            f'Cuttlefish launch failed with code {return_code}. Check cvd logs.'
        ),
        'result': 'FAILURE',
    }


async def stop_cuttlefish_instance(
    stop_command: str = 'stop_cvd',
    root_dir: str | None = None,
) -> dict[str, str | None]:
  """Stops a cuttlefish instance.

  Args:
      stop_command: The command to stop cuttlefish.
      root_dir: The root directory of the cuttlefish instance.

  Returns:
      Result dictionary indicating if cuttlefish stopped successfully.
  """
  root_dir = root_dir or os.getcwd()
  logging.info('Stopping cuttlefish: %s', stop_command)
  try:
    process = await asyncio.create_subprocess_shell(
        stop_command,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=root_dir,
    )
    _, stderr = await process.communicate()

    if process.returncode == 0:
      return {
          'status': 'success',
          'message': 'Cuttlefish stopped successfully.',
          'result': 'SUCCESS',
      }
    else:
      return {
          'status': 'failure',
          'message': (
              'Failed to stop cuttlefish. returncode:'
              f' {process.returncode}\n{stderr.decode()}'
          ),
          'result': 'FAILURE',
      }
  except OSError as e:
    return {
        'status': 'failure',
        'message': f'Failed to execute stop_cvd: {str(e)}',
        'result': None,
    }


async def stop_cuttlefish(
    tool_context: ToolContext.ToolContext,
) -> dict[str, str | None]:
  """Stops cuttlefish (cvd stop).

  Args:
      tool_context: The tool context.

  Returns:
      Result dictionary indicating if cuttlefish stopped successfully.
  """
  root_dir = tool_context.state.get('root_dir', os.getcwd())
  stop_command = tool_context.state.get('cuttlefish_stop_command', 'stop_cvd')
  return await stop_cuttlefish_instance(
      stop_command=stop_command, root_dir=root_dir
  )
