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

"""Tools for test execution."""

import asyncio
import getpass
import glob
import logging
import os
import re
import shutil
import time

from google.adk.tools import tool_context as ToolContext
from utils import adb as adb_utils

_ATEST_POLL_TIMEOUT_SECONDS = 300
_LAST_TEST_ERROR_LOG_LINES_TO_READ = 200

# Dictionary to keep track of background atest processes.
_active_tests = {}


async def start_atest(
    test_target: str,
    tool_context: ToolContext.ToolContext,
) -> dict[str, str | None]:
  """Starts atest in the background."""
  root_dir = tool_context.state.get('root_dir', os.getcwd())

  if root_dir in _active_tests:
    if _active_tests[root_dir]['process'].returncode is None:
      return {
          'status': 'success',
          'message': (
              'A test is already running. Please call check_atest_status().'
          ),
          'result': None,
      }

  # Build the atest . We assume the environment is already set up for atest.
  atest_template = tool_context.state.get(
      'atest_command_template', 'atest {test_target}'
  )
  atest_command = atest_template.format(test_target=test_target)

  # Ensure the out directory exists
  out_dir = os.path.join(root_dir, 'out')
  os.makedirs(out_dir, exist_ok=True)

  # Use unique timestamped log path
  timestamp = time.strftime('%Y%m%d_%H%M%S')
  log_filename = f'atest_{timestamp}.log'
  log_path = os.path.join(out_dir, log_filename)

  logging.info('Starting background atest: %s', atest_command)

  try:
    # We pipe stdout and stderr to a file so we can check it later.
    # Note: If atest_command already has redirection/tee (from cli.py),
    # this will still work.
    process = await asyncio.create_subprocess_shell(
        f'{atest_command} > {log_path} 2>&1',
        cwd=root_dir,
        env=adb_utils.inject_adb_serial_env(tool_context),
    )

    # Store process and log_path
    _active_tests[root_dir] = {
        'process': process,
        'log_path': log_path,
        'target': test_target,
    }

    return {
        'status': 'success',
        'message': (
            f'Test {test_target} started successfully. Output redirected to'
            f' {log_path}. You MUST wait and check its status periodically'
            ' using check_atest_status().'
        ),
        'result': None,
    }
  except OSError as e:
    return {
        'status': 'failure',
        'message': f'Failed to start atest: {str(e)}',
        'result': None,
    }


async def check_atest_status(
    tool_context: ToolContext.ToolContext,
) -> dict[str, str | None]:
  """Checks the status of the background atest process."""
  root_dir = tool_context.state.get('root_dir', os.getcwd())

  if root_dir not in _active_tests:
    return {
        'status': 'failure',
        'message': 'No active test found. Please call start_atest() first.',
        'result': None,
    }

  test_info = _active_tests[root_dir]
  process = test_info['process']
  log_path = test_info['log_path']
  target = test_info['target']

  try:
    await asyncio.wait_for(process.wait(), timeout=_ATEST_POLL_TIMEOUT_SECONDS)
  except asyncio.TimeoutError:
    pass

  return_code = process.returncode

  if return_code is None:
    return {
        'status': 'success',
        'message': (
            'Test is still in progress (running for more than 5 minutes). '
            'Please call check_atest_status() again.'
        ),
        'result': 'IN_PROGRESS',
    }

  del _active_tests[root_dir]

  # Improve: Copy detailed atest results from /tmp to root_dir/out/
  user = getpass.getuser()
  timestamp = (
      os.path.basename(log_path).replace('atest_', '').replace('.log', '')
  )
  dest_result_dir = os.path.join(root_dir, 'out', f'atest_results_{timestamp}')

  source_dir = None
  if os.path.exists(log_path):
    try:
      with open(log_path, 'r', encoding='utf-8', errors='ignore') as f:
        content = f.read()
        match = re.search(
            rf'(/tmp/atest_result_{re.escape(user)}/[^/\s]+)', content
        )
        if match:
          extracted = match.group(1).strip()
          if os.path.exists(extracted):
            source_dir = extracted
    except OSError:
      pass

  if not source_dir:
    source_current = f'/tmp/atest_result_{user}/CURRENT'
    if os.path.exists(source_current):
      source_dir = os.path.realpath(source_current)

  detailed_log_message = ''
  extracted_failures = ''
  if source_dir and os.path.exists(source_dir):
    try:
      shutil.copytree(source_dir, dest_result_dir)
      detailed_log_message = (
          f' Detailed Tradefed logs copied to {dest_result_dir}.'
      )

      # Try to extract the actual failure stacktraces from the Tradefed host_log
      # The log is usually at <result_dir>/log/invocation_*/host_log_*
      host_logs = glob.glob(
          os.path.join(dest_result_dir, 'log', 'invocation_*', 'host_log_*')
      )
      if host_logs:
        latest_host_log = max(host_logs, key=os.path.getmtime)
        with open(
            latest_host_log, 'r', encoding='utf-8', errors='ignore'
        ) as hl:
          lines = hl.readlines()
          failure_lines = []
          capture = False
          for line in lines:
            if (
                'Test failed:' in line
                or 'java.lang.AssertionError' in line
                or 'FAIL:' in line
            ):
              capture = True
              failure_lines.append(line)
            elif capture and line.strip().startswith('at '):  # Stack trace line
              failure_lines.append(line)
            elif capture and not line.strip():
              capture = False

          if failure_lines:
            extracted_failures = (
                '\n--- EXTRACTED FAILURES FROM TRADEFED ---\n'
                + ''.join(failure_lines[-50:])
            )  # keep last 50 lines of failures
    except (OSError, shutil.Error) as e:
      detailed_log_message = f' Failed to copy/parse detailed logs: {str(e)}.'

  if return_code == 0:
    logging.info('Test succeeded')
    return {
        'status': 'success',
        'message': f'Test {target} succeeded.{detailed_log_message}',
        'result': 'SUCCESS',
    }
  else:
    # Test failed, read logs.
    message = (
        f'Test {target} failed with code'
        f' {return_code}.{detailed_log_message}\n\n'
    )

    if extracted_failures:
      message += extracted_failures + '\n\n'

    try:
      with open(log_path, 'r', encoding='utf-8', errors='replace') as f:
        content_lines = f.readlines()
        last_lines = content_lines[-_LAST_TEST_ERROR_LOG_LINES_TO_READ:]
        message += (
            f'--- Last {_LAST_TEST_ERROR_LOG_LINES_TO_READ} lines of ATEST log'
            ' ---\n'
        )
        message += ''.join(last_lines)
    except IOError as e:
      message += f'Failed to read test error log: {str(e)}'

    logging.info('Test failed')
    if len(message) > 30000:
      message = (
          message[:15000]
          + '\n\n... [TRUNCATED DUE TO LENGTH] ...\n\n'
          + message[-15000:]
      )
    return {
        'status': 'failure',
        'message': message,
        'result': 'FAILURE',
    }


async def get_latest_atest_failures(
    tool_context: ToolContext.ToolContext | None = None,
) -> dict[str, str | None]:
  """Retrieves failure stack traces from the most recent atest run."""
  root_dir = (
      tool_context.state.get('root_dir', os.getcwd())
      if tool_context
      else os.getcwd()
  )
  out_dir = os.path.join(root_dir, 'out')
  results_dirs = glob.glob(os.path.join(out_dir, 'atest_results_*'))
  target_dir = None
  if results_dirs:
    target_dir = max(results_dirs, key=os.path.getmtime)
  else:
    user = getpass.getuser()
    source_current = f'/tmp/atest_result_{user}/CURRENT'
    if os.path.exists(source_current):
      target_dir = os.path.realpath(source_current)

  if not target_dir or not os.path.exists(target_dir):
    return {
        'status': 'failure',
        'message': (
            f'No recent atest result directory found at {target_dir}'
        ),
        'result': None,
    }

  try:
    host_logs = glob.glob(
        os.path.join(target_dir, 'log', '**', 'host_log_*'), recursive=True
    )
    if not host_logs:
      return {
          'status': 'failure',
          'message': 'No Tradefed host_log found.',
          'result': None,
      }

    latest_host_log = max(host_logs, key=os.path.getmtime)
    with open(latest_host_log, 'r', encoding='utf-8', errors='ignore') as hl:
      lines = hl.readlines()
      failure_lines = []
      capture = False
      for line in lines:
        if (
            'Test failed:' in line
            or 'java.lang.AssertionError' in line
            or 'FAIL:' in line
        ):
          capture = True
          failure_lines.append(line)
        elif capture and line.strip().startswith('at '):
          failure_lines.append(line)
        elif capture and not line.strip():
          capture = False

      device_logs = glob.glob(
          os.path.join(target_dir, 'log', '**', 'device_logcat_test_*.txt'),
          recursive=True,
      )
      device_log_snippet = ''
      if device_logs:
        latest_device_log = max(device_logs, key=os.path.getmtime)
        with open(
            latest_device_log, 'r', encoding='utf-8', errors='ignore'
        ) as dl:
          device_log_lines = dl.readlines()
          device_log_snippet = (
              '\n\n--- LAST 200 LINES OF DEVICE LOGCAT ---\n'
              + ''.join(device_log_lines[-200:])
          )

      if not failure_lines:
        return {
            'status': 'success',
            'message': 'No obvious failure stack traces found.',
            'result': 'NO_FAILURES_FOUND' + device_log_snippet,
        }

      extracted_failures = ''.join(failure_lines)
      return {
          'status': 'success',
          'message': 'Successfully extracted test failures.',
          'result': extracted_failures + device_log_snippet,
      }
  except (IOError, OSError) as e:
    return {
        'status': 'failure',
        'message': f'Error extracting failures: {str(e)}',
        'result': None,
    }


async def summarize_and_reset_context(
    summary: str,
    tool_context: ToolContext.ToolContext,
) -> dict[str, str | None]:
  """Summarizes current progress and signals to clear the conversation history.

  Use this tool when the 'input token count' is high (e.g. > 800k) to avoid
  errors.
  The system will restart your session with ONLY this summary as context.

  Args:
      summary: A detailed string summarizing progress, findings, and the next
        plan.
      tool_context: The tool context.

  Returns:
      Result dictionary.
  """
  if tool_context:
    tool_context.state['compressed_summary'] = summary
    tool_context.state['needs_context_reset'] = True

  return {
      'status': 'success',
      'message': 'Summary received. System will reset your context window.',
      'result': 'CONTEXT_RESET_SIGNALED',
  }
