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

"""Tools for interacting with Repo."""

import asyncio
import os
from typing import List, Tuple

from google.adk.tools import tool_context as ToolContext


async def _run_repo_command(
    args: List[str],
    cwd: str | None = None
) -> Tuple[bool, str]:
  """Internal helper to execute 'repo' commands asynchronously.

  Args:
    args: List of arguments to pass to the repo command.
    cwd: Directory in which to execute the command.

  Returns:
    A tuple of (success_boolean, output_string).
  """
  try:
    proc = await asyncio.create_subprocess_exec(
        'repo',
        *args,
        cwd=cwd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    stdout, _ = await proc.communicate()
    output = stdout.decode('utf-8', errors='replace').strip()
    return proc.returncode == 0, output
  except OSError as e:
    return False, f'OS error during repo command: {str(e)}'
  except UnicodeDecodeError as e:
    return False, f'Failed to decode repo output: {str(e)}'


async def run_repo_init(
    workspace_dir: str,
    manifest_name: str,
    tool_context: ToolContext.ToolContext,
) -> str:
  """Initializes the repository workspace (Runs repo init synchronously).

  Args:
    workspace_dir: The local directory for the workspace.
    manifest_name: Name of the manifest file.
    tool_context: The tool context.

  Returns:
    A success message with init logs, or an error message.
  """
  gerrit_url = tool_context.state.get('gerrit_url')
  destination_branch = tool_context.state.get('destination_branch')
  mirror_path = tool_context.state.get('mirror_path')
  manifest_project = tool_context.state.get('manifest_project')

  if not os.path.exists(workspace_dir):
    os.makedirs(workspace_dir)

  manifest_url = f'{gerrit_url}/{manifest_project}'

  init_args = [
      'init',
      '-u',
      manifest_url,
      '-b',
      destination_branch,
      '-m',
      manifest_name,
  ]
  if mirror_path:
    init_args.append(f'--reference={mirror_path}')

  success, out = await _run_repo_command(init_args, cwd=workspace_dir)
  if not success:
    return f'ERROR: Repo init failed.\n{out}'
  return f'SUCCESS: Repo init completed.\n{out}'


async def run_repo_sync(
    workspace_dir: str
) -> str:
  """Runs repo sync and waits for it to finish.

  Args:
    workspace_dir: The local directory for the workspace.

  Returns:
    A success message, or an error message.
  """
  sync_args = [
      'sync', '-j16', '--detach', '--force-sync',
      '--no-clone-bundle', '--no-use-superproject'
  ]
  success, out = await _run_repo_command(sync_args, cwd=workspace_dir)
  if success:
    return f'SUCCESS: Repo sync completed.\n{out}'
  return f'ERROR: Repo sync failed.\n{out}'
