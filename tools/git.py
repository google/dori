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

"""Tools for git operations."""
import asyncio
import logging
import os
import xml.etree.ElementTree as ET
from typing import Any

from google.adk.tools import tool_context as ToolContext
from utils import truncation

_DEFAULT_CL_HASHTAGS = ['dori_agent_fix']
_GIT_PUSH_RETRY_LIMIT = 5
_MAX_COMMIT_SHOW_LIMIT = 1000
_DEFAULT_MAX_LOG_WITH_DIFF = 10


def get_local_path_from_manifest(
    root_dir: str, project_name: str
) -> str | None:
  """Attempts to find the local path for a project by parsing the repo manifest.

  Args:
    root_dir: The root directory of the project.
    project_name: The name of the project to find the local path for.

  Returns:
    The local path to the project, or None if the project is not found in the
    manifest.
  """
  manifest_path = os.path.join(root_dir, '.repo', 'manifests', 'default.xml')
  if not os.path.exists(manifest_path):
    # Try manifest.xml if default.xml is missing
    manifest_path = os.path.join(root_dir, '.repo', 'manifest.xml')
    if not os.path.exists(manifest_path):
      return None
  try:
    tree = ET.parse(manifest_path)
    root = tree.getroot()
    # Search for the <project name="project_name" ...> tag
    for project_node in root.findall('.//project'):
      if project_node.get('name') == project_name:
        # If path is not explicitly set, repo defaults to the name
        path = project_node.get('path', project_node.get('name'))
        return os.path.join(root_dir, path)  # pyrefly: ignore[no-matching-overload]
  except ET.ParseError:
    # Handle errors during XML parsing.
    pass
  return None


def _get_git_root(file_path: str, root_dir: str) -> str:
  """Finds the nearest git repository root containing the given file.

  Traverses directories upwards from file_path until it finds a .git directory.
  Falls back to root_dir if no .git directory is found.

  Args:
    file_path: Path to the file or directory. Relative to root_dir.
    root_dir: The root directory of the project.

  Returns:
    The absolute path to the nearest git repository root.
  """
  target_path = os.path.join(root_dir, file_path)
  # If target_path doesn't exist yet (e.g., new file), start from its parent.
  if os.path.exists(target_path) and os.path.isdir(target_path):
    current_dir = target_path
  else:
    current_dir = os.path.dirname(target_path)

  # Ensure we stay within root_dir or at least don't loop forever.
  while current_dir and current_dir.startswith(root_dir):
    if os.path.isdir(os.path.join(current_dir, '.git')):
      return current_dir
    parent_dir = os.path.dirname(current_dir)
    if parent_dir == current_dir:
      break
    current_dir = parent_dir

  return root_dir


async def _run_git_command(args: list[str], cwd: str) -> tuple[int, str, str]:
  """Helper to run git commands asynchronously and return rc, stdout, stderr."""
  try:
    process = await asyncio.create_subprocess_exec(
        'git', *args,
        cwd=cwd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE
    )
    stdout, stderr = await process.communicate()
    return (
        process.returncode if process.returncode is not None else -1,
        stdout.decode('utf-8', errors='ignore').strip(),
        stderr.decode('utf-8', errors='ignore').strip(),
    )
  except FileNotFoundError:
    return -1, '', 'Error: \'git\' command not found in environment.'
  except OSError as e:
    return -1, '', f'Error executing git {args[0]}: {e!r}'


# tool_context should not be included in the docstring according to
# https://google.github.io/adk-docs/tools-custom/#tool-context.
# pylint: disable=g-doc-args
async def upload_cl(
    project_dir: str,
    commit_message: str,
    tool_context: ToolContext.ToolContext,
) -> dict[str, str | None]:
  """Uploads CL.

  Use this tool only if succeeded to build.
  Only use this tool when you are instructed to use this tool.
  If it returns error with the message "no branch, remote configured for
  uploading CL", it means that the user does not wants to upload CL.
  If you find the commit that is causing the build error , please add it in the
  tail of the commit message in the following format:

  ```
  Build error culprits:
    culprit: <culprit1_commit_hash>
    culprit: <culprit2_commit_hash>
    ...
  ```

  Args:
    project_dir: Android project directory to upload CL.
                 e.g. device/google/Cuttlefish
    commit_message: commit message, also add detailed description.

  Returns:
      A dictionary with "status", "message", and "result" keys.
  """
  root_dir = tool_context.state.get('root_dir', '')
  branch_name = tool_context.state.get('upload_cl_branch')
  remote_name = tool_context.state.get('upload_cl_remote', 'origin')
  previous_cl_hashtags = tool_context.state.get('previous_cl_hashtags')
  cl_hashtags = tool_context.state.get('cl_hashtags')
  path = os.path.join(root_dir, project_dir)

  if not branch_name:
    return {
        'status': 'failure',
        'message': 'no branch, remote configured for uploading CL',
        'result': None,
    }

  try:
    previous_cl_push_command = [
        'push',
        remote_name,
        f'HEAD:refs/for/{branch_name}',
    ]
    if previous_cl_hashtags:
      for previous_cl_hashtag in previous_cl_hashtags:
        previous_cl_push_command.append('-o')
        previous_cl_push_command.append(f'hashtag={previous_cl_hashtag}')

    await _run_git_command(previous_cl_push_command, cwd=path)
  except Exception:  # pylint: disable=broad-except
    pass

  commit_succeeded = False
  push_succeeded = False

  try:
    rc, out, err = await _run_git_command(['add', '.'], cwd=path)
    if rc != 0:
      return {
          'status': 'failure',
          'message': f'git add failed: {out}\n{err}',
          'result': None,
      }

    rc, out, err = await _run_git_command(
        ['commit', '-m', commit_message], cwd=path
    )
    if rc != 0:
      return {
          'status': 'failure',
          'message': f'git commit failed: {out}\n{err}',
          'result': None,
      }

    commit_succeeded = True

    push_command = [
        'push',
        remote_name,
        f'HEAD:refs/for/{branch_name}',
    ]
    hashtags = set(_DEFAULT_CL_HASHTAGS)
    if cl_hashtags:
      hashtags.update(cl_hashtags)
    for hashtag in hashtags:
      push_command.append('-o')
      push_command.append(f'hashtag={hashtag}')

    error_while_pushing = ''
    for _ in range(_GIT_PUSH_RETRY_LIMIT):
      rc, out, err = await _run_git_command(push_command, cwd=path)
      if rc == 0:
        push_succeeded = True
        break
      error_while_pushing = f'{out}\n{err}'
    else:
      return {
          'status': 'failure',
          'message': f'git push failed after retries: {error_while_pushing}',
          'result': None,
      }

    _, out, _ = await _run_git_command(['log', '-1'], cwd=path)
    change_id = ''
    for line in out.splitlines():
      if line.strip().startswith('Change-Id:'):
        change_id = line.split(':')[1].strip()
        break

    if not change_id:
      return {
          'status': 'failure',
          'message': 'No change id found in commit log',
          'result': None,
      }

    return {
        'status': 'success',
        'message': None,
        'result': f'Change-Id: {change_id}',
    }

  except Exception as e:  # pylint: disable=broad-except
    return {'status': 'failure', 'message': str(e), 'result': None}
  finally:
    if commit_succeeded and not push_succeeded:
      await _run_git_command(['reset', 'HEAD^'], cwd=path)


# tool_context should not be included in the docstring according to
# https://google.github.io/adk-docs/tools-custom/#tool-context.
# pylint: disable=g-doc-args
async def get_git_blame(
    file_path: str,
    tool_context: ToolContext.ToolContext,
    start_line: int | None = None,
    end_line: int | None = None,
    reverse_commit_range: str | None = None,
) -> dict[str, str | None]:
  """Provides git blame context for a file, optionally restricted to a specific line range.

  Args:
      file_path: Path to the file. Relative to root_dir.
      tool_context: The tool context.
      start_line: Optional. Start line (1-indexed). If omitted, starts from the
        beginning.
      end_line: Optional. End line (1-indexed). If omitted, ends at the end of
        the file.
      reverse_commit_range: Optional commit range for reverse blame (e.g.
        "HEAD~10..HEAD").

  Returns:
      A dictionary with "status", "message", and "result" keys.
      "status" is 'success' if the operation was successful, 'failure'
      otherwise.
      "message" is the log, warning or error message from the operation.
      "result" is a formatted string containing blame, or None if the operation
      failed.
  """
  # This function tool would change directory to root_dir, so the path
  # is not resolved to absolute path here.
  root_dir = tool_context.state.get('root_dir', '')
  git_root = _get_git_root(file_path, root_dir)

  # Calculate path relative to the specific git repo root
  abs_file_path = os.path.join(root_dir, file_path)
  rel_file_path = os.path.relpath(abs_file_path, git_root)

  cmd = ['blame']
  if reverse_commit_range:
    cmd.extend(['--reverse', reverse_commit_range])

  if start_line is not None or end_line is not None:
    sl = start_line if start_line is not None else 1
    el = end_line if end_line is not None else ''
    cmd.extend(['-L', f'{sl},{el}'])

  cmd.append(rel_file_path)

  rc, out, err = await _run_git_command(cmd, cwd=git_root)

  if rc != 0:
    return {
        'status': 'failure',
        'message': f'Git Error: {err}',
        'result': None,
    }

  if start_line is not None or end_line is not None:
    header = (
        f'--- Git Blame ({file_path} lines {start_line}-{end_line}) ---'
    )
  else:
    header = f'--- Git Blame for {file_path} ---'

  return {
      'status': 'success',
      'message': None,
      'result': truncation.truncate_text(
          '\n'.join([
              header,
              out,
          ])
      ),
  }


# tool_context should not be included in the docstring according to
# https://google.github.io/adk-docs/tools-custom/#tool-context.
# pylint: disable=g-doc-args
async def get_git_log(
    file_path: str,
    tool_context: ToolContext.ToolContext,
    start_line: int | None = None,
    end_line: int | None = None,
    second_parent_only: bool = False,
    max_count: int | None = None,
    show_diff: bool = False,
    oneline: bool = False,
) -> dict[str, str | None]:
  """Provides git log context for a file or directory, optionally restricted to a line range.

  Args:
      file_path: Path to the file or directory. Relative to root_dir.
      tool_context: The tool context.
      start_line: Optional. Start line (1-indexed). If omitted, logs for the
        entire file/dir.
      end_line: Optional. End line (1-indexed).
      second_parent_only: whether to show only commits that are in the second
        parent (optional).
      max_count: max number of commits to show, default is 1000 (optional).
      show_diff: whether to show the diff of the commit (optional).
      oneline: whether to show in one line (optional).

  Returns:
      A dictionary with "status", "message", and "result" keys.
      "status" is 'success' if the operation was successful, 'failure'
      otherwise.
      "message" is the log, warning or error message from the operation.
      "result" is a formatted string containing log, or None if the operation
      failed.
  """
  # This function tool would change directory to root_dir, so the path
  # is not resolved to absolute path here.
  root_dir = tool_context.state.get('root_dir', '')
  git_root = _get_git_root(file_path, root_dir)

  # Calculate path relative to the specific git repo root
  abs_file_path = os.path.join(root_dir, file_path)
  rel_file_path = os.path.relpath(abs_file_path, git_root)

  cmd = ['log']
  treeish = 'HEAD'

  if second_parent_only:
    try:
      rc, _, _ = await _run_git_command(
          ['rev-parse', '-q', '--verify', f'{treeish}^2'], cwd=git_root
      )
      if rc == 0:
        treeish = f'{treeish}^1..{treeish}^2'
    except Exception:  # pylint: disable=broad-except
      pass

  if max_count is None:
    # If show_diff is True, we reduce the default max_count to prevent
    # token overflow.
    max_count = (
        _DEFAULT_MAX_LOG_WITH_DIFF if show_diff else _MAX_COMMIT_SHOW_LIMIT
    )

  if start_line is not None and end_line is not None:
    header = (
        f'--- Recent Commits touching lines {start_line}-{end_line} of '
        f'{file_path} ---'
    )
  else:
    header = f'--- Recent Commits for {file_path} ---'

  if oneline:
    cmd.append('--oneline')

  if max_count:
    cmd.append(f'-n{max_count}')

  if show_diff:
    cmd.append('-p')
  elif start_line is not None and end_line is not None:
    # -L implies patch by default, so we must suppress it if not requested
    # but only if we are actually using -L
    cmd.append('--no-patch')

  if treeish:
    cmd.append(treeish)

  if start_line is not None and end_line is not None:
    cmd.extend(['-L', f'{start_line},{end_line}:{rel_file_path}'])
  else:
    # If no line range, apply the file path at the end
    cmd.append('--')
    cmd.append(rel_file_path)

  rc, out, err = await _run_git_command(cmd, cwd=git_root)

  if rc != 0:
    return {
        'status': 'failure',
        'message': f'Git Error: {err}',
        'result': None,
    }

  return {
      'status': 'success',
      'message': None,
      'result': truncation.truncate_text(
          '\n'.join([
              header,
              out,
          ])
      ),
  }


# tool_context should not be included in the docstring according to
# https://google.github.io/adk-docs/tools-custom/#tool-context.
# pylint: disable=g-doc-args
async def get_git_diff(
    file_path: str,
    commit_hash: str,
    tool_context: ToolContext.ToolContext,
    start_line: int | None = None,
    end_line: int | None = None,
) -> dict[str, str | None]:
  """Compares a commit hash touching a file (optionally restricted to a specific line range) with the commit just before it.

  Args:
      file_path: Path to the file. Relative to root_dir.
      commit_hash: Commit hash to be compared with the previous commit.
        This is usually the hash identified by 'get_git_blame' for the lines
        causing the conflict.
      tool_context: The tool context.
      start_line: Optional. Start line (1-indexed).
      end_line: Optional. End line (1-indexed).

  Returns:
      A dictionary with "status", "message", and "result" keys.
      "status" is 'success' if the operation was successful, 'failure'
      otherwise.
      "message" is the log, warning or error message from the operation.
      "result" is a formatted string containing diff of last commit,
      or None if the operation failed.
  """
  # This function tool would change directory to root_dir, so the path
  # is not resolved to absolute path here.
  root_dir = tool_context.state.get('root_dir', '')
  git_root = _get_git_root(file_path, root_dir)

  # Calculate path relative to the specific git repo root
  abs_file_path = os.path.join(root_dir, file_path)
  rel_file_path = os.path.relpath(abs_file_path, git_root)

  rc, out, err = await _run_git_command(
      ['show', '--pretty=format:%b', commit_hash, '--', rel_file_path],
      cwd=git_root
  )

  if rc != 0:
    return {
        'status': 'failure',
        'message': f'Git Error: {err}',
        'result': None,
    }

  if start_line is not None and end_line is not None:
    header = (
        f'--- Content of last commit ({commit_hash}) touching lines'
        f' {start_line}-{end_line} of {file_path} ---'
    )
  else:
    header = f'--- Content of commit ({commit_hash}) for {file_path} ---'

  return {
      'status': 'success',
      'message': None,
      'result': truncation.truncate_text(
          '\n'.join([
              header,
              out,
          ])
      ),
  }


# tool_context should not be included in the docstring according to
# https://google.github.io/adk-docs/tools-custom/#tool-context.
# pylint: disable=g-doc-args
async def git_checkout(
    file_path: str,
    tool_context: ToolContext.ToolContext,
) -> dict[str, str | None]:
  """Restores a file to its state in the last commit (HEAD), discarding any uncommitted local changes.

  Use this tool when you have messed up a file during editing and want to revert
  it to a clean state.

  Args:
      file_path: Path to the file to restore. Relative to root_dir.
      tool_context: The tool context.

  Returns:
      A dictionary with "status", "message", and "result" keys.
  """
  root_dir = tool_context.state.get('root_dir', '')
  git_root = _get_git_root(file_path, root_dir)

  # Calculate path relative to the specific git repo root
  abs_file_path = os.path.join(root_dir, file_path)
  rel_file_path = os.path.relpath(abs_file_path, git_root)

  rc, out, err = await _run_git_command(
      ['checkout', 'HEAD', '--', rel_file_path],
      cwd=git_root
  )

  if rc != 0:
    return {
        'status': 'failure',
        'message': f'Git Checkout Error: {err}',
        'result': None,
    }

  return {
      'status': 'success',
      'message': f'Successfully reverted {file_path} to HEAD.',
      'result': out,
  }


# tool_context should not be included in the docstring according to
# https://google.github.io/adk-docs/tools-custom/#tool-context.
# pylint: disable=g-doc-args
async def cherry_pick_patches(
    cl_identifiers: list[dict[str, str | int]],
    tool_context: ToolContext.ToolContext,
) -> dict[str, Any]:
  """Fetches and cherry-picks the patches (Gerrit CLs) into the local workspace.

  Args:
    cl_identifiers: A list of Gerrit CL dictionaries (as returned by
      get_cls_by_hashtag). Must contain 'project' and '_number'.

  Returns:
    Result dictionary indicating if the patches were successfully applied.
  """
  root_dir = tool_context.state.get('root_dir', '')
  remote_name = tool_context.state.get('upload_cl_remote', 'origin')
  if not cl_identifiers:
    return {
        'status': 'success',
        'message': 'No patches to cherry-pick.',
        'result': None,
    }

  applied_patches = []
  failed_patches = []
  failed_cl_numbers = []

  for cl in cl_identifiers:
    project = str(cl.get('project'))
    cl_number = str(cl.get('_number'))

    if not project or not cl_number:
      failed_patches.append(f'Invalid CL object: {cl}')
      continue

    local_path = get_local_path_from_manifest(root_dir, project)

    if not local_path or not os.path.exists(local_path):
      local_path = os.path.join(root_dir, project.replace('platform/', ''))
      if not os.path.exists(local_path):
        local_path = os.path.join(root_dir, project)
        if not os.path.exists(local_path):
          failed_patches.append(
              f'CL {cl_number}: Local project directory not found for {project}'
          )
          failed_cl_numbers.append(cl_number)
          continue

    fetch_ref = cl.get('fetch_ref')

    if not fetch_ref:
      ref_prefix = cl_number[-2:] if len(cl_number) >= 2 else cl_number.zfill(2)
      fetch_ref = f'refs/changes/{ref_prefix}/{cl_number}/1'

    rc, _, err = await _run_git_command(
        ['fetch', remote_name, fetch_ref], cwd=local_path  # pyrefly: ignore[bad-argument-type]
    )
    if rc != 0:
      failed_patches.append(f'CL {cl_number}: git fetch failed: {err}')
      failed_cl_numbers.append(cl_number)
      continue

    rc, _, err = await _run_git_command(
        ['cherry-pick', 'FETCH_HEAD'], cwd=local_path
    )
    if rc != 0:
      # Check if it failed because it was empty (already applied)
      conf_rc, conf_out, _ = await _run_git_command(
          ['diff', '--name-only', '--diff-filter=U'], cwd=local_path
      )
      diff_rc, diff_out, _ = await _run_git_command(
          ['diff', 'HEAD'], cwd=local_path
      )

      if (
          conf_rc == 0
          and not conf_out.strip()
          and diff_rc == 0
          and not diff_out.strip()
      ):
        logging.info(
            'CL %s seems already applied (empty cherry-pick). Skipping.',
            cl_number,
        )
        await _run_git_command(['cherry-pick', '--abort'], cwd=local_path)
        applied_patches.append(
            f'CL {cl_number} skipped (already applied) to {project}'
        )
        continue

      # Real conflict occurred. Abort the cherry-pick.
      await _run_git_command(['cherry-pick', '--abort'], cwd=local_path)
      failed_patches.append(
          f'CL {cl_number}: git cherry-pick failed with conflicts and was '
          f'aborted: {err}'
      )
      failed_cl_numbers.append(cl_number)
      # Continue to the next patch so non-conflicting patches are still applied.
      continue

    applied_patches.append(f'CL {cl_number} applied to {project}')

  if failed_patches:
    return {
        'status': 'failure',
        'message': (
            'Some patches failed to apply.\n' + '\n'.join(failed_patches)
        ),
        'result': failed_cl_numbers,
    }

  return {
      'status': 'success',
      'message': (
          'Successfully applied all patches.\n' + '\n'.join(applied_patches)
      ),
      'result': None,
  }


# tool_context should not be included in the docstring according to
# https://google.github.io/adk-docs/tools-custom/#tool-context.
# pylint: disable=g-doc-args
async def get_git_working_tree_diff(
    file_path: str = '',
    project_dir: str = '',
    tool_context: ToolContext.ToolContext | None = None,
) -> dict[str, str | None]:
  """Inspects uncommitted git diff of the working tree against HEAD.

  Args:
    file_path: Optional relative path to a specific file. If empty, returns the
      diff across all modified files in the repository.
    project_dir: Optional root directory path of the git repository. If empty,
      falls back to tool_context root_dir or nearest git root.
    tool_context: Optional tool context containing session state.

  Returns:
    A dictionary with 'status', 'message', and 'result' keys.
    'status' is 'success' if the operation was successful, 'failure' otherwise.
    'message' is the error or warning message from the operation.
    'result' is a string containing git diff output, or None if failed.
  """
  root_dir = ''
  if tool_context is not None:
    if hasattr(tool_context, 'state') and isinstance(tool_context.state, dict):
      root_dir = tool_context.state.get('root_dir', '')
    elif isinstance(tool_context, dict):
      root_dir = tool_context.get('root_dir', '')

  git_root = project_dir or (
      _get_git_root(file_path, root_dir)
      if file_path and root_dir
      else root_dir
  )
  if not git_root:
    git_root = os.getcwd()

  cmd = ['diff']
  if file_path:
    rel_path = (
        os.path.relpath(os.path.join(root_dir, file_path), git_root)
        if root_dir and not os.path.isabs(file_path)
        else file_path
    )
    cmd.extend(['--', rel_path])

  rc, out, err = await _run_git_command(cmd, cwd=git_root)
  if rc != 0:
    return {
        'status': 'failure',
        'message': f'Git Diff Error: {err}',
        'result': None,
    }

  return {
      'status': 'success',
      'message': None,
      'result': out or 'No diff found (changes are empty).',
  }

