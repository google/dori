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

"""Tools for context mining."""

import asyncio
import fnmatch
import os
import re
import time
from typing import Callable

from absl import logging
from google.adk.tools import tool_context as ToolContext

import hashline
from hashline import pydantic as hashline_pydantic
from utils import truncation


_SEARCH_FILES_TIMEOUT_SECONDS = 10
_SEARCH_FILES_HARD_TIMEOUT_SECONDS = 12
_MAX_SEARCH_RESULTS = 100
_IGNORED_SEARCH_DIRS = frozenset({
    '.git',
    '.intermediates',
    '.repo',
    '__pycache__',
})


def _find_overlay_candidates(root_dir: str, rel_path: str) -> list[str]:
  """Finds candidate paths under overlays/<tier>/<rel_path> if they exist.

  In layered overlay workspaces, compiler error logs report virtual nsjail
  paths relative to the workspace root (such as
  'packages/modules/Bluetooth/...'), while the actual modified or downstream
  files reside under 'overlays/<tier>/packages/modules/Bluetooth/...'.

  Args:
      root_dir: The absolute root directory of the workspace.
      rel_path: The requested path relative to root_dir.

  Returns:
      A sorted list of existing relative overlay paths matching rel_path.
  """
  if not root_dir or not rel_path:
    return []

  if os.path.isabs(rel_path):
    rel_path = os.path.relpath(rel_path, root_dir)
  norm_rel = os.path.normpath(rel_path)
  if (
      not norm_rel
      or norm_rel == '.'
      or norm_rel.startswith('..')
      or norm_rel.startswith('overlays/')
      or norm_rel == 'overlays'
      or norm_rel.startswith('out/')
      or norm_rel == 'out'
  ):
    return []

  overlays_root = os.path.join(root_dir, 'overlays')
  try:
    tier_names = sorted(os.listdir(overlays_root))
  except OSError:
    return []

  candidates: list[str] = []
  for tier_name in tier_names:
    candidate_abs = os.path.join(overlays_root, tier_name, norm_rel)
    if os.path.exists(candidate_abs):
      candidates.append(os.path.join('overlays', tier_name, norm_rel))
  return candidates


# tool_context should not be included in the docstring according to
# https://google.github.io/adk-docs/tools-custom/#tool-context.
# pylint: disable=g-doc-args
def resolve_and_validate_path(
    path: str,
    tool_context: ToolContext.ToolContext
) -> tuple[str | None, str | None]:
  """Resolves a path relative to root_dir and validates security/existence.

  Args:
      path: The path to resolve and validate.

  Returns:
      A tuple of (resolved_absolute_path, error_message).
      If error_message is not None, validation failed.
  """
  root_dir = tool_context.state.get('root_dir', os.getcwd())
  if not root_dir:
    return None, 'Error: root_dir not found in state.'

  if os.path.isabs(path):
    full_path = path
  else:
    full_path = os.path.join(root_dir, path)

  if not os.path.exists(full_path):
    overlay_candidates = _find_overlay_candidates(root_dir, path)
    if overlay_candidates:
      candidates_str = ', '.join(overlay_candidates)
      return (
          None,
          (
              f'Error: Path {path} not found on disk at root, but found in '
              f'overlay(s): {candidates_str}. Please use the overlay path.'
          ),
      )
    return None, f'Error: Path {path} not found on disk.'

  # avoid root_dir/../ attack, symbolic links, etc.
  full_path = os.path.realpath(full_path)

  is_allowed = False
  if os.path.commonpath([root_dir, full_path]) == root_dir:
    is_allowed = True

  if not is_allowed:
    error_log_path = tool_context.state.get('error_log_path')
    if error_log_path:
      error_log_dir = os.path.dirname(os.path.realpath(error_log_path))
      if os.path.commonpath([error_log_dir, full_path]) == error_log_dir:
        is_allowed = True

  if not is_allowed and not os.path.isabs(path):
    unresolved_path = os.path.normpath(os.path.join(root_dir, path))
    out_dir_prefix = os.path.join(root_dir, 'out')
    # Allow any path that starts with root_dir/out...
    if unresolved_path.startswith(out_dir_prefix):
      is_allowed = True

  if not is_allowed:
    return None, f'Error: Access denied. {path} is outside of project root.'

  return full_path, None


# tool_context should not be included in the docstring according to
# https://google.github.io/adk-docs/tools-custom/#tool-context.
# pylint: disable=g-doc-args
async def read_file_segment(
    file_path: str,
    start_line: int,
    end_line: int,
    tool_context: ToolContext.ToolContext,
) -> dict[str, str | None]:
  """Reads a specific segment of a file from the file system.

  Args:
      file_path: Path to the file. If relative, it's relative to
        state['root_dir'].
      start_line: The first line to read (1-indexed, inclusive).
      end_line: The last line to read (1-indexed, inclusive).

  Returns:
      A dictionary with "status", "message", and "result" keys.
      "status" is 'success' if the operation was successful, 'failure'
      otherwise.
      "message" is the log, warning or error message from the operation.
      "result" is the content of the file segment, or None if the operation
      failed.
  """
  # This function tool interacts with the real file system, so the path is
  # resolved to get the absolute path and validated here.
  full_path, error = resolve_and_validate_path(file_path, tool_context)
  if error:
    logging.warning('%s is not a valid path: %s', file_path, error)
    return {'status': 'failure', 'message': error, 'result': None}
  if not os.path.isfile(full_path):  # pyrefly: ignore[bad-argument-type]
    return {
        'status': 'failure',
        'message': f'Error: {file_path} is not a valid file.',
        'result': None,
    }

  if start_line < 1:
    return {
        'status': 'failure',
        'message':
            f'Error: start_line ({start_line}) must be greater or equal to 1.',
        'result': None,
    }
  if end_line < start_line:
    return {
        'status': 'failure',
        'message': (
            f'Error: end_line ({end_line}) cannot be less than '
            f'start_line ({start_line}).'
        ),
        'result': None,
    }

  # Prevent excessive token consumption by limiting read size.
  if end_line - start_line + 1 > truncation.get_max_lines():
    end_line = start_line + truncation.get_max_lines() - 1
    logging.warning(
        'read_file_segment restricted to %d lines: %s:%d-%d',
        truncation.get_max_lines(), file_path, start_line, end_line
    )

  try:
    segment = []
    total_lines = 0
    with open(full_path, 'r', encoding='utf-8', errors='ignore') as f:  # pyrefly: ignore[no-matching-overload]
      for line in f:
        total_lines += 1
        if start_line <= total_lines <= end_line:
          segment.append(f'{total_lines}: {line}')
        elif total_lines > end_line:
          break

    if start_line > total_lines:
      # Consider this a success so that the tool is more robust for agent to use
      # without checking the file length beforehand.
      return {
          'status': 'success',
          'message': (
              f'Warning: Requested line range ({start_line}-{end_line}) starts '
              f'after the end of file {file_path}.'
              f'File has {total_lines} lines.'
          ),
          'result': '',
      }
    if not segment:
      return {
          'status': 'success',
          'message': (
              f'Warning: No content found in {file_path} at lines '
              f'{start_line}-{end_line}. File has {total_lines} lines.'
          ),
          'result': '',
      }

    success_message = None
    if (
        end_line - start_line + 1 == truncation.get_max_lines()
        and total_lines > end_line
    ):
      success_message = (
          f'Warning: Output truncated to {truncation.get_max_lines()} lines to'
          ' prevent token exhaustion. Request'
          f' start_line={end_line + 1} to read more.'
      )

    logging.info('read_file_segment output: %s', ''.join(segment))
    return {
        'status': 'success',
        'message': success_message,
        'result': ''.join(segment),
    }

  except OSError as e:
    return {
        'status': 'failure',
        'message': f'Error reading file {full_path}: {e!r}',
        'result': None,
    }


# tool_context should not be included in the docstring according to
# https://google.github.io/adk-docs/tools-custom/#tool-context.
# pylint: disable=g-doc-args
async def grep_file(
    file_path: str,
    pattern: str,
    tool_context: ToolContext.ToolContext,
) -> dict[str, str | None]:
  """Searches for a regex pattern within a single file.

  Args:
      file_path: Path to the file. Relative to state['root_dir'].
      pattern: The string or regex pattern to search for.

  Returns:
      A dictionary with "status", "message", and "result" keys.
      "result" contains the matching lines with their line numbers.
  """
  full_path, error = resolve_and_validate_path(file_path, tool_context)
  if error:
    logging.warning('%s is not a valid path: %s', file_path, error)
    return {'status': 'failure', 'message': error, 'result': None}
  if not os.path.isfile(full_path):  # pyrefly: ignore[bad-argument-type]
    return {
        'status': 'failure',
        'message': f'Error: {file_path} is not a valid file.',
        'result': None,
    }

  try:
    regex = re.compile(pattern)
  except re.error as e:
    return {
        'status': 'failure',
        'message': f'Error: Invalid regex pattern: {e}',
        'result': None,
    }

  def do_grep():
    matches = []
    try:
      with open(full_path, 'r', encoding='utf-8', errors='ignore') as f:  # pyrefly: ignore[no-matching-overload]
        for line_num, line in enumerate(f, 1):
          if regex.search(line):
            matches.append(f'{line_num}: {line.rstrip()}')
            if len(matches) >= _MAX_SEARCH_RESULTS:
              break
    except OSError as err:
      return None, err
    return matches, None

  try:
    matches, err = await asyncio.to_thread(do_grep)
    if err:
      raise err

    if not matches:
      return {
          'status': 'success',
          'message': f'No matches found for {pattern!r} in {file_path}.',
          'result': '',
      }

    result_message = None
    if len(matches) >= _MAX_SEARCH_RESULTS:
      result_message = (
          f'WARNING: Output truncated to {_MAX_SEARCH_RESULTS} matches.'
      )

    return {
        'status': 'success',
        'message': result_message,
        'result': '\n'.join(matches),
    }

  except OSError as e:
    return {
        'status': 'failure',
        'message': f'Error reading file {full_path}: {e!r}',
        'result': None,
    }


# tool_context should not be included in the docstring according to
# https://google.github.io/adk-docs/tools-custom/#tool-context.
# pylint: disable=g-doc-args
async def list_dir(
    directory_path: str,
    tool_context: ToolContext.ToolContext
) -> dict[str, str | None]:
  """Lists the contents of a directory, adding a '/' suffix to directories.

  Args:
      directory_path: Path to the directory. If relative, it's relative
        to state['root_dir'].

  Returns:
      A dictionary with "status", "message", and "result" keys.
      "status" is 'success' if the operation was successful, 'failure'
      otherwise.
      "message" is the log, warning or error message from the operation.
      "result" is the content of the directory, or None if the operation
      failed.
  """
  # This function tool interacts with the real file system, so the path is
  # resolved to get the absolute path and validated here.
  full_path, error = resolve_and_validate_path(directory_path, tool_context)
  if error:
    logging.warning('%s is not a valid path: %s', directory_path, error)
    return {'status': 'failure', 'message': error, 'result': None}
  if not os.path.isdir(full_path):  # pyrefly: ignore[bad-argument-type]
    return {
        'status': 'failure',
        'message': f'Error: {directory_path} is not a valid directory.',
        'result': None,
    }

  def listdir_threaded(path: str) -> list[str]:
    """Lists the contents of a directory, adding a '/' suffix to directories."""
    return [
        f'{entry}/' if os.path.isdir(os.path.join(path, entry)) else entry
        for entry in sorted(os.listdir(path))
    ]

  try:
    result = await asyncio.to_thread(listdir_threaded, full_path)  # pyrefly: ignore[bad-argument-type]
    if not result:
      return {
          'status': 'success',
          'message': f'The directory {directory_path} is empty.',
          'result': '',
      }
    result = truncation.truncate_line_list(result)
    root_dir = tool_context.state.get('root_dir', os.getcwd())
    overlay_candidates = _find_overlay_candidates(root_dir, directory_path)
    message = None
    if overlay_candidates:
      candidates_str = ', '.join(overlay_candidates)
      message = (
          'WARNING: This root directory is shadowed by overlay path(s):'
          f' {candidates_str}.'
      )
    return {
        'status': 'success',
        'message': message,
        'result': '\n'.join(result),
    }
  except OSError as e:
    return {
        'status': 'failure',
        'message': f'System error while listing directory {full_path}: {e!r}',
        'result': None,
    }


def _search_files_in_thread(
    full_path: str,
    match_func: Callable[[str, str], list[str]],
    matches: list[str],
) -> tuple[bool, bool]:
  """Searches for files recursively using os.walk and a custom match function.

  Prunes heavy non-source directories (.git, .repo, .intermediates, and
  root-level out/) and prioritizes 'overlays/' first in overlay workspaces so
  downstream files are discovered before timeout.

  Args:
      full_path: The root directory to start searching from.
      match_func: A function that takes (file_path, file_name) and returns a
        list of matched string lines or paths.
      matches: A mutable list to accumulate matched results into.

  Returns:
      A tuple of (timed_out_boolean, limit_reached_boolean).
  """
  start_time = time.time()
  is_searching_out = os.path.basename(os.path.normpath(full_path)) == 'out'
  for root, dirs, files in os.walk(full_path):
    if time.time() - start_time > _SEARCH_FILES_TIMEOUT_SECONDS:
      return True, False

    dirs[:] = [
        d
        for d in dirs
        if d not in _IGNORED_SEARCH_DIRS
        and not (root == full_path and not is_searching_out and d == 'out')
    ]
    if 'overlays' in dirs:
      dirs.remove('overlays')
      dirs.sort()
      dirs.insert(0, 'overlays')
    else:
      dirs.sort()

    for file_name in files:
      if time.time() - start_time > _SEARCH_FILES_TIMEOUT_SECONDS:
        return True, False

      file_path = os.path.join(root, file_name)
      matches.extend(match_func(file_path, file_name))
      if len(matches) >= _MAX_SEARCH_RESULTS:
        del matches[_MAX_SEARCH_RESULTS:]
        return False, True

  return False, False


def is_git_repo(abs_path: str) -> bool:
  """Checks if an absolute path is inside a git repository."""
  try:
    current_dir = abs_path
    while True:
      if os.path.exists(os.path.join(current_dir, '.git')):
        return True
      parent_dir = os.path.dirname(current_dir)
      if current_dir == parent_dir:
        # Reached the filesystem root (e.g. '/' or drive root) without finding
        # a .git directory.
        return False
      current_dir = parent_dir
  except (FileNotFoundError, OSError):
    return False


async def _run_git_grep(
    full_path: str,
    pattern: str,
) -> tuple[int, list[str], str]:
  """Runs git grep in full_path and returns (rc, matches, err).

  Uses '--untracked' to maintain behavioral parity with the os.walk fallback,
  ensuring untracked and newly created files on disk are also searched.

  Args:
    full_path: Directory path to run git grep in.
    pattern: Regex pattern to search for.

  Returns:
    A tuple of (return_code, matches, error_string).
  """
  cmd = [
      'git',
      '-c',
      'core.quotePath=false',
      'grep',
      '--untracked',
      '-n',
      '-I',
      '-P',
      '-e',
      pattern,
  ]
  process = None
  try:
    process = await asyncio.create_subprocess_exec(
        *cmd,
        cwd=full_path,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await asyncio.wait_for(
        process.communicate(),
        timeout=_SEARCH_FILES_TIMEOUT_SECONDS,
    )
    rc = process.returncode if process.returncode is not None else -1
    err_str = stderr.decode('utf-8', errors='ignore').strip()
    if rc != 0:
      return rc, [], err_str

    raw_lines = stdout.decode('utf-8', errors='ignore').splitlines()
    matches: list[str] = []
    for line in raw_lines:
      if len(matches) > _MAX_SEARCH_RESULTS:
        break
      parts = line.split(':', 2)
      if len(parts) >= 3:
        rel_file, line_num, content = parts[0], parts[1], parts[2]
        abs_file = os.path.normpath(os.path.join(full_path, rel_file))
        matches.append(f'{abs_file}:{line_num}:{content}')
      else:
        matches.append(line)
    return rc, matches, err_str
  except asyncio.TimeoutError:
    if process:
      try:
        process.kill()
        await process.wait()
      except ProcessLookupError:
        pass
    return -1, [], 'Timeout'
  except (FileNotFoundError, OSError) as e:
    return -1, [], str(e)


async def _grep_dir_git(
    full_path: str,
    pattern: str,
    directory_path: str,
) -> dict[str, str | None] | None:
  """Runs git grep in full_path and returns the formatted tool result.

  Args:
    full_path: Absolute directory path to search in.
    pattern: Regex pattern to search for.
    directory_path: Relative directory path for reporting.

  Returns:
    A tool result dict on success or no match, or None if git grep failed or
    timed out and should fall back to os.walk search.
  """
  rc, git_matches, git_err = await _run_git_grep(full_path, pattern)
  if rc == 0 or (rc == 1 and not git_err):
    # rc == 0: matches found; rc == 1 with no stderr: pattern not found.
    if not git_matches:
      return {
          'status': 'success',
          'message': (
              f'No matches found for pattern {pattern!r} in {directory_path}.'
          ),
          'result': '',
      }
    limit_reached = len(git_matches) > _MAX_SEARCH_RESULTS
    if limit_reached:
      git_matches = git_matches[:_MAX_SEARCH_RESULTS]

    result_message = None
    if limit_reached:
      result_message = (
          'WARNING: Too many results found. Stopped after'
          f' {_MAX_SEARCH_RESULTS} matches. Please specify a more targeted'
          ' sub-directory to search within.'
      )

    git_matches = truncation.truncate_line_list(git_matches)
    if len(git_matches) > truncation.get_max_lines():
      result_message = (
          result_message
          or f'Result truncated to {truncation.get_max_lines()} matches.'
      )

    return {
        'status': 'success',
        'message': result_message,
        'result': '\n'.join(git_matches),
    }

  # If git grep timed out or failed (e.g., untracked files or git command
  # error), fall back to os.walk search.
  logging.info(
      'git grep returned rc=%d (err: %s). Falling back to os.walk.',
      rc,
      git_err,
  )
  return None


async def _grep_dir_walk(
    full_path: str,
    pattern: str,
    regex: re.Pattern[str],
    directory_path: str,
) -> dict[str, str | None]:
  """Performs recursive file search via os.walk in a worker thread.

  Args:
    full_path: Absolute directory path to search in.
    pattern: Pattern string for reporting.
    regex: Compiled regex pattern.
    directory_path: Relative directory path for reporting.

  Returns:
    A tool result dict containing matched lines, warnings, or errors.
  """
  def grep_match(file_path: str, _: str) -> list[str]:
    matches = []
    try:
      with open(file_path, 'rb') as f:
        # Smoke test: skip files that are binary files.
        if b'\0' in f.read(8000):
          return []

      with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
        for line_num, line in enumerate(f, 1):
          if regex.search(line):
            # Use rstrip to remove trailing newline so that the result is
            # easier to read.
            matches.append(f'{file_path}:{line_num}:{line.rstrip()}')
    except OSError:
      pass  # Ignore files that cannot be read
    return matches

  matches: list[str] = []
  limit_reached = False
  try:
    try:
      timed_out, limit_reached = await asyncio.wait_for(
          asyncio.to_thread(
              _search_files_in_thread, full_path, grep_match, matches  # pyrefly: ignore[bad-argument-type]
          ),
          timeout=_SEARCH_FILES_HARD_TIMEOUT_SECONDS,
      )
    except asyncio.TimeoutError:
      timed_out = True

    if not matches:
      return {
          'status': 'success',
          'message': (
              f'No matches found for pattern {pattern!r} in {directory_path}.'
          ),
          'result': '',
      }

    result_message = None
    if timed_out:
      result_message = (
          'Error: Grep operation timed out after '
          f'{_SEARCH_FILES_TIMEOUT_SECONDS} seconds. '
          'Returning partial results.'
      )
    elif limit_reached:
      result_message = (
          'WARNING: Too many results found. Stopped after'
          f' {_MAX_SEARCH_RESULTS} matches. Please specify a more targeted'
          ' sub-directory to search within.'
      )

    matches = truncation.truncate_line_list(matches)
    if len(matches) > truncation.get_max_lines():
      result_message = (
          result_message
          or f'Result truncated to {truncation.get_max_lines()} matches.'
      )

    return {
        'status': 'success',
        'message': result_message,
        'result': '\n'.join(matches),
    }

  except OSError as e:
    return {
        'status': 'failure',
        'message': f'Error during file search: {e!r}',
        'result': None,
    }


# tool_context should not be included in the docstring according to
# https://google.github.io/adk-docs/tools-custom/#tool-context.
# pylint: disable=g-doc-args
async def grep_dir(
    directory_path: str,
    pattern: str,
    tool_context: ToolContext.ToolContext,
) -> dict[str, str | None]:
  """Searches for a pattern in files recursively using regex.

  Args:
      directory_path: Path to start searching from. Relative to
        state['root_dir'].
      pattern: The string or regex pattern to search for.

  Returns:
      A dictionary with "status", "message", and "result" keys.
      "status" is 'success' if the operation was Successful, 'failure'
      otherwise.
      "message" is the log, warning or error message from the operation.
      "result" is a string containing at most 100 matching lines with their file
      paths and line numbers, or None if the operation failed.
  """
  # This function tool interacts with the real file system, so the path is
  # resolved to get the absolute path and validated here.
  full_path, error = resolve_and_validate_path(directory_path, tool_context)
  if error or full_path is None:
    logging.warning('%s is not a valid path: %s', directory_path, error)
    return {
        'status': 'failure',
        'message': error or 'Path resolution failed.',
        'result': None,
    }

  if not os.path.isdir(full_path):
    return {
        'status': 'failure',
        'message': f'Error: {directory_path} is not a valid directory.',
        'result': None,
    }

  try:
    regex = re.compile(pattern)
  except re.error as e:
    return {
        'status': 'failure',
        'message': f'Error: Invalid regex pattern: {e}',
        'result': None,
    }

  # Fast path: Use git grep when is_git_repo is True or target is inside a
  # git repo.
  is_git_state = tool_context.state.get('is_git_repo')
  is_in_git = (
      is_git_state if is_git_state is not None else is_git_repo(full_path)
  )

  if is_in_git:
    git_result = await _grep_dir_git(full_path, pattern, directory_path)
    if git_result is not None:
      root_dir = tool_context.state.get('root_dir', os.getcwd())
      overlay_candidates = _find_overlay_candidates(root_dir, directory_path)
      if overlay_candidates:
        candidates_str = ', '.join(overlay_candidates)
        existing_msg = git_result.get('message') or ''
        prefix = f'{existing_msg} ' if existing_msg else ''
        git_result['message'] = (
            f'{prefix}WARNING: This root directory is shadowed by overlay'
            f' path(s): {candidates_str}.'
        )
      return git_result

  walk_result = await _grep_dir_walk(full_path, pattern, regex, directory_path)
  root_dir = tool_context.state.get('root_dir', os.getcwd())
  overlay_candidates = _find_overlay_candidates(root_dir, directory_path)
  if overlay_candidates:
    candidates_str = ', '.join(overlay_candidates)
    existing_msg = walk_result.get('message') or ''
    prefix = f'{existing_msg} ' if existing_msg else ''
    walk_result['message'] = (
        f'{prefix}WARNING: This root directory is shadowed by overlay'
        f' path(s): {candidates_str}.'
    )
  return walk_result


# tool_context should not be included in the docstring according to
# https://google.github.io/adk-docs/tools-custom/#tool-context.
# pylint: disable=g-doc-args
async def find_file_in_path(
    path: str,
    pattern: str,
    tool_context: ToolContext.ToolContext,
) -> dict[str, str | None]:
  """Finds files matching a pattern in a directory path using Python os.walk.

  Args:
      path: Path to start finding from. Relative to state['root_dir'].
      pattern: The file name pattern to find (e.g., "*.txt").

  Returns:
      A dictionary with "status", "message", and "result" keys.
      "status" is 'success' if the operation was successful, 'failure'
      otherwise.
      "message" is the log, warning or error message from the operation.
      "result" is a list of found files, or None if the operation failed.
  """
  # This function tool interacts with the real file system, so the path is
  # resolved to get the absolute path and validated here.
  full_path, error = resolve_and_validate_path(path, tool_context)
  if error:
    logging.warning('%s is not a valid path: %s', path, error)
    return {'status': 'failure', 'message': error, 'result': None}

  if not os.path.isdir(full_path):  # pyrefly: ignore[bad-argument-type]
    return {
        'status': 'failure',
        'message': f'Error: {path} is not a valid directory.',
        'result': None,
    }

  def find_match(file_path: str, file_name: str) -> list[str]:
    if fnmatch.fnmatch(file_name, pattern):
      return [file_path]
    return []

  root_dir = tool_context.state.get('root_dir', os.getcwd())
  overlay_candidates = _find_overlay_candidates(root_dir, path)
  search_roots = [
      os.path.join(root_dir, candidate)
      for candidate in overlay_candidates
      if os.path.isdir(os.path.join(root_dir, candidate))
  ]
  search_roots.append(full_path)  # pyrefly: ignore[bad-argument-type]

  file_list: list[str] = []
  limit_reached = False
  timed_out = False
  try:
    for search_root in search_roots:
      if len(file_list) >= _MAX_SEARCH_RESULTS:
        break
      try:
        cur_timed_out, cur_limit = await asyncio.wait_for(
            asyncio.to_thread(
                _search_files_in_thread, search_root, find_match, file_list  # pyrefly: ignore[bad-argument-type]
            ),
            timeout=_SEARCH_FILES_HARD_TIMEOUT_SECONDS,
        )
        timed_out = timed_out or cur_timed_out
        limit_reached = limit_reached or cur_limit
      except asyncio.TimeoutError:
        timed_out = True
        break

    result_message = None
    if timed_out:
      result_message = (
          'Error: Find operation timed out after '
          f'{_SEARCH_FILES_TIMEOUT_SECONDS} seconds. '
          'Returning partial results.'
      )
    elif limit_reached:
      result_message = (
          'WARNING: Too many results found. Stopped after'
          f' {_MAX_SEARCH_RESULTS} matches. Please specify a more targeted'
          ' sub-directory to search within.'
      )

    if not file_list:
      return {
          'status': 'success',
          'message': result_message,
          'result': '',
      }

    file_list = truncation.truncate_line_list(file_list)
    if len(file_list) > truncation.get_max_lines():
      result_message = (
          result_message
          or f'Result truncated to {truncation.get_max_lines()} matches.'
      )

    return {
        'status': 'success',
        'message': result_message,
        'result': '\n'.join(file_list),
    }

  except OSError as e:
    return {
        'status': 'failure',
        'message': f'System error while running find: {e!r}',
        'result': None,
    }


# tool_context should not be included in the docstring according to
# https://google.github.io/adk-docs/tools-custom/#tool-context.
# pylint: disable=g-doc-args
async def change_file_content_in_range(
    file_path: str,
    replace_start: int,
    replace_start_original_line: str,
    replace_end: int,
    replace_end_original_line: str,
    replace_lines: list[str],
    tool_context: ToolContext.ToolContext,
) -> dict[str, str | None]:
  """Change file content in range.

  Args:
    file_path: file path to change. Relative to root_dir.
    replace_start: start line number (start from 1).
    replace_start_original_line: original content at the start line.
    replace_end: end line number (inclusive).
    replace_end_original_line: original content at the end line.
    replace_lines: list of lines to replace.

  Returns:
    A dictionary with "status", "message" keys.
    "status" is 'success' if the operation was successful, 'failure'
    otherwise.
    "message" is the log, warning or error message from the operation.
  """
  root_dir = tool_context.state.get('root_dir', '')
  if root_dir:
    full_path = os.path.join(root_dir, file_path)
  else:
    full_path = file_path

  try:
    replace_start_index = replace_start - 1
    replace_end_index = replace_end - 1

    if replace_start_index < 0:
      raise ValueError(f'replace_start {replace_start} is less than 1')
    if replace_end_index < 0:
      raise ValueError(f'replace_end {replace_end} is less than 1')
    if replace_start_index > replace_end_index:
      raise ValueError(
          f'replace_start {replace_start} is greater than'
          f' replace_end {replace_end}'
      )

    with open(full_path, 'r', newline='') as file:
      lines = file.readlines()
      # file.newlines represents the newline character(s) used by the file.
      if isinstance(file.newlines, str):
        newline = file.newlines
      elif isinstance(file.newlines, tuple):
        newline = file.newlines[0]
      else:
        newline = '\n'

    if replace_end_index >= len(lines):
      raise ValueError(
          f'replace_end {replace_end} is greater than'
          f' total number of lines {len(lines)}'
      )

    if replace_end_index - replace_start_index + 1 > 10:
      raise ValueError(
          'Too big range to replace:'
          f' {replace_end_index - replace_start_index + 1} (should not be'
          ' greater than 10)'
      )

    new_lines = [line.rstrip() + newline for line in replace_lines]

    original_start_line = lines[replace_start_index].rstrip()
    original_end_line = lines[replace_end_index].rstrip()

    expected_start_line = replace_start_original_line.rstrip()
    expected_end_line = replace_end_original_line.rstrip()

    if original_start_line != expected_start_line:
      raise ValueError(
          f'replace_start_original_line "{expected_start_line}" does not match'
          f' with actual contents "{original_start_line}"'
      )
    if original_end_line != expected_end_line:
      raise ValueError(
          f'replace_end_original_line "{expected_end_line}" does'
          f' not match with actual contents "{original_end_line}"'
      )
    lines = (
        lines[:replace_start_index] + new_lines + lines[replace_end_index + 1 :]
    )

    with open(full_path, 'w') as file:
      file.writelines(lines)
  except Exception as error:  # pylint: disable=broad-exception-caught
    return {'status': 'failure', 'message': str(error)}

  return {'status': 'success', 'message': f'Changed {file_path}'}


# tool_context should not be included in the docstring according to
# https://google.github.io/adk-docs/tools-custom/#tool-context.
# pylint: disable=g-doc-args
async def read_file_hashline(
    file_path: str,
    *,
    start_line: int = 1,
    end_line: int | None = None,
    tool_context: ToolContext.ToolContext,
) -> dict[str, str | None]:
  """Reads a physical file segment and returns its content with hashline anchors.

  The returned content will be prefixed with hashline anchors (e.g.,
  "10#ab|line content")

  Args:
    file_path: Path to the file. Relative to root_dir.
    start_line: Optional 1-based starting line.
    end_line: Optional 1-based ending line.

  Returns:
    A dictionary with "status", "message", and "result" keys.
  """
  full_path, error = resolve_and_validate_path(file_path, tool_context)
  if error:
    logging.warning('%s is not a valid path: %s', file_path, error)
    return {'status': 'failure', 'message': error, 'result': None}

  try:
    with open(full_path, 'r', encoding='utf-8', errors='ignore') as f:  # pyrefly: ignore[no-matching-overload]
      content = f.read()
  except OSError as e:
    return {
        'status': 'failure',
        'message': f'Error reading file {full_path}: {e!r}',
        'result': None,
    }

  lines = content.splitlines(keepends=True)
  total_lines = len(lines)
  effective_start = start_line if start_line else 1
  effective_end = end_line if end_line else total_lines

  if effective_end - effective_start + 1 > truncation.get_max_lines():
    effective_end = effective_start + truncation.get_max_lines() - 1
    end_line = effective_end

  decorated = hashline.hashline_anchored(lines, start_line, end_line)

  message = f'Read {len(decorated)} lines with hashline anchors.'
  if total_lines > effective_end:
    message += (
        f' Output truncated to {truncation.get_max_lines()} lines to prevent'
        f' token exhaustion. Request start_line={effective_end + 1} to read'
        ' more.'
    )

  root_dir = tool_context.state.get('root_dir', os.getcwd())
  overlay_candidates = _find_overlay_candidates(root_dir, file_path)
  if overlay_candidates:
    candidates_str = ', '.join(overlay_candidates)
    message += (
        ' WARNING: This root file is shadowed by overlay file(s):'
        f' {candidates_str}. In overlay builds, the overlay directory'
        ' overrides the root AOSP directory.'
    )

  return {
      'status': 'success',
      'message': message,
      'result': ''.join(decorated),
  }


# tool_context should not be included in the docstring according to
# https://google.github.io/adk-docs/tools-custom/#tool-context.
# pylint: disable=g-doc-args
async def grep_file_hashline(
    file_path: str,
    *,
    pattern: str,
    case_insensitive: bool = False,
    max_matches: int = 0,
    tool_context: ToolContext.ToolContext,
) -> dict[str, str | None]:
  """Search file lines using regular expressions and yield decorated anchors.

  Args:
    file_path: Path to the file. Relative to root_dir.
    pattern: Regular expression match string (max 256 chars).
    case_insensitive: Perform case-insensitive lookup.
    max_matches: Maximum match count limit.

  Returns:
    Dictionary with status and matching result lines.
  """
  full_path, error = resolve_and_validate_path(file_path, tool_context)
  if error:
    logging.warning('%s is not a valid path: %s', file_path, error)
    return {'status': 'failure', 'message': error, 'result': None}

  try:
    with open(full_path, 'r', encoding='utf-8', errors='ignore') as f:  # pyrefly: ignore[no-matching-overload]
      content = f.read()
  except OSError as e:
    return {
        'status': 'failure',
        'message': f'Error reading file {full_path}: {e!r}',
        'result': None,
    }

  try:
    results = hashline.hashline_grep(
        content, pattern, case_insensitive, max_matches
    )
  except ValueError as e:
    return {'status': 'failure', 'message': str(e), 'result': None}

  message = f'Found {len(results)} match lines.'
  root_dir = tool_context.state.get('root_dir', os.getcwd())
  overlay_candidates = _find_overlay_candidates(root_dir, file_path)
  if overlay_candidates:
    candidates_str = ', '.join(overlay_candidates)
    message += (
        ' WARNING: This root file is shadowed by overlay file(s):'
        f' {candidates_str}. In overlay builds, the overlay directory'
        ' overrides the root AOSP directory.'
    )

  return {
      'status': 'success',
      'message': message,
      'result': ''.join(results),
  }


# tool_context should not be included in the docstring according to
# https://google.github.io/adk-docs/tools-custom/#tool-context.
# pylint: disable=g-doc-args
async def edit_file_hashline(
    file_path: str,
    *,
    edits: list[hashline_pydantic.HashlineEditSchema],
    tool_context: ToolContext.ToolContext,
) -> dict[str, str]:
  """Applies verified modifications to a physical file using hashline anchors.

  Args:
    file_path: Path to the file. Relative to root_dir.
    edits: A list of edit operations to apply atomically (Both start and end
      anchors are INCLUSIVE). - type: The type of edit: 'replace_range',
      'insert_after', 'delete_range'. - start_anchor: The starting anchor in the
      format "{line}#{hash}" (e.g. "10#ab"). - end_anchor: The ending anchor in
      the format "{line}#{hash}". Only required for ranges. - content: The text
      content to insert or use for replacement.

  Returns:
    A dictionary with "status" and "message" keys.
  """
  full_path, error = resolve_and_validate_path(file_path, tool_context)
  if error:
    logging.warning('%s is not a valid path: %s', file_path, error)
    return {'status': 'failure', 'message': error}

  root_dir = tool_context.state.get('root_dir', os.getcwd())
  overlay_candidates = _find_overlay_candidates(root_dir, file_path)
  if overlay_candidates:
    candidates_str = ', '.join(overlay_candidates)
    return {
        'status': 'failure',
        'message': (
            f'Error: Refusing to edit root file {file_path} because it is'
            f' shadowed by overlay file(s): {candidates_str}. Edits to the'
            ' root AOSP path are ignored by the overlay build; please edit'
            ' the overlay path directly.'
        ),
    }

  try:
    with open(full_path, 'r', encoding='utf-8', errors='ignore') as f:  # pyrefly: ignore[no-matching-overload]
      content = f.read()
  except OSError as e:
    return {
        'status': 'failure',
        'message': f'Error reading file {full_path}: {e!r}',
    }

  lines = content.splitlines(keepends=True)
  try:
    core_edits = []
    for e in edits:
      if isinstance(e, hashline_pydantic.HashlineEditSchema):
        core_edits.append(e.to_hashline_edit())
      else:
        core_edits.append(hashline.HashlineEdit.from_dict(dict(e)))
    new_lines = hashline.apply_hashline_edits(lines, core_edits)
    new_content = ''.join(new_lines)
  except ValueError as e:
    return {'status': 'failure', 'message': f'Validation failed: {e!r}'}

  try:
    with open(full_path, 'w', encoding='utf-8') as f:  # pyrefly: ignore[no-matching-overload]
      f.write(new_content)
  except OSError as e:
    return {
        'status': 'failure',
        'message': f'Failed to save file {full_path}: {e!r}',
    }

  return {
      'status': 'success',
      'message': f'Applied {len(edits)} hashline edits successfully.',
  }
