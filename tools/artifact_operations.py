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

"""Tools for interacting with artifacts."""

import logging
import os
import re
import shutil

from google.adk.agents import context as Context
from google.adk.tools import tool_context as ToolContext
from google.genai import types as genai_types
import regex

import hashline
from hashline import pydantic as hashline_pydantic
from utils import conflict
from utils import truncation

DEFAULT_TRUNCATION_MARGIN = 50
EMPTY_ARTIFACT_CONTENT = '__EMPTY_ARTIFACT__'
_CONFLICT_BLOCK_REGEX = regex.compile(
    conflict.CONFLICT_BLOCK_PATTERN,
    regex.MULTILINE | regex.DOTALL,
)


async def get_artifact_content(
    key: str,
    context: Context.Context,
) -> str:
  """Load the artifact with the key and return its content as string.

  Args:
      key: The key of the artifact to load.
      context: The context to use.

  Returns:
      The content of the artifact as a string.

  Raises:
      ValueError: If loading the artifact fails.
  """
  artifact = await context.load_artifact(key)
  if artifact is None:
    raise ValueError(f'Load artifact {key} failed: not found.')

  if artifact.inline_data and artifact.inline_data.data is not None:
    content = artifact.inline_data.data.decode('utf-8')
    return '' if content == EMPTY_ARTIFACT_CONTENT else content

  raise ValueError(f'Load artifact {key} failed.')


async def set_artifact_content(
    key: str,
    content: str,
    context: Context.Context,
) -> None:
  """Save the content to the artifact with the key.

  This is a shared utility used by other tools functions to save content
  directly.

  Args:
      key: The key of the artifact to save.
      content: The content to save.
      context: The context to use.
  """
  if not content:
    content = EMPTY_ARTIFACT_CONTENT
  await context.save_artifact(
      key,
      genai_types.Part(
          inline_data=genai_types.Blob(
              data=content.encode('utf-8'), mime_type='text/plain'
          )
      ),
  )


async def read_file_to_artifact(
    file_path: str,
    artifact_key: str,
    context: Context.Context,
) -> str:
  """Reads a physical file and stores it in the artifact service.

  Args:
    file_path: The absolute path to the file to read.
    artifact_key: The key (i.e. relative path to root_dir) of the artifact to
      store the file content in.
    context: The context to use.

  Returns:
    The content of the file as a string.
  """
  if not os.path.isabs(file_path):
    raise ValueError('File path must be an absolute path.')

  try:
    with open(file_path, 'r', encoding='utf-8') as f:
      file_content = f.read()
    await set_artifact_content(
        key=artifact_key,
        content=file_content,
        context=context,
    )
    return file_content
  except (OSError, UnicodeDecodeError) as e:
    logging.warning('Failed to read file: %s. Error: %s', file_path, e)
    raise


async def store_artifact_to_file(
    artifact_key: str,
    file_path: str,
    context: Context.Context,
) -> None:
  """Writes an artifact's content back to the physical file system.

  Args:
    artifact_key: The key (i.e. relative path to root_dir) of the artifact to
      read the content from.
    file_path: The absolute path to the file to write the content to.
    context: The context to use.

  Raises:
    ValueError: If the file path is not an absolute path.
    OSError: If there is an error writing the file.
  """
  if not os.path.isabs(file_path):
    raise ValueError('File path must be an absolute path.')

  try:
    content = await get_artifact_content(
        key=artifact_key,
        context=context,
    )
    with open(file_path, 'w', encoding='utf-8') as f:
      f.write(content)
  except (ValueError, OSError) as e:
    logging.warning(
        'Failed to store artifact %s to %s: %s', artifact_key, file_path, e
    )
    raise


# tool_context should not be included in the docstring according to
# https://google.github.io/adk-docs/tools-custom/#tool-context.
# pylint: disable=g-doc-args
async def load_text_artifact(
    key: str,
    tool_context: ToolContext.ToolContext,
) -> dict[str, str | None]:
  """Load the artifact with the key.

  Args:
      key: The key of the artifact to load.

  Returns:
      A dictionary with 'status', 'message', 'result' keys.
      'status' is 'success' if the operation was successful, 'failure'
      otherwise.
      'message' is the log, warning or error message from the operation.
      'result' is the content of the artifact.
  """
  try:
    content = await get_artifact_content(key, tool_context)
    return {
        'status': 'success',
        'message': None,
        'result': content,
    }
  except ValueError as e:
    return {
        'status': 'failure',
        'message': str(e),
        'result': None,
    }


# tool_context should not be included in the docstring according to
# https://google.github.io/adk-docs/tools-custom/#tool-context.
# pylint: disable=g-doc-args
async def replace_file_content(
    artifact_key: str,
    *,
    old_string: str,
    new_string: str,
    tool_context: ToolContext.ToolContext,
) -> dict[str, str]:
  """Edit the file in the artifact.

  It will replace the first occurrence of the old string with the new string.

  Args:
      artifact_key: The key of the artifact to be modified, which should be
          the conflict file path relative to root_dir.
      old_string: The old string to replace.
      new_string: The new string to replace with.

  Returns:
      A dictionary with "status", "message" keys.
      "status" is 'success' if the operation was successful, 'failure'
      otherwise.
      "message" is the log, warning or error message from the operation.
  """
  try:
    file_content = await get_artifact_content(artifact_key, tool_context)
  except ValueError as e:
    return {
        'status': 'failure',
        'message': str(e),
    }

  if old_string not in file_content:
    return {
        'status': 'failure',
        'message': (
            f'Old string {old_string!r} not found'
            f'in file {artifact_key}'
        ),
    }
  updated_content = file_content.replace(old_string, new_string, 1)
  try:
    await set_artifact_content(artifact_key, updated_content, tool_context)
  except ValueError as e:
    logging.warning(
        'Failed to save artifact for file: %s', artifact_key, exc_info=True
    )
    return {
        'status': 'failure',
        'message': f'Failed to save artifact: {e!r}',
    }
  return {
      'status': 'success',
      'message': f'Edit artifact: {artifact_key}',
  }


# tool_context should not be included in the docstring according to
# https://google.github.io/adk-docs/tools-custom/#tool-context.
# pylint: disable=g-doc-args
async def resolve_conflict_block(
    artifact_key: str,
    *,
    conflict_block: str,
    resolved_content: str,
    tool_context: ToolContext.ToolContext,
) -> dict[str, str]:
  """Resolve a single conflict block in the artifact.

  This tool helps enforce trailing newline constraints and is specifically
  designed for replacing a conflict block with its respective resolution.

  Args:
      artifact_key: The key of the artifact to be modified, which should be
          the conflict file path relative to root_dir.
      conflict_block: The exact unchanged string of the raw conflict block.
      resolved_content: The new string to replace the conflict block with. It
        should not contain any conflict markers.

  Returns:
      A dictionary with "status", "message" keys.
      "status" is 'success' if the operation was successful, 'failure'
      otherwise.
      "message" is the log, warning or error message from the operation.
  """
  conflict_pattern = re.compile(r'^(<{7}|={7}|>{7}|\|{7})', re.MULTILINE)

  if conflict_pattern.search(resolved_content):
    return {
        'status': 'failure',
        'message': 'Resolved content contains conflict markers.',
    }

  if resolved_content:
    if conflict_block.endswith('\n') and not resolved_content.endswith('\n'):
      resolved_content += '\n'
    elif not conflict_block.endswith('\n') and resolved_content.endswith('\n'):
      # This situation only happens when the conflict is at the end of the file.
      # Thus, We use rstrip to remove all redundant trailing newlines.
      resolved_content = resolved_content.rstrip('\n')

  return await replace_file_content(
      artifact_key=artifact_key,
      old_string=conflict_block,
      new_string=resolved_content,
      tool_context=tool_context,
  )


# tool_context should not be included in the docstring according to
# https://google.github.io/adk-docs/tools-custom/#tool-context.
# pylint: disable=g-doc-args
async def validate_conflict_markers_in_artifact(
    artifact_key: str,
    tool_context: ToolContext.ToolContext,
) -> dict[str, str | None]:
  """Validate the artifact contains any conflict markers.

  It will check if the artifact contains any diff3 conflict markers.

  Args:
      artifact_key: The key of the artifact to be modified, which should be
          the conflict file path relative to root_dir.

  Returns:
      A dictionary with "status", "message" keys.
      "status" is 'success' if the operation was successful, 'failure'
      otherwise.
      "message" is the log, warning or error message from the operation.
      "result" is whether the artifact contains any conflict markers.
  """
  try:
    file_content = await get_artifact_content(artifact_key, tool_context)
  except ValueError as e:
    return {
        'status': 'failure',
        'message': f'Failed to load artifact: {e!r}',
        'result': None,
    }

  conflict_pattern = re.compile(r'^(<{7}|={7}|>{7}|\|{7})', re.MULTILINE)
  if conflict_pattern.search(file_content):
    return {
        'status': 'success',
        'message': f'Conflict markers found in artifact {artifact_key}.',
        'result': 'True',
    }
  return {
      'status': 'success',
      'message': f'No conflict markers found in artifact {artifact_key}.',
      'result': 'False',
  }


def backup_file(
    file_path: str,
    backup_path: str | None = None,
) -> dict[str, str]:
  """Backup a file using the file_path.

  Args:
      file_path: Absolute path to the file to backup.
      backup_path: Optional absolute path for the backup file. If None,
        a default path based on file_path is used.

  Returns:
      A dictionary with "status", "message" keys.
      "status" is 'success' if the operation was successful, 'failure'
      otherwise.
      "message" is the log, warning or error message from the operation.
  """
  if (not os.path.isabs(file_path) or
      (backup_path and not os.path.isabs(backup_path))):
    raise ValueError('Input paths must be an absolute path.')

  if backup_path is None:
    backup_path = file_path + '.origin'

  try:
    shutil.copyfile(file_path, backup_path)
  except OSError as e:
    logging.warning('Failed to backup file: %s, error: %s', file_path, e
                    , exc_info=True)
    return {
        'status': 'failure',
        'message': f'Failed to backup file: {file_path}, error: {e!r}',
    }

  return {
      'status': 'success',
      'message': f'Backup file {file_path} to {backup_path}',
  }


# tool_context should not be included in the docstring according to
# https://google.github.io/adk-docs/tools-custom/#tool-context.
# pylint: disable=g-doc-args
async def read_artifact_hashline(
    artifact_key: str,
    *,
    start_line: int = 1,
    end_line: int | None = None,
    tool_context: ToolContext.ToolContext,
) -> dict[str, str | None]:
  """Reads a managed ADK artifact and returns its content with hashline anchors.

  Args:
    artifact_key: The unique identifier/path of the ADK artifact.
    start_line: Optional 1-based starting line.
    end_line: Optional 1-based ending line.

  Returns:
    A dictionary with "status", "message", and "result" keys.
  """
  try:
    content = await get_artifact_content(artifact_key, tool_context)
  except ValueError as e:
    return {
        'status': 'failure',
        'message': f'Failed to load artifact: {e!r}',
        'result': None,
    }

  lines = content.splitlines(keepends=True)
  total_lines = len(lines)
  effective_start = start_line
  effective_end = end_line if end_line is not None else total_lines

  if effective_end - effective_start + 1 > truncation.get_max_lines():
    return {
        'status': 'failure',
        'message': (
            f'Requested range of {effective_end - effective_start} lines'
            ' exceeds the maximum allowed range of'
            f' {truncation.get_max_lines()} lines. Please request a smaller'
            ' window (e.g., +/- 50 lines) around the anchors you need.'
        ),
        'result': None,
    }

  decorated = hashline.hashline_anchored(lines, start_line, end_line)

  message = f'Read {len(decorated)} lines with hashline anchors.'
  return {
      'status': 'success',
      'message': message,
      'result': ''.join(decorated),
  }


# tool_context should not be included in the docstring according to
# https://google.github.io/adk-docs/tools-custom/#tool-context.
# pylint: disable=g-doc-args
async def grep_artifact_hashline(
    artifact_key: str,
    *,
    pattern: str,
    case_insensitive: bool = False,
    max_matches: int = 0,
    tool_context: ToolContext.ToolContext,
) -> dict[str, str | None]:
  """Search artifact lines using regular expressions and yield decorated anchors.

  Args:
    artifact_key: The target ADK artifact (relative file path to root_dir).
    pattern: Regular expression match string (max 256 chars).
    case_insensitive: Perform case-insensitive lookup.
    max_matches: Maximum match count limit.

  Returns:
    Dictionary with status and matching result lines.
  """
  try:
    content = await get_artifact_content(artifact_key, tool_context)
  except ValueError as e:
    return {
        'status': 'failure',
        'message': f'Failed to load artifact: {e!r}',
        'result': None,
    }

  try:
    results = hashline.hashline_grep(
        content, pattern, case_insensitive, max_matches
    )
  except ValueError as e:
    return {'status': 'failure', 'message': str(e), 'result': None}

  return {
      'status': 'success',
      'message': f'Found {len(results)} match lines.',
      'result': ''.join(results),
  }


# tool_context should not be included in the docstring according to
# https://google.github.io/adk-docs/tools-custom/#tool-context.
# pylint: disable=g-doc-args
async def edit_artifact_hashline(
    artifact_key: str,
    *,
    edits: list[hashline_pydantic.HashlineEditSchema],
    tool_context: ToolContext.ToolContext,
) -> dict[str, str]:
  """Applies verified modifications to an ADK artifact using anchors.

  Args:
    artifact_key: The target ADK artifact (relative file path to root_dir).
    edits: A list of edit operations to apply atomically (Both start and end
      anchors are INCLUSIVE). - type: The type of edit: 'replace_range',
      'insert_after', 'delete_range'. - start_anchor: The starting anchor in the
      format "{line}#{hash}" (e.g. "10#ab"). - end_anchor: The ending anchor in
      the format "{line}#{hash}". Only required for ranges. - content: The text
      content to insert or use for replacement.

  Returns:
    A dictionary with "status" and "message" keys.
  """
  try:
    content = await get_artifact_content(artifact_key, tool_context)
  except ValueError as e:
    return {'status': 'failure', 'message': f'Failed to load artifact: {e!r}'}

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
    await set_artifact_content(artifact_key, new_content, tool_context)
  except ValueError as e:
    return {'status': 'failure', 'message': f'Failed to save artifact: {e!r}'}

  return {
      'status': 'success',
      'message': f'Applied {len(edits)} hashline edits successfully.',
  }


# tool_context should not be included in the docstring according to
# https://google.github.io/adk-docs/tools-custom/#tool-context.
# pylint: disable=g-doc-args
async def get_first_conflict_metadata(
    artifact_key: str,
    tool_context: ToolContext.ToolContext | None = None,
) -> dict[str, str | dict[str, int]]:
  """Gets file size and scale of the first conflict block.

  Use this tool FIRST to assess the file scale and decide on a strategy.

  Args:
    artifact_key: The target ADK artifact (relative file path to root_dir).

  Returns:
    A dictionary with status, message, and a nested 'result' dict containing:
      - total_lines: Total lines in the file.
      - conflict_blocks_count: Total number of conflict blocks.
      - first_conflict_size: Total lines in the first conflict block.
  """
  try:
    content = await get_artifact_content(artifact_key, tool_context)  # pyrefly: ignore[bad-argument-type]
  except ValueError as e:
    return {'status': 'failure', 'message': f'Failed to load artifact: {e!r}'}

  total_lines = content.count('\n') + 1

  matches = list(_CONFLICT_BLOCK_REGEX.finditer(content))
  count = len(matches)

  if count == 0:
    return {
        'status': 'success',
        'message': 'No conflict markers found.',
        'result': {
            'total_lines': total_lines,
            'conflict_blocks_count': 0,
            'first_conflict_size': 0,
        },
    }

  first_match = matches[0]
  first_conflict_size = len(first_match.group(0).splitlines())

  return {
      'status': 'success',
      'message': f'Found {count} conflict blocks.',
      'result': {
          'total_lines': total_lines,
          'conflict_blocks_count': count,
          'first_conflict_size': first_conflict_size,
      },
  }


# tool_context should not be included in the docstring according to
# https://google.github.io/adk-docs/tools-custom/#tool-context.
# pylint: disable=g-doc-args
async def get_first_conflict_block_hashline(
    artifact_key: str,
    tool_context: ToolContext.ToolContext | None = None,
) -> dict[str, str | None]:
  """Returns the content of the first conflict block with hashlines.

  Large blocks are auto-truncated into a 'Skeleton View' around markers
  (preserving 50 lines around <<<<<<<, |||||||, =======, and >>>>>>>).
  Omitted segments are marked with '[... Omitted X lines ...]'.
  Use visible line anchors to deduce omitted ranges.

  Args:
    artifact_key: The target ADK artifact (relative file path to root_dir).

  Returns:
    A dictionary with status and the (potentially truncated) block content in
    'result'.
  """
  try:
    content = await get_artifact_content(artifact_key, tool_context)  # pyrefly: ignore[bad-argument-type]
  except ValueError as e:
    return {
        'status': 'failure',
        'message': f'Failed to load artifact: {e!r}',
        'result': None,
    }

  match = _CONFLICT_BLOCK_REGEX.search(content)
  if not match:
    return {
        'status': 'success',
        'message': 'No conflict blocks found.',
        'result': None,
    }

  lines = content.splitlines(keepends=True)
  start_char = match.start()
  start_line_idx = content[:start_char].count('\n')

  match_lines = match.group(0).splitlines(keepends=True)
  decorated_lines = hashline.hashline_anchored(
      lines,
      start_line=start_line_idx + 1,
      end_line=start_line_idx + len(match_lines) + 1,
  )

  def find_outer_conflict_markers() -> list[int]:
    indices = []
    depth = 0
    for i, l in enumerate(decorated_lines):
      content_part = l.partition('|')[2]
      if content_part.startswith('<<<<<<<'):
        depth += 1
        if depth == 1:
          indices.append(i)
      elif (
          depth == 1
          and content_part.startswith('|||||||')
          or content_part.startswith('=======')
      ):
        indices.append(i)
      elif content_part.startswith('>>>>>>>'):
        if depth == 1:
          indices.append(i)
        depth -= 1
    return indices

  outer_indices = find_outer_conflict_markers()
  new_lines, is_truncated = truncation.truncate_with_context(
      decorated_lines,
      patterns=[],
      margin=DEFAULT_TRUNCATION_MARGIN,
      landmark_indices=outer_indices,
  )

  message = (
      'Found large conflict block. Returning skeleton view.'
      if is_truncated
      else 'Found conflict block.'
  )

  return {
      'status': 'success',
      'message': message,
      'result': ''.join(new_lines),
  }


# tool_context should not be included in the docstring according to
# https://google.github.io/adk-docs/tools-custom/#tool-context.
# pylint: disable=g-doc-args
async def resolve_conflict_hashline(
    artifact_key: str,
    *,
    edits: list[hashline_pydantic.HashlineEditSchema],
    tool_context: ToolContext.ToolContext,
) -> dict[str, str | None]:
  r"""Applies conflict resolution edits and returns the next conflict block.

  This tool applies a series of anchored edits to resolve a conflict block.
  It is designed to be used by an agent to resolve conflicts iteratively.

  Args:
    artifact_key: The unique identifier/path of the ADK artifact.
    edits: A list of edit operations to apply atomically. Both start and end
      anchors are INCLUSIVE. Each edit object in the list must contain: -
      **type**: The operation to perform ('replace_range', 'insert_after',
      'delete_range'). - **start_anchor**: The starting anchor in the format
      "{line}#{hash}" (e.g., "10#ab"). - **end_anchor**: The ending anchor in
      the format "{line}#{hash}" (required for ranges). - **content**: The text
      content to insert or use for replacement.  **Critical Behavior Notes for
      the Agent:** 1. **Newline Handling**: The tool automatically ensures that
      your `content` ends with at least one newline (`\n`). If you intend to
      leave a blank line after your resolved content, you MUST provide two
      newlines at the end of your content (e.g., `"Code...\n\n"`). 2.
      **`insert_after` Behavior**: The content will be inserted *below* the line
      specified by the `start_anchor`. For example, if you insert after line 10,
      your new content will start on line 11. 3. **Overlapping Edits
      Forbidden**: NEVER issue multiple edits whose start to end line ranges
      overlap or share the exact same `start_anchor`! Group multiline
      modifications at a specific location into a single comprehensive string
      payload!

  Returns:
    A dictionary with keys:
    - status: "success" or "failure"
    - message: A summary of the operation
    - next_conflict_block: The content of the next conflict block in the file,
      or None if finished.
  """
  try:
    parsed_edits = []
    for e in edits:
      if isinstance(e, hashline_pydantic.HashlineEditSchema):
        parsed_edits.append(e)
      else:
        payload = dict(e)
        parsed_edits.append(hashline_pydantic.HashlineEditSchema(**payload))
  except Exception as e:  # pylint: disable=broad-except
    return {'status': 'failure', 'message': f'Invalid edit format: {e!r}'}

  edit_result = await edit_artifact_hashline(
      artifact_key=artifact_key, edits=parsed_edits, tool_context=tool_context
  )
  if edit_result['status'] != 'success':
    return edit_result  # pyrefly: ignore[bad-return]

  conflict_result = await get_first_conflict_block_hashline(
      artifact_key=artifact_key, tool_context=tool_context
  )

  return {
      'status': 'success',
      'message': edit_result['message'],
      'next_conflict_block': conflict_result.get('result'),
  }
