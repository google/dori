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

"""Utility functions for finding files with merge conflicts."""

import os

from absl import logging
import regex


# These regexes are using recursive matching to capture nested conflict blocks.
# So, it needs to use `regex` instead of `re`.
_GENERIC_CONFLICT_DEF = (
    r'(?(DEFINE)'
    r'(?<generic>^<{7}.*?$\n'
    r'(?:(?!^[<>]{7})[^\n]*\n|(?&generic))*'
    r'^>{7}.*?(?:\n|$)))'
)
CONFLICT_BLOCK_PATTERN = _GENERIC_CONFLICT_DEF + r'(?&generic)'
DIFF3_CONFLICT_BLOCK_PATTERN = (
    _GENERIC_CONFLICT_DEF
    + r'^<{7}.*?$\n'
    + r'(?:(?!^[<|=|>]{7})[^\n]*\n|(?&generic))*'
    + r'(?:^\|{7}.*?$\n'
    + r'(?:(?!^[<|=|>]{7})[^\n]*\n|(?&generic))*)?'
    + r'^={7}.*?$\n'
    + r'(?:(?!^[<|=|>]{7})[^\n]*\n|(?&generic))*'
    + r'^>{7}.*?(?:\n|$)'
)


def get_conflict_blocks(*, abs_file_path: str) -> list[str]:
  """Extracts merge conflict blocks from a file with absolute path."""
  try:
    with open(abs_file_path, 'r', encoding='utf-8', errors='ignore') as f:
      content = f.read()
      return regex.findall(
          CONFLICT_BLOCK_PATTERN, content, regex.MULTILINE | regex.DOTALL
      )
  except OSError:
    logging.exception('Could not read file: %s', abs_file_path)
  return []


def file_has_conflict(*, abs_file_path: str) -> bool:
  """Checks if a file at the given absolute path has any conflict markers."""
  try:
    with open(abs_file_path, 'r', encoding='utf-8', errors='ignore') as f:
      content = f.read()
      if regex.search(
          DIFF3_CONFLICT_BLOCK_PATTERN, content, regex.MULTILINE | regex.DOTALL
      ):
        return True
  except OSError:
    logging.exception('Could not read file: %s', abs_file_path)
  return False


def find_conflict_files(*, abs_path: str, recursive: bool) -> list[str]:
  """Finds files containing merge conflict markers within the specified path.

  Args:
    abs_path: The absolute path to start searching from.
      Can be a file or a directory.
    recursive: Whether to search recursively if abs_path is a directory.

  Returns:
    A list of absolute paths to files containing merge conflict markers.
  """
  files_to_check = []
  if os.path.isfile(abs_path):
    return [abs_path] if file_has_conflict(abs_file_path=abs_path) else []
  elif os.path.isdir(abs_path):
    if recursive:
      for dp, _, files in os.walk(abs_path):
        files_to_check.extend(os.path.join(dp, f)
                              for f in files
                              if not f.endswith('.origin'))
    else:
      for entry in os.scandir(abs_path):
        if entry.is_file() and not entry.path.endswith('.origin'):
          files_to_check.append(entry.path)

  return [f for f in files_to_check
          if file_has_conflict(abs_file_path=f)]

