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

"""Utility functions for handling extra prompts."""

from absl import logging

# Maximum allowed length for extra prompt to prevent token exceeding error.
MAX_EXTRA_PROMPT_LENGTH = 50000
_FILE_DELIMITER_PREFIX = '=========='


def _truncate_extra_prompt(content: str, max_length: int) -> str:
  """Truncates an oversized extra prompt while preserving key sections.

  Preserves the head (error message and initial instructions), any file path
  delimiter lines from the omitted middle section, and the tail (causal commit
  diffs and trailing instructions).

  Args:
      content: The full raw content of the extra prompt file.
      max_length: The maximum target character budget for the head and tail.

  Returns:
      The truncated extra prompt string containing head, file headers, and tail.
  """
  head_len = max_length // 2
  tail_len = max_length - head_len
  head = content[:head_len]
  middle = content[head_len : len(content) - tail_len]
  tail = content[len(content) - tail_len :]

  omitted_file_headers = [
      line
      for line in middle.splitlines()
      if line.startswith(_FILE_DELIMITER_PREFIX)
      and len(line) > len(_FILE_DELIMITER_PREFIX)
  ]
  headers_note = ''
  if omitted_file_headers:
    headers_joined = '\n'.join(omitted_file_headers)
    headers_note = (
        f'\nPre-selected file paths in omitted section:\n{headers_joined}\n'
    )

  omitted_chars = len(middle)
  truncation_notice = (
      f'\n... [Truncated {omitted_chars} characters of pre-selected file'
      ' contents to fit prompt limit.'
      f'{headers_note}] ...\n'
  )
  return f'{head}{truncation_notice}{tail}'


def read_extra_prompt(file_path: str) -> str:
  """Reads and returns the content of the specified input file.

  If the file content exceeds MAX_EXTRA_PROMPT_LENGTH, it logs a warning and
  truncates the middle section while preserving the beginning (error summary
  and instructions), pre-selected file path headers, and the end (culprit
  commit diffs).

  Args:
      file_path: The path to the input file.

  Returns:
      The content of the file as a string (truncated if oversized), or an empty
      string if the file cannot be read.
  """
  if not file_path:
    return ''
  try:
    with open(file_path, 'r') as f:
      content = f.read()

      if len(content) > MAX_EXTRA_PROMPT_LENGTH:
        logging.warning(
            'Extra prompt file %s is too large (%d > %d), truncating middle.',
            file_path,
            len(content),
            MAX_EXTRA_PROMPT_LENGTH,
        )
        return _truncate_extra_prompt(content, MAX_EXTRA_PROMPT_LENGTH)

      return content
  except FileNotFoundError:
    logging.error('Input file not found: %s', file_path)
  except Exception as e:  # pylint: disable=broad-exception-caught
    logging.exception('Error reading input file %s: %s', file_path, e)

  return ''
