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

"""Utility for truncating long tool outputs to prevent token overflow."""

import re

_MAX_OUTPUT_LINES = 300
_MAX_LINE_WIDTH = 512
_TRUNCATED_MESSAGE = '... truncated due to size'


def get_max_lines() -> int:
  """Returns the maximum number of lines allowed before truncation."""
  return _MAX_OUTPUT_LINES


def get_max_line_width() -> int:
  """Returns the maximum width of a single line allowed before truncation."""
  return _MAX_LINE_WIDTH


def truncate_text(text: str) -> str:
  """Truncates a string if it exceeds line or width limits."""
  if not text:
    return text
  # Use split('\n') instead of splitlines() to preserve trailing empty lines
  lines = text.split('\n')
  truncated_lines = _truncate_lines(lines)
  return '\n'.join(truncated_lines)


def truncate_line_list(lines: list[str]) -> list[str]:
  """Truncates a list of strings if it exceeds line or width limits."""
  return _truncate_lines(lines)


def _truncate_lines(lines: list[str]) -> list[str]:
  """Internal helper to truncate a list of lines."""
  result = [
      line[:_MAX_LINE_WIDTH] + '...'
      if len(line) > _MAX_LINE_WIDTH
      else line
      for line in lines[:_MAX_OUTPUT_LINES]
  ]
  if len(lines) > _MAX_OUTPUT_LINES:
    result.append(_TRUNCATED_MESSAGE)
  return result


def format_omitted_marker(count: int) -> str:
  """Formats the message for omitted lines."""
  return f'[... Omitted {count} lines ...]\n'


def truncate_with_context(
    lines: list[str],
    patterns: list[str | re.Pattern[str]],
    margin: int,
    *,
    find_all: bool = False,
    require_all_patterns: bool = True,
    landmark_indices: list[int] | None = None,
) -> tuple[list[str], bool]:
  """Truncates a large text file into a skeleton view around key landmarks.

  Locates specific pattern landmarks in the string list and preserves only the
  surrounding context lines, replacing large intermediate gaps with clear
  summary placeholders.

  Args:
    lines: The full list of lines representing the file or text buffer.
    patterns: A list of substrings or compiled regular expressions to locate.
    margin: The number of surrounding context lines to preserve before and after
      each located landmark.
    find_all: If True, collects and preserves context intervals for every
      occurrence of each pattern throughout the file. If False, breaks and
      isolates context only around the first found occurrence of each pattern.
    require_all_patterns: If True, enforces that all specified patterns must be
      found for truncation to occur; if any are missing, the original full line
      list is returned. If False, extracts context for whichever patterns are
      successfully located.
    landmark_indices: Optional pre-computed list of line indices to use as
      landmarks. If provided, regex pattern searching is skipped.

  Returns:
    A tuple containing the truncated skeleton line list and a boolean flag
    indicating whether any lines were omitted/truncated.
  """
  if not lines or margin < 0:
    return lines, False
  if landmark_indices is None and not patterns:
    return lines, False

  if landmark_indices is None:
    landmark_indices = []
    for pattern in patterns:
      pattern_found = False
      for idx, line in enumerate(lines):
        if isinstance(pattern, re.Pattern):
          if pattern.search(line):
            landmark_indices.append(idx)
            pattern_found = True
            if not find_all:
              break
        else:
          if pattern in line:
            landmark_indices.append(idx)
            pattern_found = True
            if not find_all:
              break
      if not pattern_found and require_all_patterns:
        return lines, False

  if not landmark_indices:
    return lines, False

  def _merge_intervals(
      intervals: list[tuple[int, int]],
  ) -> list[tuple[int, int]]:
    sorted_intervals = sorted(intervals)
    merged = [sorted_intervals[0]]
    for start, end in sorted_intervals[1:]:
      prev_start, prev_end = merged[-1]
      if start <= prev_end:
        merged[-1] = (prev_start, max(prev_end, end))
      else:
        merged.append((start, end))
    return merged

  context_intervals = [
      (max(0, idx - margin), min(len(lines), idx + margin + 1))
      for idx in landmark_indices
  ]
  merged_intervals = _merge_intervals(context_intervals)

  result = []
  has_gap = False
  last_end = 0
  for start, end in merged_intervals:
    if start > last_end:
      result.append(format_omitted_marker(start - last_end))
      has_gap = True
    result.extend(lines[start:end])
    last_end = end

  if last_end < len(lines):
    result.append(format_omitted_marker(len(lines) - last_end))
    has_gap = True

  return result, has_gap
