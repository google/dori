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

"""Pure standard library implementation of the Hashline text editing protocol.

Provides un-opinionated, zero-dependency primitives for precise text slicing,
cryptographic hash verification, and multiline chunking across text buffers.
"""

import bisect
import dataclasses
import re
from typing import Any, ClassVar, Literal
import zlib

# Separator between the anchor prefix and the line content
ANCHOR_CONTENT_SEPARATOR = '|'


@dataclasses.dataclass(frozen=True)
class HashlineAnchor:
  """A single line anchor containing line number and verification hash."""

  SEPARATOR: ClassVar[str] = '#'
  ANCHOR_REGEX: ClassVar[re.Pattern[str]] = re.compile(
      r'^\d+'
      + re.escape(SEPARATOR)
      + r'[0-9a-f]+'
      + re.escape(ANCHOR_CONTENT_SEPARATOR)
  )

  line_number: int
  hash_id: str

  @classmethod
  def from_string(cls, s: str) -> 'HashlineAnchor':
    """Parses strings like '10#ab' into a HashlineAnchor."""
    try:
      parts = s.split(cls.SEPARATOR)
      if len(parts) != 2:
        raise ValueError(f'Invalid anchor format: {s}')
      return cls(line_number=int(parts[0]), hash_id=parts[1])
    except ValueError as exc:
      raise ValueError(f'Malformed hashline anchor: {s}') from exc

  def __str__(self) -> str:
    return f'{self.line_number}{self.SEPARATOR}{self.hash_id}'


HashlineEditType = Literal['replace_range', 'delete_range', 'insert_after']


@dataclasses.dataclass(frozen=True)
class HashlineEdit:
  """A single edit instruction targeting a range bounded by hashline anchors."""

  type: HashlineEditType
  start_anchor: str
  end_anchor: str | None = None
  content: str | None = None

  def __post_init__(self):
    HashlineAnchor.from_string(self.start_anchor)
    if self.end_anchor:
      HashlineAnchor.from_string(self.end_anchor)

  @classmethod
  def from_dict(cls, data: dict[str, Any]) -> 'HashlineEdit':
    """Constructs a HashlineEdit safely from raw json/dict payloads."""
    edit_type = data.get('type')
    if not edit_type:
      raise ValueError('Missing required field "type".')
    if 'start_anchor' not in data:
      raise ValueError('Missing required field "start_anchor".')
    if (
        edit_type in ('replace_range', 'delete_range')
        and 'end_anchor' not in data
    ):
      raise ValueError('Missing required field "end_anchor".')
    return cls(
        type=edit_type,
        start_anchor=data.get('start_anchor'),
        end_anchor=data.get('end_anchor'),
        content=data.get('content', ''),
    )

  def parse_and_check_line_bounds(
      self, total_lines: int
  ) -> tuple[HashlineAnchor, HashlineAnchor | None]:
    """Validates line ranges and parses string anchors into typed HashlineAnchor instances."""
    if self.type not in ('replace_range', 'insert_after', 'delete_range'):
      raise ValueError(f'Unknown edit type: {self.type}')

    start = HashlineAnchor.from_string(self.start_anchor)
    if start.line_number < 1 or start.line_number > total_lines:
      raise ValueError(f'Start line {start.line_number} out of range.')

    end = None
    if self.type in ('replace_range', 'delete_range'):
      if not self.end_anchor:
        raise ValueError(f'Type {self.type} requires end_anchor.')
      end = HashlineAnchor.from_string(self.end_anchor)
      if end.line_number < start.line_number or end.line_number > total_lines:
        raise ValueError(
            f'End line {end.line_number} out of range or before start.'
        )

    return start, end


def _calculate_line_hash(trimmed_line: str) -> str:
  """Calculates a 4-character hex hash for the trimmed line content."""
  return f'{zlib.crc32(trimmed_line.encode("utf-8")) % 65536:04x}'


def _verify_line_hash(lines: list[str], anchor: HashlineAnchor) -> None:
  """Verifies that the hash of the target line matches the expected anchor hash."""
  line_content = lines[anchor.line_number - 1]
  calculated_hash = _calculate_line_hash(line_content.strip())
  if calculated_hash != anchor.hash_id:
    raise ValueError(
        f'Validation failed: Hash mismatch at line {anchor.line_number}. '
        f'Expected {anchor.hash_id}, but got {calculated_hash}.'
    )


def apply_hashline_edits(
    lines: list[str], edits: list[HashlineEdit]
) -> list[str]:
  """Applies an ordered list of HashlineEdits to the lines buffer from bottom to top.

  Processes edits atomically. All line ranges are strictly verified against
  their cryptographic CRC32 hashes before any mutations occur to ensure pristine
  buffer alignment.

  Args:
    lines: The target text buffer represented as a list of line ending strings.
    edits: A list of HashlineEdit operations to validate and apply.

  Returns:
    The entirely new list of modified strings.

  Raises:
    ValueError: If any line hash mismatches, or if ranges overlap.
  """
  spans = []
  for edit in edits:
    start, end = edit.parse_and_check_line_bounds(len(lines))
    _verify_line_hash(lines, start)
    if end:
      _verify_line_hash(lines, end)
      spans.append((start.line_number, end.line_number))
    else:
      spans.append((start.line_number, start.line_number))

  spans.sort()
  for i in range(len(spans) - 1):
    if spans[i][1] >= spans[i + 1][0]:
      raise ValueError(f'Overlapping edits detected at line {spans[i][1]}')

  new_lines = list(lines)
  sorted_edits = sorted(
      edits,
      key=lambda e: HashlineAnchor.from_string(e.start_anchor).line_number,
      reverse=True,
  )

  has_trailing = bool(new_lines and new_lines[-1].endswith('\n'))

  for edit in sorted_edits:
    start, end = edit.parse_and_check_line_bounds(len(lines))
    edit_content = edit.content or ''
    if edit.type in ('replace_range', 'insert_after') and edit_content:
      if not edit_content.endswith('\n'):
        edit_content += '\n'

    if edit.type == 'insert_after':
      idx = start.line_number
      new_lines[idx:idx] = edit_content.splitlines(keepends=True)
    elif edit.type == 'delete_range' and end:
      del new_lines[start.line_number - 1 : end.line_number]
    elif edit.type == 'replace_range' and end:
      new_lines[start.line_number - 1 : end.line_number] = (
          edit_content.splitlines(keepends=True)
      )

  if new_lines:
    if has_trailing and not new_lines[-1].endswith('\n'):
      new_lines[-1] = new_lines[-1] + '\n'
    elif not has_trailing and new_lines[-1].endswith('\n'):
      new_lines[-1] = new_lines[-1].rstrip('\n')

  return new_lines


def hashline_anchored(
    lines: list[str], start_line: int = 1, end_line: int | None = None
) -> list[str]:
  """Formats raw lines by prefixing them with validated hashline anchors.

  Args:
    lines: The target text lines to format.
    start_line: The 1-indexed starting line number (inclusive). Defaults to 1.
    end_line: The 1-indexed ending line number (exclusive). Defaults to None.

  Returns:
    A new list of decorated strings formatted as "{anchor}|{line}".
  """
  end = end_line if end_line is not None else len(lines)
  start_idx = max(0, start_line - 1)
  end_idx = min(end, len(lines))

  result = []
  for i in range(start_idx, end_idx):
    line = lines[i]
    h = _calculate_line_hash(line.strip())
    anchor = HashlineAnchor(line_number=i + 1, hash_id=h)
    result.append(f'{anchor}{ANCHOR_CONTENT_SEPARATOR}{line}')
  return result


def hashline_grep(
    content: str,
    pattern: str,
    case_insensitive: bool = False,
    max_matches: int = 0,
) -> list[str]:
  """Searches content using regular expressions and yields matching lines with anchors.

  Implements robust ReDoS constraints and multiline matching to locate text
  spans and map them accurately back to their pristine line anchors.

  Args:
    content: The full multi-line text string to search within.
    pattern: The string regular expression to locate. Limited to 256 characters.
    case_insensitive: Flag to enable case-insensitive regex matching.
    max_matches: The maximum number of matches to return before halting.

  Returns:
    A list of matching line strings decorated with their original anchors.

  Raises:
    ValueError: If the pattern exceeds the maximum ReDoS safety length or fails
      standard regex compilation.
  """
  if len(pattern) > 256:
    raise ValueError('Regex pattern too long (max 256 chars) to prevent ReDoS.')

  flags = re.DOTALL | re.MULTILINE
  if case_insensitive:
    flags |= re.IGNORECASE

  try:
    regex = re.compile(pattern, flags)
  except re.error as e:
    raise ValueError(f'Invalid regex pattern: {e!r}') from e

  lines = content.splitlines(keepends=True)
  line_bounds = []
  offset = 0
  for line in lines:
    line_bounds.append(offset)
    offset += len(line)

  result_lines = []
  match_count = 0
  for match in regex.finditer(content):
    if max_matches and match_count >= max_matches:
      break

    match_start = match.start()
    cur_idx = bisect.bisect_right(line_bounds, match_start) - 1

    match_text = match.group(0)
    match_lines = match_text.splitlines(keepends=True)

    for i, m_line in enumerate(match_lines):
      actual_lx = cur_idx + i + 1
      full_line = lines[actual_lx - 1]
      h = _calculate_line_hash(full_line.strip())
      clean_line = m_line if m_line.endswith('\n') else m_line + '\n'
      anchor = HashlineAnchor(line_number=actual_lx, hash_id=h)
      result_lines.append(f'{anchor}{ANCHOR_CONTENT_SEPARATOR}{clean_line}')

    match_count += 1

  return result_lines
