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

"""Utility functions for Dori Customized Playbooks."""

import pathlib
import re
from typing import Any

from absl import logging
import pathspec
import pathspec.patterns.gitignore
import yaml

DEFAULT_MAX_PLAYBOOK_SIZE_KB = 10
DEFAULT_MAX_PLAYBOOK_SIZE_BYTES = DEFAULT_MAX_PLAYBOOK_SIZE_KB * 1024


class PlaybookValidationError(ValueError):
  """Indicates that playbook glob patterns are invalid or useless."""


def get_playbook_anchor_dir(
    playbook_file_path: pathlib.Path | str,
) -> pathlib.Path:
  """Resolves the parent directory of the '_agents' folder.

  Expects an absolute path or forces normalization.

  Args:
    playbook_file_path: Path to the playbook file.

  Returns:
    The absolute path to the anchor directory.
  """
  path = pathlib.Path(playbook_file_path).resolve()
  path_parts = path.parts
  try:
    idx = path_parts.index('_agents')
    return pathlib.Path(*path_parts[:idx])
  except ValueError:
    return path.parent


def validate_playbook_globs(patterns: list[str]) -> None:
  """Validates patterns and raises PlaybookValidationError if invalid or useless."""
  if not patterns:
    return

  stripped_patterns = [p.strip() for p in patterns if p and p.strip()]

  if not stripped_patterns:
    return

  if all(p.startswith('!') for p in stripped_patterns):
    raise PlaybookValidationError(
        'Playbook contains only negation patterns. This matches nothing. '
        "Did you forget to include '**/*' first?"
    )

  try:
    pathspec.PathSpec.from_lines('gitignore', stripped_patterns)
  except (
      pathspec.patterns.gitignore.GitIgnorePatternError,
      ValueError,
      re.error,
  ) as e:
    raise PlaybookValidationError(
        f'Invalid glob patterns: {stripped_patterns}'
    ) from e


def parse_globs_from_frontmatter(
    frontmatter: dict[str, Any] | None,
) -> list[str]:
  """Parses and normalizes the 'globs' field from YAML frontmatter.

  It supports a single comma-separated string or a list of patterns, and filters
  out empty/whitespace-only entries.

  Args:
    frontmatter: The dictionary parsed from the YAML frontmatter block, or None.

  Returns:
    A list of normalized gitignore-style pattern strings. Defaults to ['**/*']
    if the 'globs' field is missing, None, or results in empty patterns.
  """
  default_pattern = ['**/*']

  if not frontmatter:
    return default_pattern

  globs_val = frontmatter.get('globs')
  if globs_val is None:
    return default_pattern

  if isinstance(globs_val, str):
    patterns = [p.strip() for p in globs_val.split(',') if p.strip()]
    return patterns if patterns else default_pattern

  if isinstance(globs_val, list):
    patterns = [str(p).strip() for p in globs_val if p and str(p).strip()]
    return patterns if patterns else default_pattern

  return default_pattern


def evaluate_glob_match(
    *,
    conflict_file_path: pathlib.Path | str,
    playbook_file_path: pathlib.Path | str,
    patterns: list[str],
) -> bool:
  """Evaluates if a conflict file matches the playbook's glob patterns.

  Safe, deterministic, and strictly gitignore-compliant.

  Args:
    conflict_file_path: Path to the conflict file.
    playbook_file_path: Path to the playbook file.
    patterns: A list of gitignore-style glob patterns to match against.

  Returns:
    True if the conflict file matches the patterns, False otherwise.
  """
  abs_conflict = pathlib.Path(conflict_file_path).resolve()
  abs_anchor = get_playbook_anchor_dir(playbook_file_path)

  try:
    rel_path = abs_conflict.relative_to(abs_anchor)
  except ValueError:
    return False

  try:
    spec = pathspec.PathSpec.from_lines('gitignore', patterns)
  except (
      pathspec.patterns.gitignore.GitIgnorePatternError,
      ValueError,
      re.error,
  ) as e:
    raise PlaybookValidationError(
        f'Failed to compile globs {patterns} for playbook {playbook_file_path}'
    ) from e

  return spec.match_file(str(rel_path))


def parse_playbook_file(
    file_path: pathlib.Path | str,
    *,
    max_size_bytes: int = DEFAULT_MAX_PLAYBOOK_SIZE_BYTES,
) -> tuple[dict[str, Any] | None, str]:
  """Parses a playbook file, extracting YAML frontmatter and instructions.

  Args:
    file_path: Path to the playbook file.
    max_size_bytes: Maximum allowed file size in bytes (defaults to 10,240).

  Returns:
    A tuple of (frontmatter_dict, instructions_content).

  Raises:
    PlaybookValidationError: If the file exceeds the size limit or has malformed
    YAML frontmatter.
  """
  path = pathlib.Path(file_path).resolve()
  if path.stat().st_size > max_size_bytes:
    raise PlaybookValidationError(
        f'Playbook file exceeds size limit ({max_size_bytes} bytes): {path}'
    )

  content = path.read_text(encoding='utf-8')

  if not content.startswith('---'):
    return None, content

  end_fm = content.find('---', 3)
  if end_fm == -1:
    raise PlaybookValidationError(
        f"Malformed frontmatter in playbook {path}: missing closing '---'"
    )
  frontmatter_str = content[3:end_fm]
  instructions_content = content[end_fm + 3 :]
  if instructions_content.startswith('\n'):
    instructions_content = instructions_content[1:]
  elif instructions_content.startswith('\r\n'):
    instructions_content = instructions_content[2:]

  try:
    frontmatter = yaml.safe_load(frontmatter_str)
  except yaml.YAMLError as e:
    raise PlaybookValidationError(
        f'Failed to parse YAML frontmatter in playbook {path}: {e}'
    ) from e

  if frontmatter is not None and not isinstance(frontmatter, dict):
    raise PlaybookValidationError(
        f'Invalid YAML frontmatter in playbook {path}: must be a dictionary'
    )

  return frontmatter, instructions_content



# (e.g. _agents/build_fixer, _agents/test_fixer) and generic target file paths.
def discover_playbooks(
    *,
    conflict_file_path: pathlib.Path | str,
    root_dir: pathlib.Path | str,
    max_size_bytes: int = DEFAULT_MAX_PLAYBOOK_SIZE_BYTES,
) -> list[tuple[pathlib.Path, str]]:
  """Discovers applicable playbooks by traversing bottom-up to root_dir.

  Args:
    conflict_file_path: Path to the conflict file.
    root_dir: Root directory to stop traversal at.
    max_size_bytes: Maximum allowed file size in bytes (defaults to 10,240).

  Returns:
    List of (playbook_path, instruction_content) tuples, closest first.
  """
  abs_conflict = pathlib.Path(conflict_file_path).resolve()
  abs_root = pathlib.Path(root_dir).resolve()

  if abs_conflict == abs_root:
    return []

  try:
    abs_conflict.relative_to(abs_root)
  except ValueError:
    return []

  playbooks = []
  current_dir = abs_conflict.parent
  while True:
    
    # '_agents/dori' (e.g. via an agent_name parameter).
    agents_dir = current_dir / '_agents' / 'dori'
    if agents_dir.is_dir():
      for playbook_file in sorted(agents_dir.glob('*.md')):
        try:
          frontmatter, content = parse_playbook_file(
              playbook_file, max_size_bytes=max_size_bytes
          )
          patterns = parse_globs_from_frontmatter(frontmatter)
          if evaluate_glob_match(
              conflict_file_path=abs_conflict,
              playbook_file_path=playbook_file,
              patterns=patterns,
          ):
            playbooks.append((playbook_file, content))
        except OSError as e:
          logging.warning(
              'Failed to read playbook %r: %s',
              playbook_file,
              e,
              exc_info=True,
          )

    if current_dir == abs_root:
      break
    current_dir = current_dir.parent

  return playbooks


def stack_playbooks(
    playbooks: list[tuple[pathlib.Path, str]], extra_instructions: str | None
) -> str:
  """Stacks playbook instructions in order of precedence (broadest first).

  Args:
    playbooks: List of (playbook_path, instruction_content) tuples.
    extra_instructions: Run-specific instructions from CLI.

  Returns:
    A combined markdown string of all instructions.
  """
  stacked = []
  for path, content in reversed(playbooks):
    stacked.append(f'[Playbook File: {path}]\n{content}')

  if extra_instructions and extra_instructions.strip():
    stacked.append(f'[Run-specific Instructions]\n{extra_instructions.strip()}')

  return '\n\n'.join(stacked)
