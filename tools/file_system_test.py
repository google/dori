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

import asyncio
import builtins
import os
import shutil
import textwrap
import typing
import unittest
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from google.adk.tools import tool_context as ToolContext

from hashline import pydantic as hashline_pydantic
from tools import file_system


def _get_mock_open_side_effect(text_content: str):
  """Returns a side_effect function for mock_open with specific text content."""
  def side_effect(file, mode, **kwargs):
    del file, kwargs  # Bypass unused args warning.
    if mode == 'rb':
      return mock.mock_open(read_data=b'binary context')()
    return mock.mock_open(read_data=text_content)()
  return side_effect


class FileSystemTest(parameterized.TestCase, unittest.IsolatedAsyncioTestCase):

  def setUp(self):
    super().setUp()
    # Strict mock for ToolContext
    self.mock_context = mock.create_autospec(
        ToolContext.ToolContext, instance=True, spec_set=True
    )
    self.mock_context.state = {'root_dir': '/fake/root'}

  @parameterized.named_parameters(
      ('success', '/fake/root', 'src/file.txt', True,
       '/fake/root/src/file.txt', None),
      ('no_root_dir', '', 'src/file.txt', True, None, 'root_dir not found'),
      ('not_found_on_disk', '/fake/root', 'src/missing.txt', False, None,
       'not found on disk'),
      ('path_traversal', '/fake/root', '../outside.txt', True, None,
       'Access denied'),
  )
  @mock.patch.object(os.path, 'realpath', autospec=True)
  @mock.patch.object(os.path, 'exists', autospec=True)
  def test_resolve_and_validate_path(
      self, root_dir, input_path, mock_exists_return, expected_path,
      expected_error, mock_exists, mock_realpath):

    self.mock_context.state = {'root_dir': root_dir}
    mock_exists.return_value = mock_exists_return

    # Simulate realpath behavior.
    if '../' in input_path:
      mock_realpath.return_value = '/fake/outside.txt'
    else:
      mock_realpath.return_value = f'/fake/root/{input_path}'

    full_path, error = file_system.resolve_and_validate_path(
        input_path, self.mock_context
    )

    if expected_error:
      self.assertIsNone(full_path)
      self.assertIn(expected_error, typing.cast(str, error))
    else:
      self.assertEqual(full_path, expected_path)
      self.assertIsNone(error)

  def test_resolve_and_validate_path_out_dir_exception(self):
    self.mock_context.state = {'root_dir': '/fake/root'}
    with (
        mock.patch('os.path.exists', return_value=True),
        mock.patch(
            'os.path.realpath',
            return_value='/tmp/symlinked/out/obj.o',
        ),
    ):
      # The realpath resolves somewhere outside root_dir,
      # but the input path starts with root_dir/out
      full_path, error = file_system.resolve_and_validate_path(
          'out/obj.o',
          self.mock_context,
      )
      self.assertIsNone(error)
      self.assertIsNotNone(full_path)

  @parameterized.named_parameters(
      ('success_extract', 2, 4, '2: line 2\n3: line 3\n4: line 4\n', 'success',
       None),
      ('start_line_zero', 0, 5, None, 'failure',
       'must be greater or equal to 1'),
      ('end_before_start', 5, 2, None, 'failure',
       'cannot be less than start_line'),
      ('start_after_eof', 10, 15, '', 'success', 'after the end of file'),
      ('end_after_eof', 3, 10, '3: line 3\n4: line 4\n5: line 5', 'success',
       None),
  )
  @mock.patch.object(file_system, 'resolve_and_validate_path')
  @mock.patch.object(os.path, 'isfile', autospec=True)
  async def test_read_file_segment(
      self, start_line, end_line, expected_result, expected_status,
      expected_msg, mock_isfile, mock_resolve):

    mock_resolve.return_value = ('/fake/root/file.txt', None)
    mock_isfile.return_value = True

    file_content = textwrap.dedent("""\
        line 1
        line 2
        line 3
        line 4
        line 5""")

    with mock.patch('builtins.open', mock.mock_open(read_data=file_content)):
      result = await file_system.read_file_segment(
          'file.txt', start_line, end_line, self.mock_context
      )

    self.assertEqual(result['status'], expected_status)
    self.assertEqual(result['result'], expected_result)

    if expected_msg:
      self.assertIsNotNone(result['message'])
      self.assertIn(expected_msg, typing.cast(str, result['message']))
    else:
      self.assertIsNone(result['message'])

  @mock.patch.object(file_system, 'resolve_and_validate_path')
  @mock.patch.object(os.path, 'isfile', autospec=True)
  async def test_read_file_segment_truncates(
      self,
      mock_isfile,
      mock_resolve,
  ):
    mock_resolve.return_value = ('/fake/root/file.txt', None)
    mock_isfile.return_value = True

    # We ask for 5 lines, but max_lines is mocked to 3.
    file_content = 'line 1\nline 2\nline 3\nline 4\nline 5\n'
    mock_max = mock.patch.object(
        file_system.truncation,
        'get_max_lines',
        return_value=3,
    )
    mock_open = mock.patch(
        'builtins.open',
        mock.mock_open(read_data=file_content),
    )
    with mock_max, mock_open:
      result = await file_system.read_file_segment(
          'file.txt',
          1,
          5,
          self.mock_context,
      )

    self.assertEqual(result['status'], 'success')
    self.assertEqual(result['result'], '1: line 1\n2: line 2\n3: line 3\n')
    self.assertIsNotNone(result['message'])
    self.assertIn('truncated', typing.cast(str, result['message']).lower())

  @parameterized.named_parameters(
      ('success', 'match', '2: match 1\n4: match 2', 'success', None),
      ('no_match', 'missing', '', 'success', 'No matches found'),
      ('invalid_regex', '[unclosed', None, 'failure', 'Invalid regex'),
  )
  @mock.patch.object(file_system, 'resolve_and_validate_path')
  @mock.patch.object(os.path, 'isfile', autospec=True)
  async def test_grep_file(
      self, pattern, expected_result, expected_status, expected_msg,
      mock_isfile, mock_resolve):

    mock_resolve.return_value = ('/fake/root/file.txt', None)
    mock_isfile.return_value = True

    file_content = 'line 1\nmatch 1\nline 3\nmatch 2\n'

    with mock.patch.object(
        builtins,
        'open',
        mock.mock_open(read_data=file_content),
    ):
      result = await file_system.grep_file(
          'file.txt',
          pattern,
          self.mock_context,
      )

    self.assertEqual(result['status'], expected_status)
    self.assertEqual(result['result'], expected_result)
    if expected_msg:
      self.assertIsNotNone(result['message'])
      self.assertIn(expected_msg, typing.cast(str, result['message']))

  @mock.patch.object(file_system, 'resolve_and_validate_path')
  @mock.patch.object(os.path, 'isdir', autospec=True)
  @mock.patch.object(os, 'listdir', autospec=True)
  @mock.patch.object(file_system.truncation, 'truncate_line_list')
  async def test_list_dir(self, mock_truncate, mock_listdir, mock_isdir,
                          mock_resolve):
    mock_resolve.return_value = ('/fake/root/dir', None)
    mock_listdir.return_value = ['file.txt', 'subdir']

    def bypass_truncation(lines: list[str]) -> list[str]:
      """Returns the input lines without any modification."""
      return lines

    def mock_isdir_logic(path: str) -> bool:
      """Simulates directory status for specific paths."""
      is_root = (path == '/fake/root/dir')
      is_subdir = path.endswith('subdir')
      return is_root or is_subdir

    mock_truncate.side_effect = bypass_truncation
    mock_isdir.side_effect = mock_isdir_logic

    result = await file_system.list_dir('dir', self.mock_context)

    self.assertEqual(result['status'], 'success')
    self.assertEqual(result['result'], 'file.txt\nsubdir/')
    self.assertIsNone(result['message'])

  @mock.patch.object(file_system, 'resolve_and_validate_path')
  @mock.patch.object(os.path, 'isdir', autospec=True)
  @mock.patch.object(file_system, 'is_git_repo', return_value=False)
  @mock.patch.object(os, 'walk', autospec=True)
  @mock.patch.object(file_system.truncation, 'truncate_line_list')
  async def test_grep_dir_success(
      self,
      mock_truncate,
      mock_walk,
      mock_is_git,
      mock_isdir,
      mock_resolve,
  ):
    del mock_is_git
    mock_resolve.return_value = ('/fake/root', None)
    mock_isdir.return_value = True
    mock_walk.return_value = [('/fake/root', ['.git'], ['file.py'])]

    def bypass_truncation(lines):
      """Identity function to ensure no lines are removed during testing."""
      return lines
    mock_truncate.side_effect = bypass_truncation

    mock_max = mock.patch.object(
        file_system.truncation,
        'get_max_lines',
        return_value=1000,
    )
    mock_open = mock.patch.object(
        builtins,
        'open',
        side_effect=_get_mock_open_side_effect(
            'def target_func():\n  pass',
        ),
    )
    with mock_max, mock_open:
      result = await file_system.grep_dir('.', 'target_func', self.mock_context)

    self.assertEqual(result['status'], 'success')
    expected_match = '/fake/root/file.py:1:def target_func():'
    self.assertIn(expected_match, typing.cast(str, result['result']))

  @mock.patch.object(file_system, 'resolve_and_validate_path')
  @mock.patch.object(os.path, 'isdir', autospec=True)
  @mock.patch.object(file_system, 'is_git_repo', return_value=False)
  @mock.patch.object(os, 'walk', autospec=True)
  async def test_grep_dir_limit_reached(
      self,
      mock_walk,
      mock_is_git,
      mock_isdir,
      mock_resolve
  ):
    del mock_is_git
    mock_resolve.return_value = ('/fake/root', None)
    mock_isdir.return_value = True
    mock_walk.return_value = [('/fake/root', [], ['file.py'])]
    file_content = 'match\n' * (file_system._MAX_SEARCH_RESULTS + 10)

    with mock.patch.object(
        builtins,
        'open',
        side_effect=_get_mock_open_side_effect(file_content)
    ):
      result = await file_system.grep_dir('.', 'match', self.mock_context)

    self.assertEqual(result['status'], 'success')
    self.assertIsNotNone(result['message'])
    msg = typing.cast(str, result['message']).lower()
    self.assertRegex(msg, r'too many|stopped after|truncated')

  @mock.patch.object(file_system, 'resolve_and_validate_path')
  @mock.patch.object(os.path, 'isdir', autospec=True)
  @mock.patch.object(file_system, '_run_git_grep')
  async def test_grep_dir_git_grep_success(
      self,
      mock_git_grep,
      mock_isdir,
      mock_resolve,
  ):
    mock_resolve.return_value = ('/fake/root', None)
    mock_isdir.return_value = True
    mock_git_grep.return_value = (
        0,
        ['/fake/root/file.py:10:int foo = 1;'],
        '',
    )
    self.mock_context.state = {'root_dir': '/fake/root', 'is_git_repo': True}

    result = await file_system.grep_dir('.', 'foo', self.mock_context)

    self.assertEqual(result['status'], 'success')
    self.assertIn(
        '/fake/root/file.py:10:int foo = 1;',
        typing.cast(str, result['result']),
    )
    mock_git_grep.assert_called_once_with('/fake/root', 'foo')

  @mock.patch.object(file_system, 'resolve_and_validate_path')
  @mock.patch.object(os.path, 'isdir', autospec=True)
  @mock.patch.object(file_system, '_run_git_grep')
  async def test_grep_dir_git_grep_no_matches(
      self,
      mock_git_grep,
      mock_isdir,
      mock_resolve,
  ):
    mock_resolve.return_value = ('/fake/root', None)
    mock_isdir.return_value = True
    mock_git_grep.return_value = (1, [], '')
    self.mock_context.state = {'root_dir': '/fake/root', 'is_git_repo': True}

    result = await file_system.grep_dir('.', 'nonexistent', self.mock_context)

    self.assertEqual(result['status'], 'success')
    self.assertEqual(result['result'], '')
    self.assertIn('No matches found', typing.cast(str, result['message']))

  @mock.patch.object(file_system, 'resolve_and_validate_path')
  @mock.patch.object(os.path, 'isdir', autospec=True)
  @mock.patch.object(file_system, '_run_git_grep')
  @mock.patch.object(os, 'walk', autospec=True)
  async def test_grep_dir_git_grep_fallback_to_os_walk(
      self,
      mock_walk,
      mock_git_grep,
      mock_isdir,
      mock_resolve,
  ):
    mock_resolve.return_value = ('/fake/root', None)
    mock_isdir.return_value = True
    # Simulate git grep failing (e.g., error or git not available)
    mock_git_grep.return_value = (128, [], 'fatal: not a git repository')
    mock_walk.return_value = [('/fake/root', [], ['fallback.py'])]
    self.mock_context.state = {'root_dir': '/fake/root', 'is_git_repo': True}

    mock_open = mock.patch.object(
        builtins,
        'open',
        side_effect=_get_mock_open_side_effect('def fallback_fn(): pass'),
    )
    with mock_open:
      result = await file_system.grep_dir('.', 'fallback_fn', self.mock_context)

    self.assertEqual(result['status'], 'success')
    self.assertIn(
        '/fake/root/fallback.py:1:def fallback_fn(): pass',
        typing.cast(str, result['result']),
    )
    mock_git_grep.assert_called_once()
    mock_walk.assert_called_once()

  @mock.patch.object(file_system, 'resolve_and_validate_path')
  @mock.patch.object(os.path, 'isdir', autospec=True)
  @mock.patch.object(os, 'walk', autospec=True)
  @mock.patch.object(file_system.truncation, 'truncate_line_list')
  async def test_find_file_in_path(
      self,
      mock_truncate,
      mock_walk,
      mock_isdir,
      mock_resolve,
  ):
    mock_resolve.return_value = ('/fake/root', None)
    mock_isdir.return_value = True
    mock_walk.return_value = [('/fake/root', [], ['test.txt', 'image.png'])]

    def bypass_truncation(lines):
      """Returns the input lines, ensuring no lines are removed during testing."""
      return lines
    mock_truncate.side_effect = bypass_truncation

    with mock.patch.object(
        file_system.truncation,
        'get_max_lines',
        return_value=1000,
    ):
      result = await file_system.find_file_in_path(
          '.',
          '*.txt',
          self.mock_context,
      )

    self.assertEqual(result['status'], 'success')
    self.assertEqual(result['result'], '/fake/root/test.txt')

  @parameterized.named_parameters(
      ('success', 2, 'old line', 2, 'old line', ['new line'], 'success', None),
      ('start_less_than_one', 0, 'old', 1, 'old', ['new'], 'failure',
       'less than 1'),
      ('end_less_than_start', 5, 'old', 4, 'old', ['new'], 'failure',
       'greater than replace_end'),
      ('range_too_big', 1, 'old', 12, 'old', ['new'], 'failure',
       'greater than 10'),
      ('mismatch_original', 2, 'wrong text', 2, 'wrong text', ['new'],
       'failure', 'does not match'),
  )
  async def test_change_file_content_in_range(
      self, start_line, start_orig, end_line, end_orig, replace_lines,
      expected_status, expected_msg):

    original_lines = ['line 1', 'old line', 'line 3']
    generated_lines = [f'line {i}' for i in range(4, 13)]
    file_content = '\n'.join(original_lines + generated_lines) + '\n'

    mock_file = mock.mock_open(read_data=file_content)
    with mock.patch('builtins.open', mock_file):
      result = await file_system.change_file_content_in_range(
          'file.txt',
          start_line,
          start_orig,
          end_line,
          end_orig,
          replace_lines,
          self.mock_context,
      )

    self.assertEqual(result['status'], expected_status)
    if expected_msg:
      self.assertIsNotNone(result['message'])
      self.assertIn(expected_msg, typing.cast(str, result['message']))
    elif expected_status == 'success':
      expected_output = ['line 1\n', 'new line\n', 'line 3\n']
      expected_output.extend([f'line {i}\n' for i in range(4, 13)])
      mock_file.return_value.writelines.assert_called_once_with(expected_output)

  async def test_read_file_hashline(self):
    temp_dir = self.create_tempdir()
    file_path = os.path.join(temp_dir.full_path, 'test_file.txt')
    with open(file_path, 'w', encoding='utf-8') as f:
      f.write('line 1\nline 2\nline 3\n')

    self.mock_context.state = {'root_dir': temp_dir.full_path}
    result = await file_system.read_file_hashline(
        'test_file.txt',
        start_line=1,
        end_line=2,
        tool_context=self.mock_context,
    )

    self.assertEqual(result['status'], 'success')
    self.assertIn('line 1\n', result['result'])  # pyrefly: ignore[bad-argument-type]
    self.assertIn('line 2\n', result['result'])  # pyrefly: ignore[bad-argument-type]
    self.assertNotIn('line 3\n', result['result'])  # pyrefly: ignore[bad-argument-type]

  async def test_grep_file_hashline(self):
    temp_dir = self.create_tempdir()
    file_path = os.path.join(temp_dir.full_path, 'test_file.txt')
    with open(file_path, 'w', encoding='utf-8') as f:
      f.write('line 1\nline 2\nline 3\n')

    self.mock_context.state = {'root_dir': temp_dir.full_path}
    result = await file_system.grep_file_hashline(
        'test_file.txt',
        pattern='line 2',
        tool_context=self.mock_context,
    )

    self.assertEqual(result['status'], 'success')
    self.assertIn('line 2', result['result'])  # pyrefly: ignore[bad-argument-type]
    self.assertNotIn('line 1', result['result'])  # pyrefly: ignore[bad-argument-type]

  async def test_edit_file_hashline(self):
    temp_dir = self.create_tempdir()
    file_path = os.path.join(temp_dir.full_path, 'test_file.txt')
    with open(file_path, 'w', encoding='utf-8') as f:
      f.write('line 1\nline 2\nline 3\n')

    self.mock_context.state = {'root_dir': temp_dir.full_path}
    read_result = await file_system.read_file_hashline(
        'test_file.txt',
        start_line=2,
        end_line=2,
        tool_context=self.mock_context,
    )
    content = typing.cast(str, read_result['result'])
    lines = content.strip().splitlines()
    anchor = lines[0].split('|')[0]

    edits = [
        hashline_pydantic.HashlineEditSchema(
            type='replace_range',
            start_anchor=anchor,
            end_anchor=anchor,
            content='modified line 2\n',
        )
    ]

    edit_result = await file_system.edit_file_hashline(
        'test_file.txt',
        edits=edits,
        tool_context=self.mock_context,
    )

    self.assertEqual(edit_result['status'], 'success')

    with open(file_path, 'r', encoding='utf-8') as f:
      content = f.read()
    self.assertEqual(content, 'line 1\nmodified line 2\nline 3\n')

  @mock.patch.object(
      file_system.truncation,
      'get_max_lines',
      return_value=1,
      autospec=True,
  )
  async def test_read_file_hashline_truncation(self, mock_get_max):  # pylint: disable=unused-argument
    temp_dir = self.create_tempdir()
    file_path = os.path.join(temp_dir.full_path, 'test_file.txt')
    with open(file_path, 'w', encoding='utf-8') as f:
      f.write('line 1\nline 2\nline 3\n')

    self.mock_context.state = {'root_dir': temp_dir.full_path}
    result = await file_system.read_file_hashline(
        'test_file.txt',
        start_line=1,
        end_line=3,
        tool_context=self.mock_context,
    )
    self.assertEqual(result['status'], 'success')
    self.assertIn('line 1\n', result['result'])  # pyrefly: ignore[bad-argument-type]
    self.assertNotIn('line 2\n', result['result'])  # pyrefly: ignore[bad-argument-type]
    self.assertIn('Output truncated', result['message'])  # pyrefly: ignore[bad-argument-type]

  async def test_grep_dir_real_git_repo(self):
    """End-to-end test of grep_dir against a real local git repository."""
    if not shutil.which('git'):
      self.skipTest('git binary not available in test sandbox')

    temp_dir = self.create_tempdir()
    git_dir = temp_dir.full_path

    # Initialize a real git repository and make a commit.
    init_proc = await asyncio.create_subprocess_exec(
        'git', 'init', cwd=git_dir,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    await init_proc.communicate()

    # Configure user details so git commit doesn't complain.
    cfg1 = await asyncio.create_subprocess_exec(
        'git', 'config', 'user.email', 'test@example.com', cwd=git_dir,
    )
    await cfg1.communicate()
    cfg2 = await asyncio.create_subprocess_exec(
        'git', 'config', 'user.name', 'Test User', cwd=git_dir,
    )
    await cfg2.communicate()

    sub_dir = os.path.join(git_dir, 'src')
    os.makedirs(sub_dir, exist_ok=True)
    file_path = os.path.join(sub_dir, 'example.c')
    with open(file_path, 'w', encoding='utf-8') as f:
      f.write('int compute_hash(void) {\n    return 42;\n}\n')

    add_proc = await asyncio.create_subprocess_exec(
        'git', 'add', '.', cwd=git_dir,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    await add_proc.communicate()

    commit_proc = await asyncio.create_subprocess_exec(
        'git', 'commit', '-m', 'initial commit', cwd=git_dir,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    await commit_proc.communicate()

    self.mock_context.state = {'root_dir': git_dir, 'is_git_repo': True}

    # 1. Test finding an existing symbol
    result = await file_system.grep_dir('.', 'compute_hash', self.mock_context)
    self.assertEqual(result['status'], 'success')
    self.assertIsNotNone(result['result'])
    self.assertIn(
        'example.c:1:int compute_hash(void) {',
        typing.cast(str, result['result']),
    )

    # 2. Test searching with Perl-style regex pattern (\d+)
    result_regex = await file_system.grep_dir(
        'src', r'return\s+\d+;', self.mock_context
    )
    self.assertEqual(result_regex['status'], 'success')
    self.assertIsNotNone(result_regex['result'])
    self.assertIn(
        'example.c:2:    return 42;',
        typing.cast(str, result_regex['result']),
    )

    # 3. Test searching in untracked files (created without git add)
    untracked_file = os.path.join(git_dir, 'untracked_note.txt')
    with open(untracked_file, 'w', encoding='utf-8') as f:
      f.write('temporary untracked buffer secret_token_xyz\n')
    result_untracked = await file_system.grep_dir(
        '.', 'secret_token_xyz', self.mock_context
    )
    self.assertEqual(result_untracked['status'], 'success')
    self.assertIsNotNone(result_untracked['result'])
    self.assertIn(
        'untracked_note.txt:1:temporary untracked buffer secret_token_xyz',
        typing.cast(str, result_untracked['result']),
    )

    # 4. Test non-existent pattern
    result_none = await file_system.grep_dir(
        '.', 'nonexistent_symbol', self.mock_context
    )
    self.assertEqual(result_none['status'], 'success')
    self.assertEqual(result_none['result'], '')
    self.assertIn('No matches found', typing.cast(str, result_none['message']))

  @mock.patch.object(asyncio, 'create_subprocess_exec')
  async def test_run_git_grep_timeout_kills_subprocess(self, mock_exec):
    mock_process = mock.AsyncMock()
    mock_process.communicate.side_effect = asyncio.TimeoutError()
    mock_process.kill = mock.Mock()
    mock_process.wait = mock.AsyncMock()
    mock_exec.return_value = mock_process

    rc, matches, err = await file_system._run_git_grep('/fake/dir', 'pattern')

    self.assertEqual(rc, -1)
    self.assertEqual(matches, [])
    self.assertEqual(err, 'Timeout')
    mock_process.kill.assert_called_once()
    mock_process.wait.assert_awaited_once()

  def test_resolve_path_suggests_overlay_when_missing_at_root(self):
    temp_dir = self.create_tempdir()
    root_dir = temp_dir.full_path
    overlay_file = os.path.join(
        root_dir,
        'overlays/custom-sys/packages/modules/Bluetooth/example.cc',
    )
    os.makedirs(os.path.dirname(overlay_file), exist_ok=True)
    with open(overlay_file, 'w', encoding='utf-8') as f:
      f.write('void ExampleFunc() {}\n')

    self.mock_context.state = {'root_dir': root_dir}
    full_path, error = file_system.resolve_and_validate_path(
        'packages/modules/Bluetooth/example.cc',
        self.mock_context,
    )
    self.assertIsNone(full_path)
    self.assertIsNotNone(error)
    self.assertIn(
        'overlays/custom-sys/packages/modules/Bluetooth/example.cc',
        typing.cast(str, error),
    )

  async def test_read_and_edit_shadowed_root_file(self):
    temp_dir = self.create_tempdir()
    root_dir = temp_dir.full_path
    root_file = os.path.join(root_dir, 'packages/modules/Bluetooth/Android.bp')
    overlay_file = os.path.join(
        root_dir,
        'overlays/custom-sys/packages/modules/Bluetooth/Android.bp',
    )
    os.makedirs(os.path.dirname(root_file), exist_ok=True)
    os.makedirs(os.path.dirname(overlay_file), exist_ok=True)
    with open(root_file, 'w', encoding='utf-8') as f:
      f.write('cc_library {\n}\n')
    with open(overlay_file, 'w', encoding='utf-8') as f:
      f.write('cc_library {\n    name: "custom",\n}\n')

    self.mock_context.state = {'root_dir': root_dir}
    read_res = await file_system.read_file_hashline(
        'packages/modules/Bluetooth/Android.bp',
        tool_context=self.mock_context,
    )
    self.assertEqual(read_res['status'], 'success')
    self.assertIn(
        'WARNING: This root file is shadowed by overlay file(s)',
        typing.cast(str, read_res['message']),
    )

    edits = [
        hashline_pydantic.HashlineEditSchema(
            type='replace_range',
            start_anchor='1#0000',
            end_anchor='1#0000',
            content='// comment\n',
        )
    ]
    edit_res = await file_system.edit_file_hashline(
        'packages/modules/Bluetooth/Android.bp',
        edits=edits,
        tool_context=self.mock_context,
    )
    self.assertEqual(edit_res['status'], 'failure')
    self.assertIn(
        'Refusing to edit root file',
        edit_res['message'],
    )

  def test_search_files_prunes_dirs_and_prioritizes_overlays(self):
    temp_dir = self.create_tempdir()
    root_dir = temp_dir.full_path
    for rel_file in [
        '.repo/manifest.xml',
        'out/target.txt',
        'packages/target.txt',
        'overlays/custom-sys/packages/target.txt',
    ]:
      abs_file = os.path.join(root_dir, rel_file)
      os.makedirs(os.path.dirname(abs_file), exist_ok=True)
      with open(abs_file, 'w', encoding='utf-8') as f:
        f.write('test\n')

    matches: list[str] = []

    def match_target(file_path: str, file_name: str) -> list[str]:
      if file_name == 'target.txt':
        return [os.path.relpath(file_path, root_dir)]
      return []

    timed_out, limit_reached = file_system._search_files_in_thread(
        root_dir,
        match_target,
        matches,
    )
    self.assertFalse(timed_out)
    self.assertFalse(limit_reached)
    self.assertEqual(
        matches,
        [
            'overlays/custom-sys/packages/target.txt',
            'packages/target.txt',
        ],
    )


if __name__ == '__main__':
  absltest.main()
