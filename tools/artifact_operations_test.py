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

import builtins
import shutil
import textwrap
import unittest
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from google.genai import types as genai_types

from hashline import core as hashline_core
from hashline import pydantic as hashline_pydantic
from tools import artifact_operations
from utils import truncation


def _create_artifact(content: str | None = None) -> genai_types.Part | None:
  """Creates a mock artifact with specific text content."""
  if content is None:
    return None

  return genai_types.Part(
      inline_data=genai_types.Blob(
          data=content.encode('utf-8'),
          mime_type='text/plain'
      )
  )


class ArtifactOperationsTest(
    parameterized.TestCase,
    unittest.IsolatedAsyncioTestCase,
):

  def setUp(self):
    super().setUp()
    self.mock_context = mock.create_autospec(
        artifact_operations.Context.Context, instance=True, spec_set=True
    )

  async def test_get_artifact_content_success(self):
    self.mock_context.load_artifact.return_value = _create_artifact('data')
    result = await artifact_operations.get_artifact_content(
        'key1', self.mock_context
    )
    self.assertEqual(result, 'data')

  async def test_get_artifact_content_empty_artifact(self):
    self.mock_context.load_artifact.return_value = _create_artifact(
        artifact_operations.EMPTY_ARTIFACT_CONTENT
    )
    result = await artifact_operations.get_artifact_content(
        'key1', self.mock_context
    )
    self.assertEqual(result, '')

  async def test_set_artifact_content_empty_mapped(self):
    await artifact_operations.set_artifact_content(
        'key1', '', self.mock_context
    )
    self.mock_context.save_artifact.assert_called_once_with(
        'key1',
        genai_types.Part(
            inline_data=genai_types.Blob(
                data=artifact_operations.EMPTY_ARTIFACT_CONTENT.encode('utf-8'),
                mime_type='text/plain'
            )
        ),
    )

  async def test_get_artifact_content_not_found_raises(self):
    self.mock_context.load_artifact.return_value = None
    with self.assertRaisesRegex(ValueError, 'not found'):
      await artifact_operations.get_artifact_content('key1', self.mock_context)

  async def test_get_artifact_content_no_data_raises(self):
    artifact = genai_types.Part(
        inline_data=genai_types.Blob(
            data=None,
            mime_type='text/plain'
        )
    )
    self.mock_context.load_artifact.return_value = artifact
    with self.assertRaisesRegex(ValueError, 'failed'):
      await artifact_operations.get_artifact_content('key1', self.mock_context)

  async def test_set_artifact_content_success(self):
    await artifact_operations.set_artifact_content(
        'key1', 'new content', self.mock_context
    )
    self.mock_context.save_artifact.assert_called_once_with(
        'key1',
        genai_types.Part(
            inline_data=genai_types.Blob(
                data='new content'.encode('utf-8'),
                mime_type='text/plain'
            )
        ),
    )

  async def test_read_file_to_artifact_success(self):
    file_content = 'print("hello world")'
    file_path = '/abs/path/to/file.py'
    artifact_key = 'file.py'

    with mock.patch.object(
        builtins,
        'open',
        mock.mock_open(read_data=file_content)
    ):
      result = await artifact_operations.read_file_to_artifact(
          file_path, artifact_key, self.mock_context
      )

    self.assertEqual(result, file_content)
    self.mock_context.save_artifact.assert_called_once_with(
        artifact_key,
        genai_types.Part(
            inline_data=genai_types.Blob(
                data=file_content.encode('utf-8'),
                mime_type='text/plain'
            )
        ),
    )

  async def test_read_file_to_artifact_relative_path_raises(self):
    with self.assertRaisesRegex(ValueError, 'must be an absolute path'):
      await artifact_operations.read_file_to_artifact(
          'relative/path.py', 'key', self.mock_context
      )

  async def test_store_artifact_to_file_success(self):
    file_content = 'updated content'
    artifact_key = 'file.py'
    file_path = '/abs/path/to/file.py'

    artifact = genai_types.Part(
        inline_data=genai_types.Blob(
            data=file_content.encode('utf-8'),
            mime_type='text/plain'),
    )
    self.mock_context.load_artifact.return_value = artifact

    mock_file = mock.mock_open()
    with mock.patch.object(builtins, 'open', mock_file):
      await artifact_operations.store_artifact_to_file(
          artifact_key, file_path, self.mock_context
      )

    mock_file.assert_called_once_with(file_path, 'w', encoding='utf-8')
    mock_file().write.assert_called_once_with(file_content)

  async def test_store_artifact_to_file_relative_path_raises(self):
    file_content = 'updated content'
    artifact_key = 'file.py'
    file_path = 'relative/path/to/file.py'
    artifact = genai_types.Part(
        inline_data=genai_types.Blob(
            data=file_content.encode('utf-8'),
            mime_type='text/plain'),
    )
    self.mock_context.load_artifact.return_value = artifact

    with self.assertRaisesRegex(ValueError, 'must be an absolute path'):
      await artifact_operations.store_artifact_to_file(
          artifact_key, file_path, self.mock_context
      )

  async def test_load_text_artifact_success(self):
    file_content = 'test content'
    artifact_key = 'test.txt'

    artifact = genai_types.Part(
        inline_data=genai_types.Blob(
            data=file_content.encode('utf-8'),
            mime_type='text/plain'),
    )
    self.mock_context.load_artifact.return_value = artifact

    result = await artifact_operations.load_text_artifact(
        artifact_key, self.mock_context
    )

    self.assertEqual(result['status'], 'success')
    self.assertIsNone(result['message'])
    self.assertEqual(result['result'], file_content)

  async def test_load_text_artifact_failure(self):
    self.mock_context.load_artifact.return_value = None

    result = await artifact_operations.load_text_artifact(
        'missing.txt', self.mock_context
    )

    self.assertEqual(result['status'], 'failure')
    self.assertIn('failed', result['message'])  # pyrefly: ignore[bad-argument-type]
    self.assertIsNone(result['result'])

  async def test_replace_file_content_success(self):
    artifact_key = 'test.txt'
    old_content = 'hello old world'
    new_content = 'hello new world'

    artifact = genai_types.Part(
        inline_data=genai_types.Blob(
            data=old_content.encode('utf-8'),
            mime_type='text/plain'),
    )
    self.mock_context.load_artifact.return_value = artifact

    result = await artifact_operations.replace_file_content(
        artifact_key,
        old_string='old',
        new_string='new',
        tool_context=self.mock_context,
    )

    self.assertEqual(result['status'], 'success')
    self.mock_context.save_artifact.assert_called_once_with(
        artifact_key,
        genai_types.Part(
            inline_data=genai_types.Blob(
                data=new_content.encode('utf-8'),
                mime_type='text/plain'
            )
        ),
    )

  async def test_replace_file_content_old_string_not_found(self):
    artifact_key = 'test.txt'
    old_content = 'hello old world'

    artifact = genai_types.Part(
        inline_data=genai_types.Blob(
            data=old_content.encode('utf-8'),
            mime_type='text/plain'),
    )
    self.mock_context.load_artifact.return_value = artifact

    result = await artifact_operations.replace_file_content(
        artifact_key,
        old_string='missing string',
        new_string='new',
        tool_context=self.mock_context,
    )

    self.assertEqual(result['status'], 'failure')
    self.assertIn('not found', result['message'])
    self.mock_context.save_artifact.assert_not_called()

  async def test_resolve_conflict_block_has_markers_fails(self):
    result = await artifact_operations.resolve_conflict_block(
        'key',
        conflict_block=textwrap.dedent("""\
            <<<<<<<
            foo
            =======
            bar
            >>>>>>>"""),
        resolved_content='<<<<<<<\nsome marker leftover',
        tool_context=self.mock_context,
    )
    self.assertEqual(result['status'], 'failure')
    self.assertIn('contains conflict markers', result['message'])

  async def test_resolve_conflict_block_adds_missing_newline(self):
    self.mock_context.load_artifact.return_value = _create_artifact(
        textwrap.dedent("""\
            code
            <<<<<<<
            old
            =======
            new
            >>>>>>>
            more code""")
    )
    conflict_block = textwrap.dedent("""\
        <<<<<<<
        old
        =======
        new
        >>>>>>>
        """)
    resolved_content = 'fixed code'  # Missing trailing newline

    result = await artifact_operations.resolve_conflict_block(
        'key',
        conflict_block=conflict_block,
        resolved_content=resolved_content,
        tool_context=self.mock_context,
    )

    self.assertEqual(result['status'], 'success')
    self.mock_context.save_artifact.assert_called_once_with(
        'key',
        genai_types.Part(
            inline_data=genai_types.Blob(
                data='code\nfixed code\nmore code'.encode('utf-8'),
                mime_type='text/plain'
            )
        ),
    )

  async def test_resolve_conflict_block_strips_extra_newline(self):
    self.mock_context.load_artifact.return_value = _create_artifact(
        textwrap.dedent("""\
            code
            <<<<<<<
            old
            =======
            new
            >>>>>>>""")
    )
    conflict_block = textwrap.dedent("""\
        <<<<<<<
        old
        =======
        new
        >>>>>>>""")

    resolved_content = 'fixed code\n\n'

    result = await artifact_operations.resolve_conflict_block(
        'key',
        conflict_block=conflict_block,
        resolved_content=resolved_content,
        tool_context=self.mock_context,
    )

    self.assertEqual(result['status'], 'success')
    self.mock_context.save_artifact.assert_called_once_with(
        'key',
        genai_types.Part(
            inline_data=genai_types.Blob(
                data='code\nfixed code'.encode('utf-8'),
                mime_type='text/plain'
            )
        ),
    )

  @parameterized.named_parameters(
      ('markers_found',
       textwrap.dedent("""\
              some code
              <<<<<<< HEAD
              conflict
              =======
              new
              >>>>>>> branch
              """),
       'True'),
      ('no_markers', 'clean code without markers', 'False'),
  )
  async def test_validate_conflict_markers(
      self,
      artifact_content,
      expected_result,
  ):
    self.mock_context.load_artifact.return_value = _create_artifact(
        artifact_content,
    )

    result = await artifact_operations.validate_conflict_markers_in_artifact(
        'key', self.mock_context
    )

    self.assertEqual(result['status'], 'success')
    self.assertEqual(result['result'], expected_result)

  @mock.patch.object(shutil, 'copyfile', autospec=True)
  def test_backup_file_success(self, mock_copyfile):
    file_path = '/abs/path/file.txt'

    result = artifact_operations.backup_file(file_path)

    self.assertEqual(result['status'], 'success')
    mock_copyfile.assert_called_once_with(file_path, f'{file_path}.origin')

  @mock.patch.object(shutil, 'copyfile', autospec=True)
  def test_backup_file_oserror(self, mock_copyfile):
    file_path = '/abs/path/file.txt'
    mock_copyfile.side_effect = OSError('Permission denied')

    result = artifact_operations.backup_file(file_path)

    self.assertEqual(result['status'], 'failure')
    self.assertIn('Permission denied', result['message'])

  def test_backup_file_relative_path_raises(self):
    file_path = 'relative/path/file.txt'

    with self.assertRaisesRegex(ValueError, 'must be an absolute path'):
      artifact_operations.backup_file(file_path)

  @mock.patch.object(artifact_operations, 'get_artifact_content', autospec=True)
  async def test_read_artifact_hashline(self, mock_get_content):
    mock_get_content.return_value = 'line1\nline2\nfoo\n'
    res = await artifact_operations.read_artifact_hashline(
        artifact_key='key', tool_context=self.mock_context
    )
    self.assertEqual(res['status'], 'success')
    self.assertIn('Read 3 lines', res['message'])  # pyrefly: ignore[bad-argument-type]
    self.assertIn('1#', res['result'])  # pyrefly: ignore[bad-argument-type]

  @mock.patch.object(artifact_operations, 'get_artifact_content', autospec=True)
  async def test_grep_artifact_hashline(self, mock_get_content):
    mock_get_content.return_value = 'line1\nline2\nfoo\n'
    res = await artifact_operations.grep_artifact_hashline(
        artifact_key='key', pattern='foo', tool_context=self.mock_context
    )
    self.assertEqual(res['status'], 'success')
    self.assertIn('foo', res['result'])  # pyrefly: ignore[bad-argument-type]

  @mock.patch.object(artifact_operations, 'get_artifact_content')
  async def test_get_first_conflict_metadata_empty(self, mock_get_content):
    mock_get_content.return_value = 'no conflict here\n'
    res = await artifact_operations.get_first_conflict_metadata(
        artifact_key='key', tool_context=self.mock_context
    )
    self.assertEqual(res['status'], 'success')
    self.assertEqual(res['result']['conflict_blocks_count'], 0)  # pyrefly: ignore[bad-index]

  @mock.patch.object(truncation, 'get_max_lines', return_value=1)
  @mock.patch.object(artifact_operations, 'get_artifact_content', autospec=True)
  async def test_read_artifact_hashline_truncation(
      self, mock_get_content, mock_get_max  # pylint: disable=unused-argument
  ):
    mock_get_content.return_value = 'line1\nline2\nfoo\n'
    res = await artifact_operations.read_artifact_hashline(
        artifact_key='key',
        start_line=1,
        end_line=3,
        tool_context=self.mock_context,
    )
    self.assertEqual(res['status'], 'failure')
    self.assertIn('exceeds the maximum allowed range', res['message'])  # pyrefly: ignore[bad-argument-type]

  @mock.patch.object(artifact_operations, 'get_artifact_content', autospec=True)
  @mock.patch.object(artifact_operations, 'set_artifact_content', autospec=True)
  @mock.patch.object(hashline_core, '_verify_line_hash', autospec=True)
  async def test_edit_artifact_hashline_success(
      self, mock_verify, mock_set_content, mock_get_content  # pylint: disable=unused-argument
  ):
    mock_get_content.return_value = 'line1\n'
    edit = {
        'type': 'replace_range',
        'start_anchor': '1#d6ff',
        'end_anchor': '1#d6ff',
        'content': 'modified line\n',
    }
    res = await artifact_operations.edit_artifact_hashline(
        artifact_key='key',
        edits=[hashline_pydantic.HashlineEditSchema(**edit)],  # pyrefly: ignore[bad-argument-type]
        tool_context=self.mock_context,
    )
    self.assertEqual(res['status'], 'success')
    mock_set_content.assert_called_once()

  @mock.patch.object(artifact_operations, 'get_artifact_content', autospec=True)
  async def test_get_first_conflict_block_hashline_success(
      self, mock_get_content
  ):
    expected_markers = [
        '<<<<<<<\n',
        'ours\n',
        '|||||||\n',
        'base\n',
        '=======\n',
        'theirs\n',
        '>>>>>>>\n',
    ]
    mock_get_content.return_value = ''.join(expected_markers)
    res = await artifact_operations.get_first_conflict_block_hashline(
        artifact_key='key', tool_context=self.mock_context
    )
    self.assertEqual(res['status'], 'success')
    for m in expected_markers:
      self.assertIn(m, res['result'])  # pyrefly: ignore[bad-argument-type]

  @mock.patch.object(artifact_operations, 'get_artifact_content', autospec=True)
  async def test_get_first_conflict_block_hashline_no_conflict(
      self, mock_get_content
  ):
    mock_get_content.return_value = 'normal content without conflicts\n'
    res = await artifact_operations.get_first_conflict_block_hashline(
        artifact_key='key', tool_context=self.mock_context
    )
    self.assertEqual(res['status'], 'success')
    self.assertIsNone(res['result'])
    self.assertEqual(res['message'], 'No conflict blocks found.')

  @mock.patch.object(artifact_operations, 'get_artifact_content', autospec=True)
  async def test_get_first_conflict_block_hashline_nested_truncation(
      self, mock_get_content
  ):
    num_lines = (artifact_operations.DEFAULT_TRUNCATION_MARGIN * 2) + 50
    large_inner_lines = [f'ours_inner{i}\n' for i in range(num_lines)]
    mock_result = (
        ['<<<<<<< outer\n', 'ours_outer\n', '<<<<<<< inner\n']
        + large_inner_lines
        + [
            '>>>>>>> inner\n',
            '||||||| base_outer\n',
            'base_outer\n',
            '=======\n',
            'theirs_outer\n',
            '>>>>>>> outer\n',
        ]
    )
    mock_get_content.return_value = ''.join(mock_result)

    res = await artifact_operations.get_first_conflict_block_hashline(
        artifact_key='key', tool_context=self.mock_context
    )
    self.assertEqual(res['status'], 'success')
    self.assertIn('Omitted ', res['result'])  # pyrefly: ignore[bad-argument-type]

  @mock.patch.object(
      artifact_operations, 'edit_artifact_hashline', autospec=True
  )
  @mock.patch.object(
      artifact_operations, 'get_first_conflict_block_hashline', autospec=True
  )
  async def test_resolve_conflict_hashline_success(
      self, mock_get_conflict, mock_edit
  ):
    mock_edit.return_value = {'status': 'success', 'message': 'edited'}
    mock_get_conflict.return_value = {'status': 'success', 'result': None}

    res = await artifact_operations.resolve_conflict_hashline(
        artifact_key='key', edits=[], tool_context=self.mock_context
    )
    self.assertEqual(res['status'], 'success')
    self.assertIsNone(res['next_conflict_block'])


if __name__ == '__main__':
  absltest.main()
