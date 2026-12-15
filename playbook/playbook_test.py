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

import pathlib

from absl.testing import absltest
from absl.testing import parameterized

from playbook import playbook


class PlaybookTest(parameterized.TestCase):

  @parameterized.named_parameters(
      (
          'with_agents',
          '/workspace/aosp/frameworks/base/_agents/dori/logging.md',
          pathlib.Path('/workspace/aosp/frameworks/base'),
      ),
      (
          'without_agents',
          '/workspace/aosp/frameworks/base/logging.md',
          pathlib.Path('/workspace/aosp/frameworks/base'),
      ),
  )
  def test_get_playbook_anchor_dir(self, path, expected):
    self.assertEqual(playbook.get_playbook_anchor_dir(path), expected)

  def test_validate_playbook_globs_valid(self):
    patterns = ['*.java', 'core/java/**/*.java', '/BUILD', '!*Test.java']
    playbook.validate_playbook_globs(patterns)

  @parameterized.named_parameters(
      ('empty_list', []),
      ('whitespace_patterns', ['', '  ']),
  )
  def test_validate_playbook_globs_empty(self, patterns):
    playbook.validate_playbook_globs(patterns)

  def test_validate_playbook_globs_negation_only(self):
    patterns = ['!*Test.java', '  !*TestCase.java  ']
    with self.assertRaisesRegex(
        playbook.PlaybookValidationError,
        'Playbook contains only negation patterns',
    ):
      playbook.validate_playbook_globs(patterns)

  def test_validate_playbook_globs_invalid_syntax(self):
    with self.assertRaisesRegex(
        playbook.PlaybookValidationError,
        r'Invalid glob patterns: .*\'!\'',
    ):
      playbook.validate_playbook_globs(['**/*', '!'])

  @parameterized.named_parameters(
      ('none', None, ['**/*']),
      ('missing_globs', {}, ['**/*']),
      ('non_globs_field', {'foo': 'bar'}, ['**/*']),
      ('globs_none', {'globs': None}, ['**/*']),
      ('string_valid', {'globs': ' *.java, *.kt ,  '}, ['*.java', '*.kt']),
      ('string_empty', {'globs': ' ,   '}, ['**/*']),
      (
          'list_valid',
          {'globs': [' **/*.java ', '', ' **/*.kt ', None]},
          ['**/*.java', '**/*.kt'],
      ),
      ('list_empty', {'globs': ['', '  ', None]}, ['**/*']),
      ('other_type', {'globs': 123}, ['**/*']),
  )
  def test_parse_globs_from_frontmatter(self, fm, expected):
    self.assertEqual(playbook.parse_globs_from_frontmatter(fm), expected)

  @parameterized.named_parameters(
      dict(
          testcase_name='unanchored_match',
          conflict_path=(
              '/workspace/aosp/frameworks/base/'
              'core/java/android/app/Activity.java'
          ),
          playbook_path=(
              '/workspace/aosp/frameworks/base/_agents/dori/logging.md'
          ),
          patterns=['*.java'],
          expected=True,
      ),
      dict(
          testcase_name='anchored_match',
          conflict_path='/workspace/aosp/frameworks/base/BUILD',
          playbook_path=(
              '/workspace/aosp/frameworks/base/_agents/dori/logging.md'
          ),
          patterns=['/BUILD'],
          expected=True,
      ),
      dict(
          testcase_name='anchored_no_match',
          conflict_path='/workspace/aosp/frameworks/base/core/BUILD',
          playbook_path=(
              '/workspace/aosp/frameworks/base/_agents/dori/logging.md'
          ),
          patterns=['/BUILD'],
          expected=False,
      ),
      dict(
          testcase_name='nested_anchored_match',
          conflict_path='/workspace/aosp/frameworks/base/tests/Activity.java',
          playbook_path=(
              '/workspace/aosp/frameworks/base/_agents/dori/logging.md'
          ),
          patterns=['tests/*.java'],
          expected=True,
      ),
      dict(
          testcase_name='nested_anchored_no_match',
          conflict_path=(
              '/workspace/aosp/frameworks/base/tests/unit/Activity.java'
          ),
          playbook_path=(
              '/workspace/aosp/frameworks/base/_agents/dori/logging.md'
          ),
          patterns=['tests/*.java'],
          expected=False,
      ),
      dict(
          testcase_name='boundary_check',
          conflict_path='/workspace/aosp/frameworks/native/core/Activity.java',
          playbook_path=(
              '/workspace/aosp/frameworks/base/_agents/dori/logging.md'
          ),
          patterns=['**/*'],
          expected=False,
      ),
      dict(
          testcase_name='negation_match',
          conflict_path='/workspace/aosp/frameworks/base/Activity.java',
          playbook_path=(
              '/workspace/aosp/frameworks/base/_agents/dori/logging.md'
          ),
          patterns=['*.java', '!*Test.java'],
          expected=True,
      ),
      dict(
          testcase_name='negation_no_match',
          conflict_path='/workspace/aosp/frameworks/base/ActivityTest.java',
          playbook_path=(
              '/workspace/aosp/frameworks/base/_agents/dori/logging.md'
          ),
          patterns=['*.java', '!*Test.java'],
          expected=False,
      ),
  )
  def test_evaluate_glob_match(
      self, conflict_path, playbook_path, patterns, expected
  ):
    self.assertEqual(
        playbook.evaluate_glob_match(
            conflict_file_path=conflict_path,
            playbook_file_path=playbook_path,
            patterns=patterns,
        ),
        expected,
    )

  def test_evaluate_glob_match_invalid_patterns(self):
    conflict = '/workspace/aosp/frameworks/base/Activity.java'
    playbook_path = '/workspace/aosp/frameworks/base/_agents/dori/logging.md'
    with self.assertRaisesRegex(
        playbook.PlaybookValidationError,
        r'Failed to compile globs \[\'!\'\] for playbook',
    ):
      playbook.evaluate_glob_match(
          conflict_file_path=conflict,
          playbook_file_path=playbook_path,
          patterns=['!'],
      )

  @parameterized.named_parameters(
      dict(
          testcase_name='valid_frontmatter',
          content="---\nglobs: '*.java'\n---\n# Instructions\nSome rules.",
          expected_fm={'globs': '*.java'},
          expected_content='# Instructions\nSome rules.',
      ),
      dict(
          testcase_name='no_frontmatter',
          content='# Instructions\nSome rules.',
          expected_fm=None,
          expected_content='# Instructions\nSome rules.',
      ),
      dict(
          testcase_name='malformed_frontmatter_missing_close',
          content="---\nglobs: '*.java'\n# Instructions",
          expected_exception=playbook.PlaybookValidationError,
          expected_regex='Malformed frontmatter',
      ),
      dict(
          testcase_name='malformed_yaml',
          content='---\nmalformed: :\n---\n# Instructions',
          expected_exception=playbook.PlaybookValidationError,
          expected_regex='Failed to parse YAML frontmatter',
      ),
      dict(
          testcase_name='invalid_type',
          content='---\n- not a dict\n---\n# Instructions',
          expected_exception=playbook.PlaybookValidationError,
          expected_regex='must be a dictionary',
      ),
      dict(
          testcase_name='size_limit',
          content='a' * 10241,
          expected_exception=playbook.PlaybookValidationError,
          expected_regex='exceeds size limit',
      ),
  )
  def test_parse_playbook_file(
      self,
      content,
      expected_fm=None,
      expected_content=None,
      expected_exception=None,
      expected_regex=None,
  ):
    temp_dir = self.create_tempdir()
    file_path = temp_dir.create_file('rules.md', content=content)
    if expected_exception:
      with self.assertRaisesRegex(expected_exception, expected_regex):  # pyrefly: ignore[bad-argument-type]
        playbook.parse_playbook_file(file_path.full_path)
    else:
      fm, parsed_content = playbook.parse_playbook_file(file_path.full_path)
      self.assertEqual(fm, expected_fm)
      self.assertEqual(parsed_content, expected_content)

  def test_discover_playbooks(self):
    temp_dir = self.create_tempdir()
    root_path = pathlib.Path(temp_dir.full_path)

    global_pb = root_path / '_agents' / 'dori' / 'global.md'
    global_pb.parent.mkdir(parents=True, exist_ok=True)
    global_pb.write_text('# Global Rules', encoding='utf-8')

    sub_dir = root_path / 'sub'
    sub_pb_dir = sub_dir / '_agents' / 'dori'
    sub_pb_dir.mkdir(parents=True, exist_ok=True)

    logging_pb = sub_pb_dir / 'logging.md'
    logging_pb.write_text(
        "---\nglobs: '*.java'\n---\n# Logging Rules", encoding='utf-8'
    )

    build_pb = sub_pb_dir / 'build.md'
    build_pb.write_text(
        "---\nglobs: '*.bp'\n---\n# Build Rules", encoding='utf-8'
    )

    conflict_file = sub_dir / 'conflict.java'

    playbooks = playbook.discover_playbooks(
        conflict_file_path=conflict_file, root_dir=root_path
    )

    self.assertLen(playbooks, 2)
    self.assertEqual(
        playbooks,
        [
            (logging_pb.resolve(), '# Logging Rules'),
            (global_pb.resolve(), '# Global Rules'),
        ],
    )

  def test_discover_playbooks_raises_on_invalid(self):
    temp_dir = self.create_tempdir()
    root_path = pathlib.Path(temp_dir.full_path)

    sub_dir = root_path / 'sub'
    sub_pb_dir = sub_dir / '_agents' / 'dori'
    sub_pb_dir.mkdir(parents=True, exist_ok=True)

    # Create an invalid playbook (oversized)
    large_pb = sub_pb_dir / 'large.md'
    large_pb.write_text('a' * 10241, encoding='utf-8')

    conflict_file = sub_dir / 'conflict.java'

    with self.assertRaises(playbook.PlaybookValidationError):
      playbook.discover_playbooks(
          conflict_file_path=conflict_file, root_dir=root_path
      )

  def test_discover_playbooks_custom_max_size(self):
    temp_dir = self.create_tempdir()
    root_path = pathlib.Path(temp_dir.full_path)

    sub_dir = root_path / 'sub'
    sub_pb_dir = sub_dir / '_agents' / 'dori'
    sub_pb_dir.mkdir(parents=True, exist_ok=True)

    pb = sub_pb_dir / 'custom.md'
    pb.write_text('---\nglobs: "*"\n---\n' + ('a' * 500), encoding='utf-8')
    conflict_file = sub_dir / 'conflict.java'

    # Should raise when limit is 100 bytes
    with self.assertRaises(playbook.PlaybookValidationError):
      playbook.discover_playbooks(
          conflict_file_path=conflict_file,
          root_dir=root_path,
          max_size_bytes=100,
      )

    # Should pass when limit is 1000 bytes
    res = playbook.discover_playbooks(
        conflict_file_path=conflict_file,
        root_dir=root_path,
        max_size_bytes=1000,
    )
    self.assertLen(res, 1)

  def test_discover_playbooks_boundary_safety(self):
    temp_dir = self.create_tempdir()
    root_path = pathlib.Path(temp_dir.full_path) / 'root'
    root_path.mkdir()

    outside_file = pathlib.Path(temp_dir.full_path) / 'outside.java'

    playbooks = playbook.discover_playbooks(
        conflict_file_path=outside_file, root_dir=root_path
    )
    self.assertEmpty(playbooks)

  def test_discover_playbooks_equal_paths_returns_empty(self):
    temp_dir = self.create_tempdir()
    root_path = pathlib.Path(temp_dir.full_path)

    playbooks = playbook.discover_playbooks(
        conflict_file_path=root_path, root_dir=root_path
    )
    self.assertEmpty(playbooks)

  def test_stack_playbooks(self):
    p1 = (pathlib.Path('/root/_agents/dori/global.md'), '# Global Rules')
    p2 = (
        pathlib.Path('/root/sub/_agents/dori/logging.md'),
        '# Logging Rules',
    )

    stacked = playbook.stack_playbooks([p2, p1], 'CLI extra')

    expected = (
        '[Playbook File: /root/_agents/dori/global.md]\n'
        '# Global Rules\n\n'
        '[Playbook File: /root/sub/_agents/dori/logging.md]\n'
        '# Logging Rules\n\n'
        '[Run-specific Instructions]\n'
        'CLI extra'
    )
    self.assertEqual(stacked, expected)

  def test_stack_playbooks_no_extra(self):
    p1 = (pathlib.Path('/root/_agents/dori/global.md'), '# Global Rules')
    stacked = playbook.stack_playbooks([p1], None)
    expected = (
        '[Playbook File: /root/_agents/dori/global.md]\n# Global Rules'
    )
    self.assertEqual(stacked, expected)


if __name__ == '__main__':
  absltest.main()
