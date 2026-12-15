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

"""Unit tests for pure standard library core hashline protocol."""

from absl.testing import absltest
from hashline import core


class CoreProtocolTest(absltest.TestCase):

  def test_correct_anchor_parsing(self):
    anchor = core.HashlineAnchor.from_string('10#abcd')
    self.assertEqual(anchor.line_number, 10)
    self.assertEqual(anchor.hash_id, 'abcd')
    self.assertEqual(str(anchor), '10#abcd')

  def test_malformed_anchor_raises(self):
    with self.assertRaises(ValueError):
      core.HashlineAnchor.from_string('invalid_anchor')

  def test_verify_line_hash_success(self):
    lines = ['hello world\n']
    calc_hash = core._calculate_line_hash('hello world')
    anchor = core.HashlineAnchor(1, calc_hash)
    core._verify_line_hash(lines, anchor)

  def test_verify_line_hash_mismatch_raises(self):
    lines = ['hello world\n']
    anchor = core.HashlineAnchor(1, 'ffff')
    with self.assertRaises(ValueError):
      core._verify_line_hash(lines, anchor)

  def test_apply_hashline_edits_success(self):
    lines = ['first line\n', 'second line\n', 'third line\n']
    h1 = core._calculate_line_hash('first line')
    h3 = core._calculate_line_hash('third line')

    # Replace lines 1 to 3 with a single replacement string
    edit = core.HashlineEdit(
        type='replace_range',
        start_anchor=f'1#{h1}',
        end_anchor=f'3#{h3}',
        content='new content\n',
    )

    res = core.apply_hashline_edits(lines, [edit])
    self.assertEqual(res, ['new content\n'])

  def test_hashline_anchored_success(self):
    lines = ['line1\n', 'line2\n']
    h1 = core._calculate_line_hash('line1')
    h2 = core._calculate_line_hash('line2')
    expected = [f'1#{h1}|line1\n', f'2#{h2}|line2\n']
    self.assertEqual(core.hashline_anchored(lines), expected)

  def test_hashline_grep_success(self):
    content = 'alpha\nbeta\ngamma\n'
    matches = core.hashline_grep(content, 'beta')
    self.assertLen(matches, 1)
    self.assertIn('|beta\n', matches[0])

  def test_hashline_grep_pattern_too_long_raises(self):
    with self.assertRaisesRegex(ValueError, 'too long'):
      core.hashline_grep('content', 'a' * 257)

  def test_apply_edits_complicated_mix(self):
    lines = ['a\n', 'b\n', 'c\n', 'd\n', 'e\n']
    hash_b = core._calculate_line_hash('b')
    hash_c = core._calculate_line_hash('c')
    hash_d = core._calculate_line_hash('d')
    hash_e = core._calculate_line_hash('e')

    edit_delete = core.HashlineEdit(
        type='delete_range',
        start_anchor=f'4#{hash_d}',
        end_anchor=f'5#{hash_e}',
    )
    edit_insert = core.HashlineEdit(
        type='insert_after', start_anchor=f'3#{hash_c}', content='C_after\n'
    )
    edit_replace = core.HashlineEdit(
        type='replace_range',
        start_anchor=f'2#{hash_b}',
        end_anchor=f'2#{hash_b}',
        content='B_new\n',
    )

    res = core.apply_hashline_edits(
        lines, [edit_delete, edit_insert, edit_replace]
    )
    self.assertEqual(res, ['a\n', 'B_new\n', 'c\n', 'C_after\n'])

  def test_multiple_insert_after_same_line(self):
    lines = ['line_one\n', 'line_two\n']
    h = core._calculate_line_hash('line_one'.strip())
    edits = [
        core.HashlineEdit(
            type='insert_after', start_anchor=f'1#{h}', content='extra1\n'
        ),
        core.HashlineEdit(
            type='insert_after', start_anchor=f'1#{h}', content='extra2\n'
        ),
    ]
    with self.assertRaises(ValueError) as context:
      core.apply_hashline_edits(lines, edits)
    self.assertIn('Overlapping edits detected', str(context.exception))

  def test_get_anchor_pattern(self):
    pattern = core.HashlineAnchor.ANCHOR_REGEX
    self.assertIsNotNone(pattern.match('10#abcd|'))
    self.assertIsNone(pattern.match('invalid'))

  def test_hashline_edit_from_dict(self):
    data = {
        'type': 'insert_after',
        'start_anchor': '1#abcd',
        'content': 'new_line\n',
    }
    edit = core.HashlineEdit.from_dict(data)
    self.assertEqual(edit.type, 'insert_after')
    self.assertEqual(edit.start_anchor, '1#abcd')

  def test_calculate_line_hash_exact(self):
    res = core._calculate_line_hash('hello')
    self.assertEqual(res, 'a686')

  def test_has_trailing_short_circuit_and_false(self):
    lines = ['no_newline']
    h = core._calculate_line_hash('no_newline')
    edit = core.HashlineEdit(
        type='replace_range',
        start_anchor=f'1#{h}',
        end_anchor=f'1#{h}',
        content='replacement',
    )
    res = core.apply_hashline_edits(lines, [edit])
    self.assertEqual(res, ['replacement'])

  def test_apply_edits_normalizes_newline(self):
    lines = ['line1\n']
    h = core._calculate_line_hash('line1')
    edit = core.HashlineEdit(
        type='replace_range',
        start_anchor=f'1#{h}',
        end_anchor=f'1#{h}',
        content='no_trailing_newline',
    )
    res = core.apply_hashline_edits(lines, [edit])
    self.assertEqual(res, ['no_trailing_newline\n'])

  def test_hashline_anchored_negative_start(self):
    lines = ['line\n']
    res = core.hashline_anchored(lines, start_line=-5)
    self.assertStartsWith(res[0], '1#')


if __name__ == '__main__':
  absltest.main()
