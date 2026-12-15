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

import re
from absl.testing import absltest

from utils import truncation


class TruncationTest(absltest.TestCase):

  def test_truncate_text_no_truncation(self):
    text = 'Hello\nWorld!'
    self.assertEqual(truncation.truncate_text(text), text)

  def test_truncate_text_with_line_truncation(self):
    long_str = 'A' * 600
    truncated = truncation.truncate_text(long_str)
    self.assertEndsWith(truncated, '...')
    self.assertLen(truncated, 515)

  def test_truncate_line_list(self):
    lines = ['Line ' + str(i) for i in range(305)]
    res = truncation.truncate_line_list(lines)
    self.assertLen(res, 301)
    self.assertEqual(res[-1], '... truncated due to size')

  def test_truncate_with_context_missing_pattern(self):
    lines = ['line 1', 'line 2']
    res, is_truncated = truncation.truncate_with_context(
        lines, ['NOT_FOUND'], 1
    )
    self.assertEqual(res, lines)
    self.assertFalse(is_truncated)

  def test_truncate_with_context_margin_overlapping(self):
    lines = ['header 1', 'content', 'header 2']
    res, is_truncated = truncation.truncate_with_context(
        lines, ['header 1', 'header 2'], 1
    )
    self.assertEqual(res, lines)
    self.assertFalse(is_truncated)

  def test_truncate_with_context_omits_large_gap(self):
    lines = ['header'] + ['padding ' + str(i) for i in range(10)] + ['footer']
    res, is_truncated = truncation.truncate_with_context(
        lines, ['header', 'footer'], 1
    )
    expected = [
        'header',
        'padding 0',
        '[... Omitted 8 lines ...]\n',
        'padding 9',
        'footer',
    ]
    self.assertEqual(res, expected)
    self.assertTrue(is_truncated)

  def test_truncate_with_context_invalid_inputs(self):
    # Empty lines
    res, is_truncated = truncation.truncate_with_context([], ['pattern'], 1)
    self.assertEmpty(res)
    self.assertFalse(is_truncated)

    # Empty patterns
    res, is_truncated = truncation.truncate_with_context(['line'], [], 1)
    self.assertEqual(res, ['line'])
    self.assertFalse(is_truncated)

    # Negative margin
    res, is_truncated = truncation.truncate_with_context(['line'], ['line'], -5)
    self.assertEqual(res, ['line'])
    self.assertFalse(is_truncated)

  def test_truncate_with_context_regex(self):
    lines = ['header', '12345', 'footer']
    patterns = [re.compile(r'^\d+$')]
    res, is_truncated = truncation.truncate_with_context(lines, patterns, 0)  # pyrefly: ignore[bad-argument-type]
    expected = [
        '[... Omitted 1 lines ...]\n',
        '12345',
        '[... Omitted 1 lines ...]\n',
    ]
    self.assertEqual(res, expected)
    self.assertTrue(is_truncated)

  def test_truncate_with_context_match_all(self):
    lines = ['foo_start', 'bar', 'foo_mid', 'baz', 'foo_end']
    patterns = ['foo']
    # find_all=False preserves original behavior (first match at idx 0 only)
    res_first, _ = truncation.truncate_with_context(
        lines, patterns, 0, find_all=False  # pyrefly: ignore[bad-argument-type]
    )
    self.assertEqual(res_first, ['foo_start', '[... Omitted 4 lines ...]\n'])

    # find_all=True collects all 3 occurrences!
    res_all, _ = truncation.truncate_with_context(
        lines, patterns, 0, find_all=True  # pyrefly: ignore[bad-argument-type]
    )
    expected = [
        'foo_start',
        '[... Omitted 1 lines ...]\n',
        'foo_mid',
        '[... Omitted 1 lines ...]\n',
        'foo_end',
    ]
    self.assertEqual(res_all, expected)

  def test_truncate_with_context_all_required(self):
    lines = ['foo_start', 'padding1', 'padding2', 'foo_end']
    patterns = ['foo', 'NOT_EXISTING']
    # require_all_patterns=True fails early, returning full lines
    res_strict, is_trunc = truncation.truncate_with_context(
        lines, patterns, 0, require_all_patterns=True  # pyrefly: ignore[bad-argument-type]
    )
    self.assertEqual(res_strict, lines)
    self.assertFalse(is_trunc)

    # require_all_patterns=False collects what it can find (the 'foo' matches)
    res_best_effort, is_trunc = truncation.truncate_with_context(
        lines, patterns, 0, find_all=True, require_all_patterns=False  # pyrefly: ignore[bad-argument-type]
    )
    self.assertEqual(
        res_best_effort, ['foo_start', '[... Omitted 2 lines ...]\n', 'foo_end']
    )
    self.assertTrue(is_trunc)

  def test_truncate_with_context_landmark_indices(self):
    lines = ['line0', 'line1', 'line2', 'line3', 'line4']
    res, is_trunc = truncation.truncate_with_context(
        lines, patterns=[], margin=0, landmark_indices=[1, 3]
    )
    expected = [
        '[... Omitted 1 lines ...]\n',
        'line1',
        '[... Omitted 1 lines ...]\n',
        'line3',
        '[... Omitted 1 lines ...]\n',
    ]
    self.assertEqual(res, expected)
    self.assertTrue(is_trunc)


if __name__ == '__main__':
  absltest.main()
