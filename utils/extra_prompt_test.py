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

"""Tests for extra_prompt."""

import os
import tempfile
from absl.testing import absltest
from utils import extra_prompt


class ExtraPromptTest(absltest.TestCase):

  def test_read_extra_prompt_success(self):
    with tempfile.NamedTemporaryFile(mode='w', delete=False) as f:
      f.write('hello world')
      temp_path = f.name

    try:
      content = extra_prompt.read_extra_prompt(temp_path)
      self.assertEqual(content, 'hello world')
    finally:
      os.remove(temp_path)

  def test_read_extra_prompt_too_long_truncates_middle(self):
    head_marker = 'HEAD_INSTRUCTION\n'
    middle_header = (
        '\n==========overlays/custom-sys/packages/modules/Bluetooth/foo.cc\n'
    )
    tail_marker = '\nTAIL_CULPRIT_COMMIT'
    filler = 'a' * extra_prompt.MAX_EXTRA_PROMPT_LENGTH
    too_long_content = (
        f'{head_marker}{filler}{middle_header}{filler}{tail_marker}'
    )
    with tempfile.NamedTemporaryFile(mode='w', delete=False) as f:
      f.write(too_long_content)
      temp_path = f.name

    try:
      content = extra_prompt.read_extra_prompt(temp_path)
      self.assertNotEqual(content, '')
      self.assertTrue(content.startswith(head_marker))
      self.assertTrue(content.endswith(tail_marker))
      self.assertIn('Truncated', content)
      self.assertIn(
          '==========overlays/custom-sys/packages/modules/Bluetooth/foo.cc',
          content,
      )
    finally:
      os.remove(temp_path)

  def test_read_extra_prompt_not_found(self):
    content = extra_prompt.read_extra_prompt('/non/existent/path')
    self.assertEqual(content, '')

  def test_read_extra_prompt_empty_path(self):
    content = extra_prompt.read_extra_prompt('')
    self.assertEqual(content, '')


if __name__ == '__main__':
  absltest.main()
