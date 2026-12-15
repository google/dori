# Copyright 2026 Google LLC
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

"""Tests for dori_consent."""

import json
from unittest import mock

from absl.testing import absltest
from absl.testing import flagsaver

import dori_consent

_GEMINI_MODEL = "gemini-3.8-flash"
_NON_GEMINI_MODEL = "openai/gpt-4o"


class DoriConsentTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    config_home = self.create_tempdir().full_path
    self.enter_context(
        mock.patch.dict("os.environ", {"XDG_CONFIG_HOME": config_home})
    )
    self.consent_path = dori_consent.get_consent_path()
    self.enter_context(flagsaver.flagsaver(model_name=_GEMINI_MODEL))

  def test_check_consent_saves_when_user_agrees(self):
    with mock.patch("builtins.input", return_value="y") as mock_input:
      dori_consent.check_consent()
    mock_input.assert_called_once()
    self.assertTrue(dori_consent.has_consent())

  def test_check_consent_skips_prompt_when_already_consented(self):
    dori_consent.save_consent()
    with mock.patch("builtins.input") as mock_input:
      dori_consent.check_consent()
    mock_input.assert_not_called()

  def test_check_consent_exits_when_user_declines(self):
    for side_effect in (["n"], [""], EOFError):
      with self.subTest(side_effect=side_effect):
        with mock.patch("builtins.input", side_effect=side_effect):
          with self.assertRaises(SystemExit) as cm:
            dori_consent.check_consent()
        self.assertEqual(cm.exception.code, 1)
        self.assertFalse(dori_consent.has_consent())

  def test_check_consent_prompts_again_on_version_mismatch(self):
    self.consent_path.parent.mkdir(parents=True)
    self.consent_path.write_text(
        json.dumps({
            "consented": True,
            "version": dori_consent.CONSENT_VERSION - 1,
        })
    )
    with mock.patch("builtins.input", return_value="y") as mock_input:
      dori_consent.check_consent()
    mock_input.assert_called_once()
    self.assertTrue(dori_consent.has_consent())

  def test_check_consent_with_revoke_flag_revokes_and_exits(self):
    dori_consent.save_consent()
    with flagsaver.flagsaver(revoke_consent=True):
      with mock.patch("builtins.input") as mock_input:
        with self.assertRaises(SystemExit) as cm:
          dori_consent.check_consent()
    mock_input.assert_not_called()
    self.assertEqual(cm.exception.code, 0)
    self.assertFalse(dori_consent.has_consent())

  def test_check_consent_with_accept_flag_does_not_prompt_or_persist(self):
    with flagsaver.flagsaver(accept_consent=True):
      with mock.patch("builtins.input") as mock_input:
        dori_consent.check_consent()
    mock_input.assert_not_called()
    self.assertFalse(self.consent_path.exists())

  def test_check_consent_prompts_only_for_gemini_models(self):
    for model_name, should_prompt in (
        ("gemini-3.8-flash", True),
        ("models/gemini-3.1-pro-preview", True),
        ("Gemini-2.5-Pro", True),
        ("gemini/gemini-2.5-pro", True),
        ("vertex_ai/gemini-2.5-pro", True),
        ("openrouter/google/gemini-2.5-flash", True),
        ("openai/gpt-4o", False),
        ("anthropic/claude-sonnet-4", False),
        ("ollama/llama3", False),
    ):
      with self.subTest(model_name=model_name):
        with flagsaver.flagsaver(model_name=model_name):
          with mock.patch("builtins.input", return_value="n") as mock_input:
            if should_prompt:
              with self.assertRaises(SystemExit):
                dori_consent.check_consent()
            else:
              dori_consent.check_consent()
        self.assertEqual(mock_input.called, should_prompt)
        self.assertFalse(self.consent_path.exists())

  def test_check_consent_uses_model_name_from_config_file(self):
    for model_name, should_prompt in (
        (_GEMINI_MODEL, True),
        (_NON_GEMINI_MODEL, False),
    ):
      with self.subTest(model_name=model_name):
        config_file = self.create_tempfile(
            content=json.dumps({"model_name": model_name})
        )
        with flagsaver.flagsaver(config=config_file.full_path):
          with mock.patch("builtins.input", return_value="n") as mock_input:
            if should_prompt:
              with self.assertRaises(SystemExit):
                dori_consent.check_consent()
            else:
              dori_consent.check_consent()
        self.assertEqual(mock_input.called, should_prompt)

  def test_check_consent_with_revoke_flag_revokes_for_non_gemini_model(self):
    dori_consent.save_consent()
    with flagsaver.flagsaver(revoke_consent=True, model_name=_NON_GEMINI_MODEL):
      with self.assertRaises(SystemExit) as cm:
        dori_consent.check_consent()
    self.assertEqual(cm.exception.code, 0)
    self.assertFalse(dori_consent.has_consent())


if __name__ == "__main__":
  absltest.main()
