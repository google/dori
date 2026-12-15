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

import json
import os
import tempfile
import unittest
from unittest import mock

from absl.testing import absltest
from google.adk.agents import callback_context as CallbackContext
from google.adk.agents import invocation_context as InvocationContext
from google.adk.models import llm_response as LlmResponse
from google.genai import types as genai_types

from utils import stats_plugin


class InvocationStatsTest(unittest.TestCase):

  def test_accumulate_usage(self):
    stats = stats_plugin.InvocationStats()
    meta = genai_types.GenerateContentResponseUsageMetadata(
        prompt_token_count=10,
        candidates_token_count=20,
        tool_use_prompt_token_count=5,
        thoughts_token_count=2,
    )
    stats.accumulate_usage(meta)
    self.assertEqual(stats.prompt_tokens, 10)
    self.assertEqual(stats.candidates_tokens, 20)
    self.assertEqual(stats.tool_use_tokens, 5)
    self.assertEqual(stats.thoughts_tokens, 2)

  def test_to_dict_omits_zeros(self):
    stats = stats_plugin.InvocationStats(prompt_tokens=10, candidates_tokens=0)
    expected = {'prompt_tokens': 10}
    self.assertEqual(stats.to_dict(), expected)

  def test_format_summary_content(self):
    stats = stats_plugin.InvocationStats(prompt_tokens=10, candidates_tokens=5)
    summary = stats.format_summary()
    self.assertTrue(any('Input: 10' in line for line in summary))
    self.assertTrue(any('Output: 5' in line for line in summary))
    self.assertFalse(any('Tool Prompt' in line for line in summary))


class StatsPluginTest(unittest.IsolatedAsyncioTestCase):

  def setUp(self):
    super().setUp()
    self.plugin = stats_plugin.StatsPlugin()

  def _create_mock_context(self):
    ctx = mock.create_autospec(
        CallbackContext.CallbackContext,
        instance=True,
        spec_set=True,
    )
    ctx.invocation_id = 'inv_123'
    return ctx

  def test_initialization(self):
    self.assertEqual(self.plugin.name, 'stats_plugin')

  async def test_aggregate_tokens_multiple_calls(self):
    ctx = self._create_mock_context()

    # Call 1: 10 in, 5 out
    resp_1 = LlmResponse.LlmResponse(
        usage_metadata=genai_types.GenerateContentResponseUsageMetadata(
            prompt_token_count=10, candidates_token_count=5
        )
    )
    # Call 2: 20 in, 10 out
    resp_2 = LlmResponse.LlmResponse(
        usage_metadata=genai_types.GenerateContentResponseUsageMetadata(
            prompt_token_count=20, candidates_token_count=10
        )
    )

    await self.plugin.after_model_callback(
        callback_context=ctx, llm_response=resp_1
    )
    await self.plugin.after_model_callback(
        callback_context=ctx, llm_response=resp_2
    )

    self.assertEqual(self.plugin.stats.prompt_tokens, 30)
    self.assertEqual(self.plugin.stats.candidates_tokens, 15)

  async def test_json_output(self):
    with tempfile.TemporaryDirectory() as tmp_dir:
      stats_file = os.path.join(tmp_dir, 'stats.json')
      plugin = stats_plugin.StatsPlugin(output_file=stats_file)

      ctx = self._create_mock_context()

      resp = LlmResponse.LlmResponse(
          usage_metadata=genai_types.GenerateContentResponseUsageMetadata(
              prompt_token_count=50, candidates_token_count=25
          )
      )

      await plugin.after_model_callback(callback_context=ctx, llm_response=resp)

      inv_ctx = mock.create_autospec(
          InvocationContext.InvocationContext, instance=True, spec_set=True
      )
      await plugin.after_run_callback(invocation_context=inv_ctx)

      self.assertTrue(os.path.exists(stats_file))
      with open(stats_file, 'r') as f:
        data = json.load(f)
        self.assertEqual(data['prompt_tokens'], 50)
        self.assertEqual(data['candidates_tokens'], 25)
        self.assertNotIn('tool_use_tokens', data)
        self.assertNotIn('thoughts_tokens', data)

  async def test_stats_accumulate_across_runs(self):
    ctx = self._create_mock_context()
    resp = LlmResponse.LlmResponse(
        usage_metadata=genai_types.GenerateContentResponseUsageMetadata(
            prompt_token_count=100
        )
    )

    # Run 1
    await self.plugin.after_model_callback(
        callback_context=ctx, llm_response=resp
    )
    self.assertEqual(self.plugin.stats.prompt_tokens, 100)

    inv_ctx = mock.create_autospec(
        InvocationContext.InvocationContext, instance=True, spec_set=True
    )
    await self.plugin.after_run_callback(invocation_context=inv_ctx)

    # Verify stats persist for subsequent runs in the same session
    self.assertEqual(self.plugin.stats.prompt_tokens, 100)

    # Run 2
    await self.plugin.after_model_callback(
        callback_context=ctx, llm_response=resp
    )
    self.assertEqual(self.plugin.stats.prompt_tokens, 200)

  async def test_cumulative_json_output_across_runs(self):
    with tempfile.TemporaryDirectory() as tmp_dir:
      stats_file = os.path.join(tmp_dir, 'stats.json')
      plugin = stats_plugin.StatsPlugin(output_file=stats_file)
      ctx = self._create_mock_context()
      inv_ctx = mock.create_autospec(
          InvocationContext.InvocationContext, instance=True, spec_set=True
      )

      # Run 1
      resp1 = LlmResponse.LlmResponse(
          usage_metadata=genai_types.GenerateContentResponseUsageMetadata(
              prompt_token_count=100, candidates_token_count=50
          )
      )
      await plugin.after_model_callback(
          callback_context=ctx, llm_response=resp1
      )
      await plugin.after_run_callback(invocation_context=inv_ctx)

      # Run 2
      resp2 = LlmResponse.LlmResponse(
          usage_metadata=genai_types.GenerateContentResponseUsageMetadata(
              prompt_token_count=200, candidates_token_count=80
          )
      )
      await plugin.after_model_callback(
          callback_context=ctx, llm_response=resp2
      )
      await plugin.after_run_callback(invocation_context=inv_ctx)

      with open(stats_file, 'r') as f:
        data = json.load(f)
        self.assertEqual(data['prompt_tokens'], 300)
        self.assertEqual(data['candidates_tokens'], 130)


if __name__ == '__main__':
  absltest.main()
