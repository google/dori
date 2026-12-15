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

"""Stats plugin for Dori."""

import dataclasses
import json
import logging
import os
from typing import Optional, override

from google.adk.agents import invocation_context as InvocationContext
from google.adk.models import llm_response as LlmResponse
from google.adk.plugins import base_plugin
from google.genai import types as genai_types


def _format_token_usage(
    prompt: Optional[int] = 0,
    candidates: Optional[int] = 0,
    tool_use: Optional[int] = 0,
    thoughts: Optional[int] = 0,
) -> str:
  """Formats token usage into a comma-separated string, omitting zeros."""
  parts = []
  if prompt:
    parts.append(f'Input: {prompt}')
  if candidates:
    parts.append(f'Output: {candidates}')
  if tool_use:
    parts.append(f'Tool Prompt: {tool_use}')
  if thoughts:
    parts.append(f'Thoughts: {thoughts}')

  return ', '.join(parts) if parts else 'None'


@dataclasses.dataclass
class InvocationStats:
  """Stats for a single agent invocation."""

  prompt_tokens: int = 0
  """The total number of tokens in the prompt."""

  candidates_tokens: int = 0
  """The total number of tokens in the generated candidates."""

  tool_use_tokens: int = 0
  """The number of tokens in the results from tool executions.

  Note: This may be 0 if the model attributes tool results to prompt_tokens
  instead of a separate tool prompt bucket, which is common in some models.
  """

  thoughts_tokens: int = 0
  """The number of tokens that were part of the model's generated 'thoughts'."""

  def accumulate_usage(
      self, meta: genai_types.GenerateContentResponseUsageMetadata
  ) -> None:
    """Accumulates token usage from LLM metadata."""
    self.prompt_tokens += meta.prompt_token_count or 0
    self.candidates_tokens += meta.candidates_token_count or 0
    self.tool_use_tokens += meta.tool_use_prompt_token_count or 0
    self.thoughts_tokens += meta.thoughts_token_count or 0

  def to_dict(self) -> dict[str, int]:
    """Returns a dictionary representation of the stats, omitting zero values."""
    return {k: v for k, v in dataclasses.asdict(self).items() if v > 0}

  def format_summary(self) -> list[str]:
    """Generates the total summary report for token usage, omitting zero values."""
    usage_line = _format_token_usage(
        self.prompt_tokens,
        self.candidates_tokens,
        self.tool_use_tokens,
        self.thoughts_tokens,
    )
    return [
        '--- Agent Token Usage Summary ---',
        f'TOTAL Token Usage - {usage_line}',
        '-------------------------------',
    ]


class StatsPlugin(base_plugin.BasePlugin):
  """Stats plugin for Dori."""

  def __init__(
      self, name: str = 'stats_plugin', output_file: Optional[str] = None
  ):
    """Initializes the stats plugin.

    Args:
      name: The name of the plugin instance.
      output_file: Optional path to write structured stats in JSON format.
    """
    super().__init__(name)
    self.output_file = output_file
    self._stats = InvocationStats()

  @property
  def stats(self) -> InvocationStats:
    """Returns accumulated stats across all model calls in the session."""
    return self._stats

  @override
  async def after_model_callback(
      self,
      *,
      callback_context,
      llm_response: LlmResponse.LlmResponse,
  ) -> None:
    """Log LLM response after receiving from model and accumulate tokens."""
    if not llm_response.usage_metadata:
      return None

    self._stats.accumulate_usage(llm_response.usage_metadata)

    meta = llm_response.usage_metadata
    usage_line = _format_token_usage(
        meta.prompt_token_count,
        meta.candidates_token_count,
        meta.tool_use_prompt_token_count,
        meta.thoughts_token_count,
    )
    logging.info('Token Usage - %s', usage_line)
    return None

  @override
  async def after_run_callback(
      self, *, invocation_context: InvocationContext.InvocationContext
  ) -> Optional[None]:
    """Generate summary report and save stats to file if requested."""
    for line in self.stats.format_summary():
      logging.info(line)

    if self.output_file:
      try:
        dirname = os.path.dirname(self.output_file)
        if dirname:
          os.makedirs(dirname, exist_ok=True)
        with open(self.output_file, 'w') as f:
          json.dump(self.stats.to_dict(), f, indent=2)
      except IOError:
        logging.exception('Failed to write stats to %s', self.output_file)

    return None
