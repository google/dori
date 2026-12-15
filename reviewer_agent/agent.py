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

"""The agent for reviewing the conflict resolution."""

import textwrap

from google.adk.agents import llm_agent
from google.genai import types

import dori_types
import constants as dori_constants

_AGENT_NAME = 'reviewer_agent'
_INSTRUCTION = textwrap.dedent('''\
    Your goal is to review the conflict resolution and modify it if there is any mistake.

    **Your Input:**
    Your input is a list of file paths which are modified with the conflict resolution. This is provided by the `resolution_file_paths` value in the state.

    Print the final conflict resolution, and then exit with 'done'.
    ''')



def get_reviewer_agent(
    model: dori_types.ModelType,
    max_output_tokens: int = dori_constants.DEFAULT_MAX_OUTPUT_TOKENS,
    model_temperature: float = dori_constants.DEFAULT_MODEL_TEMPERATURE,
) -> llm_agent.LlmAgent:
  """Returns the agent for reviewing the conflict resolution."""
  return llm_agent.LlmAgent(
      name=_AGENT_NAME,
      model=model,
      description='The agent for reviewing the conflict resolution.',
      instruction=_INSTRUCTION,
      tools=[],
      generate_content_config=types.GenerateContentConfig(
          max_output_tokens=max_output_tokens,
          temperature=model_temperature,
      ),
  )
