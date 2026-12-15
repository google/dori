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

""""The root agent for Dori merge conflict resolver."""

import os

import google.auth
from google.genai import types as genai_types

import dori_types
import constants as dori_constants
import orchestrator
from build_error_fix_agent import agent as build_error_fix_agent
from conflict_resolver_agent import agent as conflict_resolver_agent


_MODEL_NAME = 'gemini-3.8-flash'
_GCP_PROJECT_ID = ''
_GCP_LOCATION = 'global'


def root_agent(
    model_name: str | dori_types.ModelType = _MODEL_NAME,
    gcp_project_id: str = _GCP_PROJECT_ID,
    gcp_location: str = _GCP_LOCATION,
    thinking_level: genai_types.ThinkingLevel | None = None,
    api_key: str | None = None,
    api_base: str | None = None,
    max_output_tokens: int = dori_constants.DEFAULT_MAX_OUTPUT_TOKENS,
    model_temperature: float = dori_constants.DEFAULT_MODEL_TEMPERATURE,
) -> orchestrator.OrchestratorAgent:
  """Returns the root agent for Dori merge conflict resolver.

  Args:
    model_name: The model name string, or an already constructed model.
    gcp_project_id: The GCP project ID to use for the agent.
    gcp_location: The GCP location to use for the agent.
    thinking_level: The thinking level to use for the agent.
    api_key: Optional API key for LiteLLM providers.
    api_base: Optional base URL for custom/LiteLLM endpoints.
    max_output_tokens: Maximum number of output tokens for each response.
    model_temperature: The temperature to use for the model.

  Returns:
    The root agent for Dori merge conflict resolver.
  """
  model = (
      dori_types.build_model(model_name, api_key=api_key, api_base=api_base)
      if isinstance(model_name, str)
      else model_name
  )
  setup_vertex_ai = dori_types.is_gemini_model(model.model)

  if setup_vertex_ai:
    if 'GOOGLE_API_KEY' not in os.environ:
      os.environ['GOOGLE_GENAI_USE_VERTEXAI'] = 'true'
      try:
        _, project_id = google.auth.default()
        if project_id:
          gcp_project_id = project_id
      except Exception:  # pylint: disable=broad-exception-caught
        pass
      os.environ['GOOGLE_CLOUD_PROJECT'] = gcp_project_id
      os.environ['GOOGLE_CLOUD_LOCATION'] = gcp_location
    else:
      os.environ['GOOGLE_GENAI_USE_VERTEXAI'] = 'false'

  build_error_fixer = build_error_fix_agent.get_build_error_fix_agent(
      model=model,
      thinking_level=thinking_level,
      max_output_tokens=max_output_tokens,
      model_temperature=model_temperature,
  )
  conflict_resolver = conflict_resolver_agent.get_conflict_resolver_agent(
      model=model,
      thinking_level=thinking_level,
      max_output_tokens=max_output_tokens,
      model_temperature=model_temperature,
  )
  return orchestrator.OrchestratorAgent(
      name='root_agent',
      build_error_fixer=build_error_fixer,
      conflict_resolver=conflict_resolver,
  )
