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

"""Shared types and model configuration helpers for Dori ADK."""

import dataclasses
from typing import Any

from google.adk.models import base_llm
from google.adk.models import google_llm
from google.adk.planners import built_in_planner
from google.genai import types

ModelType = base_llm.BaseLlm

_ORDERED_THINKING_LEVELS = (
    types.ThinkingLevel.MINIMAL,
    types.ThinkingLevel.LOW,
    types.ThinkingLevel.MEDIUM,
    types.ThinkingLevel.HIGH,
    types.ThinkingLevel.XHIGH,
)
_STD_THINKING_LEVELS = frozenset({
    types.ThinkingLevel.LOW,
    types.ThinkingLevel.MEDIUM,
    types.ThinkingLevel.HIGH,
})
_MINIMAL_THINKING_LEVELS = frozenset({
    types.ThinkingLevel.MINIMAL,
    types.ThinkingLevel.LOW,
    types.ThinkingLevel.MEDIUM,
    types.ThinkingLevel.HIGH,
})
_XHIGH_THINKING_LEVELS = frozenset({
    types.ThinkingLevel.LOW,
    types.ThinkingLevel.MEDIUM,
    types.ThinkingLevel.HIGH,
    types.ThinkingLevel.XHIGH,
})


@dataclasses.dataclass(frozen=True)
class ModelThinkingCapabilities:
  """Thinking parameter capabilities for a Gemini model family."""

  supports_thinking_level: bool = False
  supported_levels: frozenset[types.ThinkingLevel] = dataclasses.field(
      default_factory=frozenset
  )
  default_thinking_budget: int | None = None


_LEGACY_CAPABILITIES = ModelThinkingCapabilities(
    supports_thinking_level=False,
    supported_levels=frozenset(),
    default_thinking_budget=-1,
)
_STD_CAPABILITIES = ModelThinkingCapabilities(
    supports_thinking_level=True,
    supported_levels=_STD_THINKING_LEVELS,
    default_thinking_budget=None,
)
_MINIMAL_CAPABILITIES = ModelThinkingCapabilities(
    supports_thinking_level=True,
    supported_levels=_MINIMAL_THINKING_LEVELS,
    default_thinking_budget=None,
)
_XHIGH_CAPABILITIES = ModelThinkingCapabilities(
    supports_thinking_level=True,
    supported_levels=_XHIGH_THINKING_LEVELS,
    default_thinking_budget=None,
)

# Ordered most-specific prefix first so variants (e.g. 'gemini-4-hydrogen'
# or 'gemini-3.1-pro-preview') resolve to their family entry.
_MODEL_REGISTRY: dict[str, ModelThinkingCapabilities] = {
    'gemini-2.5-pro': _LEGACY_CAPABILITIES,
    'gemini-2.5-flash-lite': _LEGACY_CAPABILITIES,
    'gemini-2.5-flash': _LEGACY_CAPABILITIES,
    'gemini-2.': _LEGACY_CAPABILITIES,
    'gemini-1.': _LEGACY_CAPABILITIES,
    'gemini-3.8-flash': _STD_CAPABILITIES,
    'gemini-3.7-flash': _STD_CAPABILITIES,
    'gemini-3.6-flash': _MINIMAL_CAPABILITIES,
    'gemini-3.5-flash-lite': _MINIMAL_CAPABILITIES,
    'gemini-3.5-flash': _MINIMAL_CAPABILITIES,
    'gemini-3.1-flash-lite': _MINIMAL_CAPABILITIES,
    'gemini-3.1-pro': _STD_CAPABILITIES,
    'gemini-3.0-pro': _STD_CAPABILITIES,
    'gemini-3-pro': _STD_CAPABILITIES,
    'gemini-3-flash': _MINIMAL_CAPABILITIES,
    'gemini-4-hydrogen': _XHIGH_CAPABILITIES,
    'gemini-4-neon': _XHIGH_CAPABILITIES,
    'gemini-4-carbon': _STD_CAPABILITIES,
    'gemini-4-argon': _STD_CAPABILITIES,
    'gemini-4': _STD_CAPABILITIES,
}


def _get_model_capabilities(model_str: str) -> ModelThinkingCapabilities:
  """Returns the ModelThinkingCapabilities for the given model identifier."""
  normalized = model_str.lower().removeprefix('models/')
  if normalized in _MODEL_REGISTRY:
    return _MODEL_REGISTRY[normalized]
  for prefix, capabilities in _MODEL_REGISTRY.items():
    if normalized.startswith(prefix):
      return capabilities
  return _STD_CAPABILITIES


def is_gemini_model(model_name: str) -> bool:
  """Returns True if a model name string refers to a native Gemini model."""
  normalized = model_name.strip().lower().removeprefix('models/')
  return normalized.startswith('gemini-')


def build_model(
    model_name: str,
    *,
    api_key: str | None = None,
    api_base: str | None = None,
) -> ModelType:
  """Builds a BaseLlm instance (Gemini or LiteLlm) from a model name string.

  Args:
    model_name: The model name string.
    api_key: Optional API key for LiteLLM providers.
    api_base: Optional base URL for custom/LiteLLM endpoints.

  Returns:
    A BaseLlm instance for the given model.
  """
  if is_gemini_model(model_name):
    return google_llm.Gemini(model=model_name)
  # Imported lazily so that Gemini-only setups do not require litellm.
  from google.adk.models import lite_llm  # pylint: disable=g-import-not-at-top

  kwargs: dict[str, Any] = {}
  if api_key:
    kwargs['api_key'] = api_key
  if api_base:
    kwargs['api_base'] = api_base
  return lite_llm.LiteLlm(model=model_name, drop_params=True, **kwargs)


def build_planner(
    model: ModelType,
    thinking_level: types.ThinkingLevel | None = None,
) -> built_in_planner.BuiltInPlanner | None:
  """Builds a BuiltInPlanner for Gemini models.

  Args:
    model: BaseLlm instance.
    thinking_level: Optional reasoning level; when None use defaults.

  Returns:
    A BuiltInPlanner instance for the given model, or None if the model is not
    a Gemini model.
  """
  if not is_gemini_model(model.model):
    return None
  return built_in_planner.BuiltInPlanner(
      thinking_config=build_thinking_config(
          model=model,
          thinking_level=thinking_level,
      )
  )


def build_thinking_config(
    model: ModelType,
    thinking_level: types.ThinkingLevel | None = None,
) -> types.ThinkingConfig:
  """Builds a ThinkingConfig compatible across Gemini 2.5, 3, and 4 models.

  Args:
    model: Target BaseLlm instance.
    thinking_level: Optional reasoning level; when None, legacy Gemini 1.x/2.x
      models use dynamic thinking_budget=-1 while Gemini 3+ models omit
      thinking_budget and use server defaults.

  Returns:
    A configured types.ThinkingConfig instance.

  Raises:
    ValueError: If thinking_level is passed for a legacy Gemini 1.x/2.x model,
      or if thinking_level is not supported by the target model (for example,
      MINIMAL on Gemini 4 models or XHIGH on models other than
      gemini-4-hydrogen and gemini-4-neon).
  """
  capabilities = _get_model_capabilities(model.model)
  if not capabilities.supports_thinking_level:
    if thinking_level is not None:
      raise ValueError(
          f'thinking_level is not supported for legacy model {model.model!r}; '
          'omit thinking_level to use dynamic thinking_budget=-1.'
      )
    return types.ThinkingConfig(
        include_thoughts=True,
        thinking_budget=capabilities.default_thinking_budget,
    )
  if thinking_level is not None and (
      thinking_level not in capabilities.supported_levels
  ):
    supported_names = ', '.join(
        level.name
        for level in _ORDERED_THINKING_LEVELS
        if level in capabilities.supported_levels
    )
    raise ValueError(
        f'thinking_level={thinking_level.name} is not supported for model '
        f'{model.model!r}; use {supported_names}.'
    )
  return types.ThinkingConfig(
      include_thoughts=True,
      thinking_level=thinking_level,
      thinking_budget=capabilities.default_thinking_budget,
  )
