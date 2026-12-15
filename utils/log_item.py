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

"""Log item for Dori agent."""

import dataclasses
import datetime
import enum
from typing import Annotated, Any, Literal

import pydantic


MACHINE_READABLE_LOG_PREFIX = '##LOG_ITEM## '


class AgentType(enum.Enum):
  """Agent type for Dori agent."""
  LEGACY = 'legacy'
  MERGE_AGENT = 'merge_agent'
  BUILD_ERROR_FIXER = 'build_error_fixer'
  CONFLICT_RESOLVER = 'conflict_resolver'


@dataclasses.dataclass(frozen=True)
class BaseLogItem:
  """Base log item for Dori agent.

  Attributes:
    timestamp: The timestamp of the log item.
  """
  timestamp: str = dataclasses.field(
      default_factory=lambda: datetime.datetime.now(
          datetime.timezone.utc
      ).isoformat()
  )


@dataclasses.dataclass(frozen=True)
class LogItemAgentInfo(BaseLogItem):
  """Agent info log item for Dori agent.

  Attributes:
    log_type: The type of the log item (agent_info).
    cl_number: The version of the Agent code.
    branch_name: The branch name of the agent run.
    model_name: The model name of the agent run.
    agent_type: The type of the agent run (legacy or adk).
  """
  log_type: Literal['agent_info'] = 'agent_info'
  cl_number: int = 0
  branch_name: str = ''
  model_name: str = ''
  agent_type: str = ''


@dataclasses.dataclass(frozen=True)
class LogItemBasicAgentInfo(BaseLogItem):
  """Basic agent info log item for Dori agent.

  Attributes:
    log_type: The type of the log item (basic_agent_info).
    version: The version of the Agent code.
    agent_type: The type of the agent run.
  """
  log_type: Literal['basic_agent_info'] = 'basic_agent_info'
  version: str = ''
  agent_type: str = ''


@dataclasses.dataclass(frozen=True)
class LogItemFunctionCall(BaseLogItem):
  """Function call log item for Dori agent.

  Attributes:
    log_type: The type of the log item (function_call).
    function_name: The name of the function.
    function_args: The arguments of the function.
  """
  log_type: Literal['function_call'] = 'function_call'
  function_name: str = ''
  function_args: dict[str, Any] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass(frozen=True)
class LogItemFunctionResponse(BaseLogItem):
  """Function response log item for Dori agent.

  Attributes:
    log_type: The type of the log item (function_response).
    function_name: The name of the function.
    function_args: The arguments of the function.
    function_result: The result of the function.
    execution_time: The execution time of the function.
  """
  log_type: Literal['function_response'] = 'function_response'
  function_name: str = ''
  function_args: dict[str, Any] = dataclasses.field(default_factory=dict)
  function_result: Any = None
  execution_time: float = 0.0


@dataclasses.dataclass(frozen=True)
class LogItemLlmResponse(BaseLogItem):
  """LLM response log item for Dori agent.

  Attributes:
    log_type: The type of the log item (llm_response).
    llm_thought: The thought of the LLM.
    llm_response: The response of the LLM.
  """
  log_type: Literal['llm_response'] = 'llm_response'
  llm_thought: str = ''
  llm_response: str = ''


@dataclasses.dataclass(frozen=True)
class LogItemTokenUsage(BaseLogItem):
  """Token usage log item for Dori agent.

  Attributes:
    log_type: The type of the log item (token_usage).
    prompt_token_count: Number of tokens in the prompt.
    cached_content_token_count: Number of tokens from cached content.
    candidates_token_count: Number of tokens in generated candidates.
    thoughts_token_count: Number of tokens used for thinking/reasoning.
    total_token_count: Total number of tokens used in the session.
  """
  log_type: Literal['token_usage'] = 'token_usage'
  prompt_token_count: int = 0
  cached_content_token_count: int = 0
  candidates_token_count: int = 0
  thoughts_token_count: int = 0
  total_token_count: int = 0


LogItemType = Annotated[
    LogItemAgentInfo
    | LogItemBasicAgentInfo
    | LogItemFunctionCall
    | LogItemFunctionResponse
    | LogItemLlmResponse
    | LogItemTokenUsage,
    pydantic.Field(discriminator='log_type'),
]

LogItemAdapter = pydantic.TypeAdapter(LogItemType)
