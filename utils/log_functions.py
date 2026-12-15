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

"""Functions for logging agent operations.

All logging functions in this module automatically no-op if no active log path
has been configured.
"""

import contextvars
from typing import Any

from absl import flags
from utils import log_item


_MACHINE_READABLE_LOG_PREFIX = log_item.MACHINE_READABLE_LOG_PREFIX

_AGENT_LOG_PATH_FLAG = 'agent_log_path'

_active_log_path = contextvars.ContextVar('active_log_path', default=None)


def set_log_path(path: str | None) -> None:
  """Sets the log path for the current context."""
  _active_log_path.set(path)  # pyrefly: ignore[bad-argument-type]


def _get_log_path() -> str | None:
  """Returns the log path, check contextvars first, then fallback to flags."""
  log_path = _active_log_path.get()
  if log_path:
    return log_path

  # Fallback to legacy Dori agent.par CLI flags.
  if 'agent_log_path' in flags.FLAGS:
    val = getattr(flags.FLAGS, 'agent_log_path')
    if val:
      return val
  return None


def log_agent_info(
    cl_number: int,
    branch_name: str,
    model_name: str,
    agent_type: str,
) -> None:
  """Logs agent info."""

  log_path = _get_log_path()
  if not log_path:
    return

  log_item_agent_info = log_item.LogItemAgentInfo(
      cl_number=cl_number,
      branch_name=branch_name,
      model_name=model_name,
      agent_type=agent_type,
  )
  with open(log_path, 'a') as f:
    json_line = log_item.LogItemAdapter.dump_json(log_item_agent_info).decode(
        'utf-8'
    )
    f.write(f'{_MACHINE_READABLE_LOG_PREFIX}{json_line}\n')


def log_basic_agent_info(version: str, agent_type: str) -> None:
  """Logs basic agent info."""

  log_path = _get_log_path()
  if not log_path:
    return

  log_item_basic_agent_info = log_item.LogItemBasicAgentInfo(
      version=version,
      agent_type=agent_type,
  )
  with open(log_path, 'a') as f:
    json_line = log_item.LogItemAdapter.dump_json(
        log_item_basic_agent_info
    ).decode('utf-8')
    f.write(f'{_MACHINE_READABLE_LOG_PREFIX}{json_line}\n')


def log_function_call(
    function_name: str,
    function_args: dict[str, Any],
) -> None:
  """Logs function call."""

  log_path = _get_log_path()
  if not log_path:
    return

  log_item_function_call = log_item.LogItemFunctionCall(
      function_name=function_name,
      function_args=function_args,
  )
  with open(log_path, 'a') as f:
    json_line = log_item.LogItemAdapter.dump_json(
        log_item_function_call
    ).decode('utf-8')
    f.write(f'{_MACHINE_READABLE_LOG_PREFIX}{json_line}\n')


def log_function_response(
    function_name: str,
    function_args: dict[str, Any],
    function_result: Any,
    execution_time: float,
) -> None:
  """Logs function response."""

  log_path = _get_log_path()
  if not log_path:
    return

  log_item_function_response = log_item.LogItemFunctionResponse(
      function_name=function_name,
      function_args=function_args,
      function_result=function_result,
      execution_time=execution_time,
  )
  with open(log_path, 'a') as f:
    json_line = log_item.LogItemAdapter.dump_json(
        log_item_function_response
    ).decode('utf-8')
    f.write(f'{_MACHINE_READABLE_LOG_PREFIX}{json_line}\n')


def log_llm_response(
    llm_thought: str,
    llm_response: str,
) -> None:
  """Logs LLM response."""

  log_path = _get_log_path()
  if not log_path:
    return

  log_item_llm_response = log_item.LogItemLlmResponse(
      llm_thought=llm_thought,
      llm_response=llm_response,
  )
  with open(log_path, 'a') as f:
    json_line = log_item.LogItemAdapter.dump_json(log_item_llm_response).decode(
        'utf-8'
    )
    f.write(f'{_MACHINE_READABLE_LOG_PREFIX}{json_line}\n')
