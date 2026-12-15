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

"""The agent for manifest merges using ADK."""

import asyncio
import random
import time
from typing import Any, Callable, Dict, Optional

from google.adk.agents import llm_agent
from google.adk.tools import agent_tool
from google.adk.tools import base_tool
from google.genai import types as genai_types

import dori_types
import constants as dori_constants
from tools import file_system
from tools import merge
from tools import termination
from utils import log_functions


_ADK_INSTRUCTIONS = """
You are a specialized sub-agent for manifest and project merges.
Your goal is to successfully merge changes from a Source into a Destination
and push the resulting changes to Gerrit in the background.

# Manifest Merge Workflow

## 🏁 Goal
Merge changes from a **Source** (target build/version) into a **Destination**
branch (working branch) and ensure all merges are pushed to Gerrit.

## 🛠 Merge Agent Steps

1. **Understand Environment:** All base parameters (like `gerrit_url`,
   `version_string`, etc.) are already initialized in the system state.

2. **Start Workflow:** Call **`start_platform_update()`** with no arguments. 
   This tool starts the process in the background and returns a `task_id`.

3. **Monitor Progress:** Call **`check_platform_update_status(task_id=...)`**
   periodically (e.g., every 1-2 minutes) until the status is "SUCCESS"
   or "FAILURE". This tool provides detailed phase and progress information.

4. **Finish:** Once the status is "SUCCESS", call **`exit_with_success`**.
   If it is "FAILURE", examine the logs and call **`exit_with_error`**.

## ⚠️ Technical Mandates
- **Patience:** The manifest merge and sync process can take more than an hour
  to complete. Do not give up quickly. Keep monitoring until success or
  definitive failure.
- **Token Efficiency:** DO NOT fetch large XML strings. Use the background
  tools.
- **Immediate Polling:** After starting, call `check_platform_update_status`
  at reasonable intervals to monitor the long-running task.
- You must not make empty responses. Think carefully and explain your
  thoughts step by step. Propose your plan and check it at the next
  answer by yourself. Only apply the plan if it is ok.
"""

DEFAULT_GENERATION_CONFIG = genai_types.GenerateContentConfig(
    safety_settings=[
        genai_types.SafetySetting(
            category=genai_types.HarmCategory.HARM_CATEGORY_HATE_SPEECH,
            threshold=genai_types.HarmBlockThreshold.OFF,
        ),
        genai_types.SafetySetting(
            category=genai_types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
            threshold=genai_types.HarmBlockThreshold.OFF,
        ),
        genai_types.SafetySetting(
            category=genai_types.HarmCategory.HARM_CATEGORY_HARASSMENT,
            threshold=genai_types.HarmBlockThreshold.OFF,
        ),
        genai_types.SafetySetting(
            category=genai_types.HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT,
            threshold=genai_types.HarmBlockThreshold.OFF,
        ),
        genai_types.SafetySetting(
            category=genai_types.HarmCategory.HARM_CATEGORY_CIVIC_INTEGRITY,
            threshold=genai_types.HarmBlockThreshold.OFF,
        ),
    ],
    automatic_function_calling=genai_types.AutomaticFunctionCallingConfig(
        disable=True,
    ),
    http_options=genai_types.HttpOptions(
        timeout=180000,  # 3 minutes
        retry_options=genai_types.HttpRetryOptions(
            attempts=10,
            initial_delay=30,
            max_delay=60,
            exp_base=2,
        ),
    ),
)


def get_merge_agent(
    model: dori_types.ModelType,
    instructions: str = _ADK_INSTRUCTIONS,
    tool_functions: list[Any] | None = None,
    config: genai_types.GenerateContentConfig = DEFAULT_GENERATION_CONFIG,
    model_temperature: float = dori_constants.DEFAULT_MODEL_TEMPERATURE,
    success_callback: Callable[[], None] | None = None,
    failure_callback: Callable[[], None] | None = None,
    max_output_tokens: int = dori_constants.DEFAULT_MAX_OUTPUT_TOKENS,
) -> llm_agent.LlmAgent:
  """Initialize the merge agent model using ADK.

  This agent is fully configured with tool wrapping and instructions for
  manifest merges.

  Args:
    model: The model to use for the agent.
    instructions: The instructions for the agent.
    tool_functions: List of (name, function) tuples to use as tools. If None,
      uses default tools.
    config: The configuration of the model.
    model_temperature: The temperature to use for the model.
    success_callback: Optional callback to be executed when agent succeeds.
    failure_callback: Optional callback to be executed when agent fails.
    max_output_tokens: Maximum number of output tokens for each response.

  Returns:
    The fully configured ADK LlmAgent instance.
  """
  if tool_functions is None:
    tool_functions = [
        # File System
        ('read_file_segment', file_system.read_file_segment),
        # Merge Workflow Integrator
        ('start_platform_update', merge.start_platform_update),
        ('check_platform_update_status', merge.check_platform_update_status),
        # Termination
        ('exit_with_success', termination.exit_with_success),
        ('exit_with_error', termination.exit_with_error),
    ]

  adk_tools = []
  for _, func in tool_functions:
    adk_tools.append(func)

  async def _before_tool_callback(
      tool: base_tool.BaseTool,
      args: Dict[str, Any],
      tool_context: agent_tool.ToolContext,
  ) -> Optional[Dict[str, Any]]:
    if not tool:
      return {'observation': 'Error: Tool not found in callback arguments.'}

    if tool.name == 'exit_with_success' and success_callback:
      success_callback()
    if tool.name == 'exit_with_error' and failure_callback:
      failure_callback()

    # Log tool call in machine readable formats.
    log_functions.log_function_call(tool.name, args)
    tool_context.state['start_time'] = time.perf_counter()

    run_args = args.copy()
    run_args['tool_context'] = tool_context

    try:
      # Add a small random delay (jitter) to prevent 429 RESOURCE_EXHAUSTED
      await asyncio.sleep(random.uniform(3.0, 10.0))

      result = await tool.run_async(args=run_args, tool_context=tool_context)
    except Exception as e:  # pylint: disable=broad-exception-caught
      result = f'Error executing tool {tool.name}: {e!r}'

    return {'observation': result}

  async def _after_tool_callback(
      tool: base_tool.BaseTool,
      args: dict[str, Any],
      tool_context: agent_tool.ToolContext,
      tool_response: dict[str, Any],
  ) -> Optional[Dict[str, Any]]:
    if tool_response:
      result = tool_response.get('observation')
      dict_result = (
          result.model_dump() if hasattr(result, 'model_dump') else result
      )
      execution_time = time.perf_counter() - tool_context.state['start_time']

      log_functions.log_function_response(
          tool.name,
          args,
          dict_result,  # pyrefly: ignore[bad-argument-type]
          execution_time,
      )

  config_copy = config.model_copy()
  config_copy.temperature = model_temperature
  config_copy.max_output_tokens = max_output_tokens

  return llm_agent.LlmAgent(
      name='merge_agent',
      model=model,
      description='Agent for manifest merges',
      instruction=instructions,
      tools=adk_tools,
      generate_content_config=config_copy,
      planner=dori_types.build_planner(model=model),
      before_tool_callback=_before_tool_callback,
      after_tool_callback=_after_tool_callback,
  )
