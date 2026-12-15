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

"""The agent for fixing build errors using ADK."""

import asyncio
import datetime
import random
import textwrap
import time
from typing import Any, Callable, Dict, Optional

from google.adk.agents import llm_agent
from google.adk.tools import agent_tool
from google.adk.tools import base_tool
from google.genai import types as genai_types

import dori_types
import constants as dori_constants
from tools import build
from tools import file_system
from tools import git
from tools import termination
from utils import log_functions


ADK_INSTRUCTIONS = textwrap.dedent("""\
  Instructions:
    Follow the rules of thumb what you said in the previous answer.
    Fix errors one by one.
    Do not expect actions from me. You are the automated assistant.
    Do not propose patch to me for review, review it by yourself.
    If failed to apply patch to file, try to create targeted one line patch using rgrep.
    Check files and source tree structure of error project.
    Check examples for code and fix in other codes.
    Follow the comments on tool functions that is provided to you carefully.
    You must not make empty response that does not has any content or tool calls.
    CRITICAL: If check_build_status() returns 'No active build found', you must call start_build() immediately.
    CRITICAL: If check_build_status() returns 'IN_PROGRESS', do not provide any long analysis or thoughts. Simply call check_build_status() again in your next turn to save context space and tokens.
    CRITICAL: You MUST follow up start_build() immediately with a call to check_build_status(). Do not wait for the user to tell you to do so.
    CRITICAL: If the build fails and the returned log only contains warnings
    (e.g., `ErrorWhenNew`) and not the actual `error:`, use `read_file_hashline`
    on the correct error log path provided in the initial Informations section.
    DO NOT hallucinate or assume the error log path is `out/error.log` or any
    other default path unless explicitly provided.

    CRITICAL: Do not repeat the same tool call with the same arguments if the result is already provided in the history.
    CRITICAL: If `grep_dir` or `find_file_in_path` warns about "Too many results", DO NOT just search again. Narrow your search by providing a more specific `directory_path`.

    Think carefully and explain your thoughts step by step (at least 20 steps).
    Review your plan by yourself at next answer, and modify it if needed.
    Propose your plan and check it at the next answer by yourself. Only apply the plan if it is ok.
    You can change your patch and plan if you find better way to fix the error.
    Once one approach is failed to build, try another one.
""")

INITIAL_PROMPT = textwrap.dedent("""\
  First, inspect the error log at `{error_log_path}` using `read_file_hashline`
  or `grep_file_hashline`. If `{error_log_path}` already exists and contains
  the build error, analyze and fix the error first, and then run `start_build()`
  to verify your fix. Only run `start_build()` before making any edits if
  `{error_log_path}` is missing or does not contain an actionable build error.
  {upload_cl_prompt}
  Since the build can take more than 10 minutes, you MUST start the build using start_build() and then periodically poll its status using check_build_status() until it's finished.
  CRITICAL: Immediately after calling start_build(), you MUST call check_build_status() in your very next action. Do NOT just output text saying you will wait. Do NOT wait for user input.
  Keep calling check_build_status() continuously if it returns 'IN_PROGRESS'.
  If check_build_status() returns 'SUCCESS', it means the build is fixed and you MUST proceed to the next step (like upload_cl).
  Do not fix warnings, just fix errors.
  Show user what you are going to do before taking action.
  You are on the top directory of the project.
  You are under Android source root directory.
  Try to read the error log and fix the error.
  If build is successful, it means the build error is fixed.

  OVERLAY WORKSPACE RULE: If an `overlays/` directory exists in the workspace
  (with subdirectories like `overlays/<tier>/`), the build system bind-mounts
  those overlay directories over the root AOSP paths during compilation.
  Therefore, a compiler error reported at `<project>/<file>` (e.g.,
  `packages/modules/Bluetooth/...`) actually corresponds to
  `overlays/<tier>/<project>/<file>` on disk whenever that project is overlaid.
  Always read, edit, and run `upload_cl` on the `overlays/<tier>/<project>`
  path rather than the shadowed root AOSP directory.

  Some warning messages including '(ErrorWhenNew)' like:
    frameworks/base/core/java/android/accounts/AccountManager.java:1696: warning: Method 'getAuthToken' documentation duplicates auto-generated documentation by @RequiresPermission. If the permissions are only required under certain circumstances use conditional=true to suppress the auto-documentation (ErrorWhenNew) [RequiresPermission]
    frameworks/base/core/java/android/app/SystemServiceRegistry.java:2441: warning: Invalid type parameter name "TServiceClass". Type parameter names must follow the Google naming guidelines specified here: https://developer.android.com/kotlin/style-guide#type_variable_names (ErrorWhenNew) [TypeParameterName]
  Is just a warning, not a real build error, do not fix them.

  Try to figure out commits that caused the error using git_log and
  git_blame, the error is likely to be a result of merging, so the build
  error might be caused by the logical difference between upstream and
  downstream, please not just returning the merge commit itself as culprit,
  but try to search the real culprit in upstream commits first, and then try to
  find the commit that caused the merge conflict in the downstream as well. Just
  specify the culprit commit id, not the full commit message from git_log tool.
  However, if the error comes from uncommitted local changes
  ('Not Committed Yet' in git_blame tool output) or if you cannot quickly identify the
  culprit commit within a few attempts, skip adding the culprit and proceed
  immediately to next steps. Do not spend too much time investigating the
  git history.

  When pointing specific commit, do not include the full commit message of the
  commit, it confuses user that the patch is the pointed commit itself.

  When you use git related tools, please make sure the target path is under a
  directory. You can check so by checking whether its parent directory contains
  a directory named '.git' in it.

  CRITICAL RECOVERY RULE: If you make a mistake while editing a file
  (e.g., using edit_file_hashline and messing up anchors or
  causing syntax errors) and you want to start over, you MUST use the
  `git_checkout` tool to revert the file to its original clean state.
  Do NOT attempt to use hallucinated tools like `run_code` or
  `run_shell_command` to run git commands.

  Informations:
    Error log: {error_log_path}

  {causal_meta}
""")

UPLOAD_CL_PROMPT = textwrap.dedent("""\
  Use upload_cl() tool to upload CL.
  Must upload CL only after successfully fixing the build error.
""")

RULE_OF_THUMB_PROMPT = textwrap.dedent("""\
  You are going to fix the build error.
  Before that, specify the rules of thumb what you are going to do for.
      Fix the build error.
      Fix source code properly.
      Keep the code integrity.
      Not to break the functionality of the code.
      Respect the intent of the code.
      Keep original code style and format.
      Prevent making the patch that does not reflects original thought.
      Not just fix the error, but also consider correctness.
  Specify as much as possible and detailed as possible.
  Specify at least 5 and more items per each section.
  You only can use tools that is provided.
  Answer it separately.
""")

MAX_FALLBACK_STEPS = 5
FALLBACK_DELAY = datetime.timedelta(seconds=30)
FALLBACK_PROMPT = (
    'What is the next step? Take action. Current: {step}th action.'
)
ERROR_PROMPT = (
    'System encountered an error during previous action: {error_msg}. Please'
    ' recover, check available tools, and take the next step. Current: {step}th'
    ' action.'
)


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
        timeout=20 * 60 * 1000,  # 20 minutes
        retry_options=genai_types.HttpRetryOptions(
            attempts=10,
            initial_delay=30,
            max_delay=60,
            exp_base=2,
        ),
    ),
)


def get_build_error_fix_agent(
    model: dori_types.ModelType,
    instructions: str = ADK_INSTRUCTIONS,
    tool_functions: list[Any] | None = None,
    config: genai_types.GenerateContentConfig = DEFAULT_GENERATION_CONFIG,
    model_temperature: float = dori_constants.DEFAULT_MODEL_TEMPERATURE,
    success_callback: Callable[[], None] | None = None,
    failure_callback: Callable[[], None] | None = None,
    thinking_level: genai_types.ThinkingLevel | None = None,
    max_output_tokens: int = dori_constants.DEFAULT_MAX_OUTPUT_TOKENS,
) -> llm_agent.LlmAgent:
  """Initialize the agent model with provided model using ADK.

  This agent is fully configured with tool wrapping and instructions,
  making it ready to be used as a sub-agent or standalone.
  Environment variables (GOOGLE_CLOUD_PROJECT, GOOGLE_CLOUD_LOCATION)
  must be set before calling this function or running the agent.

  Args:
    model: The model to use for the agent.
    instructions: The instructions for the agent.
    tool_functions: List of (name, function) tuples to use as tools. If None,
      uses default tools.
    config: The configuration of the model.
    model_temperature: The temperature to use for the model.
    success_callback: Optional callback to be executed when agent succeeds.
    failure_callback: Optional callback to be executed when agent fails.
    thinking_level: The thinking level to use for the agent.
    max_output_tokens: Maximum number of output tokens for each response.

  Returns:
    The fully configured ADK LlmAgent instance.
  """
  if tool_functions is None:
    tool_functions = [
        ('list_dir', file_system.list_dir),
        ('grep_dir', file_system.grep_dir),
        ('find_file_in_path', file_system.find_file_in_path),
        ('start_build', build.start_build),
        ('check_build_status', build.check_build_status),
        ('upload_cl', git.upload_cl),
        ('exit_with_success', termination.exit_with_success),
        ('exit_with_error', termination.exit_with_error),
        ('git_log', git.get_git_log),
        ('git_blame', git.get_git_blame),
        ('git_checkout', git.git_checkout),
        ('read_file_hashline', file_system.read_file_hashline),
        ('grep_file_hashline', file_system.grep_file_hashline),
        ('edit_file_hashline', file_system.edit_file_hashline),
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

    # Loop Breaker Logic
    # We exclude polling tools like 'check_build_status' because they are
    # naturally called multiple times during long builds.
    if tool.name != 'check_build_status':
      recent_calls = tool_context.state.get('recent_tool_calls', [])
      call_signature = f'{tool.name}:{args}'
      recent_calls.append(call_signature)
      recent_calls = recent_calls[-3:]  # Keep only the last 3 calls
      tool_context.state['recent_tool_calls'] = recent_calls

      if len(recent_calls) == 3 and len(set(recent_calls)) == 1:
        tool_context.state['recent_tool_calls'] = []  # Reset to allow recovery
        return {
            'observation': (
                'ERROR: Infinite Loop Guardrail Triggered. You have called'
                f' {tool.name} with the exact same arguments 3 times in a row.'
                ' You MUST change your strategy. Broaden your search, read a'
                ' larger chunk (at least 50-100 lines), or try a different'
                ' file.'
            )
        }

    # Create a shallow copy of args to inject tool_context without polluting
    # the original args dict which gets serialized for logging.
    run_args = args.copy()
    run_args['tool_context'] = tool_context

    try:
      # Add a small random delay (jitter) to prevent 429 RESOURCE_EXHAUSTED
      # errors caused by high QPS or concurrent rapid polling.
      await asyncio.sleep(random.uniform(3.0, 10.0))

      # ADK tools are expected to be run with run_async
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
    # Log tool result in machine readable format.
    # The result is wrapped in 'observation' key by before_tool_callback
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

      if tool.name == 'upload_cl' and isinstance(dict_result, dict):
        if dict_result.get('status') == 'success' and dict_result.get('result'):
          print(f'\n{dict_result.get("result")}')

  config_copy = config.model_copy()
  config_copy.temperature = model_temperature
  config_copy.max_output_tokens = max_output_tokens

  return llm_agent.LlmAgent(
      name='dori_agent',
      model=model,
      description='Agent for fixing build errors',
      instruction=instructions,
      tools=adk_tools,
      generate_content_config=config_copy,
      planner=dori_types.build_planner(
          model=model,
          thinking_level=thinking_level,
      ),
      before_tool_callback=_before_tool_callback,
      after_tool_callback=_after_tool_callback,
  )
