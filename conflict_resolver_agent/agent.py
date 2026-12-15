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

"""The agent for resolving a merge conflict."""

import os
import pathlib
import textwrap
import time
from typing import Any

from absl import logging
from google.adk.agents import callback_context as context
from google.adk.agents import llm_agent
from google.adk.models import llm_response as adk_llm_response
from google.adk.tools import agent_tool
from google.adk.tools import base_tool
from google.genai import types

import dori_types
import constants as dori_constants
from context_miner_agent import agent as context_miner_agent
from tools import artifact_operations
from utils import conflict as conflict_utils
from utils import log_functions
from playbook import playbook

_AGENT_NAME = 'conflict_resolver_agent'

_INSTRUCTION = textwrap.dedent("""\
    You are a top-tier software engineer tasked with resolving Git merge conflicts.

    Conflict file path: {conflict_file_path}

    ### Terminology
    - **base**: The common ancestor version.
    - **upstream**: Incoming remote changes.
    - **downstream**: Local HEAD changes.

    ### 1. Syntax Safety & Boundary Rules
    - **Fragmented Boundaries:** Conflict markers (`<<<<<<<`) can split statements arbitrarily. A `{`, `[`, or `(` opened inside a marker may be closed **outside** the marker.
    - **Absolute Rule on Brackets:** DO NOT synthesize extra closing tokens (like `}`) to seal unclosed scopes. Appending fabricated syntax endings is unconditionally forbidden. Let the external string structure close itself!
    - **Context Verification:** Use `read_artifact_hashline` only if a syntax scope (`{`, `(`, `[`) is split across the conflict marker.

    ### 2. Conflict Types & Hard Strategic Actions
    * **Type A: Modify vs. Deletion (Surgical Merging)**
      - **Empty Side (Active Deletion):** If one side (like `upstream`) in the conflict marker is empty or stripped of `base` statements, **this is an active command to delete the snippet**! It is NOT a passive "no change". Discard the base statements entirely. Do not passively trust the remaining peer revision.
      - **Adjacent Deletion + Addition:** If `upstream` deleted `base` content, and `downstream` added new snippets directly above/below it, **you must enforce the upstream deletion** (dropping the base content) while keeping only the fresh addition. Do not resurrect deleted base content!
      - **Surgical Removal:** If `upstream` removes a specific sub-field, argument, or line from `base`, and `downstream` modifies surrounding syntax, you **MUST surgically excise the deleted part** from your combined output! Do not silently resurrect items deleted by `upstream`!

    * **Type B: Independent Additions (ORDERING RULE)**
      - Both sides contribute new items (functions, fields, imports).
      - **Strict Protocol:** You MUST preserve BOTH additions. You MUST concatenate them in the explicit order: **`upstream` additions FIRST, followed by `downstream` additions LAST**. Never deviate from this sequence, unless the downstream logic depends on the upstream code being executed first.

    * **Type C: Commenting Out vs. Stale Base Form**
      - **Implicit Uncommenting Hazard:** If `downstream` comments out/disables original `base` statements (`// old_logic`), and `upstream` inserted new lines nearby, **you can still add the upstream code but you must leave the statements commented out**! Never uncomment disabled lines just because `upstream` still references their raw `base` template.

    * **Type D: Inline Resource/Metadata Competition (e.g., strings.xml)**
      - **Text/Localization Override:** Do NOT judge the "linguistic quality" or "friendliness" of two competing localized strings or tags!
      - **Priority:** The `upstream` repository represents validated global/product approvals. In files like `strings.xml`, you **MUST select the `upstream` definition** unconditionally over `downstream` when IDs match.

    * **Type E: Inline Semantics**
      - Direct competition on identical expression fragments. Select the safer engineering construct or combine left-to-right.

    ### 3. Workflow Steps (Mandatory Protocol)
    Resolve conflict blocks one at a time until none remain:

    1. **Start:** Call `get_first_conflict_metadata`, then `get_first_conflict_block_hashline` for the first block.
    2. **Stay local:** Block responses already include surrounding context lines. Call `read_artifact_hashline` only to see the rest of a syntax scope (`{`, `(`, `[`) split across a marker. NEVER read the whole file, read ahead to later blocks, or search for where lines moved; the reference checks in Steps 4 and 6 are the only other lookups allowed.
    3. **Context mining (at most once per conflict resolution task):** Call `context_miner_agent` (passing `resolver_root_dir`, `conflict_file_path`, `is_git_repo`, and the block) only when one side renamed or changed the signature of code defined in another file while the other side still uses the old form. Pass only the conflict block, not questions or commands. Do not call it for one-sided deletions (apply Type A), non-code lists, or self-contained conflicts. If you call it, follow these rules over its hint.
    4. **Resolve:** Call `resolve_conflict_hashline` for the current block. Compare `upstream` and `downstream` against `base` using only the block, its adjacent context lines, and your reference checks; deduplicate a line only if it already appears there. Keep your reasoning brief and do not debate whether lines moved between blocks.
       - **Reference checks:** Only when your resolution removes or adds an import or declaration (not when it only uses a name), grep the affected names together in one grep using alternation, and do not repeat the same search within a block. Keep a removed entity that is still used, treat a declaration as a duplicate only if its full signature matches, note outside uses to fix in Step 6, and include any adjacent line your resolution leaves unmatched in the edit range.
       - **Grep patterns:** `grep_artifact_hashline` returns only the matched text, so use a whole-word pattern that captures the full line, such as `[^\\n]*\\b(NAME1|NAME2)\\b[^\\n]*`.
    5. **Next block:** The response includes `next_conflict_block`; resolve it directly in your next `resolve_conflict_hashline` call. If the history was compacted and its anchors are not visible, call `get_first_conflict_block_hashline` (not `read_artifact_hashline` or `grep_artifact_hashline`). Always invoke tools through structured function calls, never as plain text.
    6. **Finish:** When `next_conflict_block` is `None`, fix the rest of the file only if needed, in a single `edit_artifact_hashline` call; otherwise output your final response without calling more tools. Line numbers shift as blocks are resolved, so re-grep the names you need right before editing to get fresh anchors. You may call `read_artifact_hashline` on a small window around a grep hit to see a multi-line definition or call and get its end anchor.
       - **Imports:** Add imports for names your kept code uses but the file does not import (grep the import lines, e.g., `^import [^\\n]*`).
       - **Signatures:** This applies when your resolution reflects a function signature change (a different number or types of parameters), whether it changes the definition or only a call to a function defined elsewhere. Make the other calls in this file match: apply the same change to the other calls of that function (except calls that match another overload), and check calls in the surrounding lines that still pass the removed or changed argument against their definitions in this file. A call that no longer matches its definition is broken by this merge, even if neither side of the conflict changed that call, so update it.

    ### 4. Custom Instructions (Precedence)
    If extra instructions from a more specific directory (lower in the stack) conflict with broader directory instructions (higher in the stack), the more specific/later instructions MUST take precedence.

    {resolver_extra_instructions?}

    **Final Response Format:**
    Provide a final response which summarizes how you resolved the conflicts. Or if you failed to resolve the conflicts, please output the error message from the tool.
  """)


async def _before_conflict_resolver_callback(
    callback_context: context.CallbackContext,
) -> types.Content | None:
  """Operations to perform before the conflict resolver agent is called.

  Load the conflict file content to the artifact and set up the session state.

  Args:
    callback_context: The callback context of the agent.

  Returns:
    types.Content if the agent should be skipped, None otherwise.
  """

  def _skip_content(message: str) -> types.Content:
    """Creates a types.Content object for skipping this agent."""
    return types.Content(
        parts=[types.Part(text=f'{message}, skipping the agent.')],
        role='model',
    )

  # Check if the conflict resolver agent should be skipped.
  conflict_file_path = callback_context.state.get('conflict_file_path')
  if not conflict_file_path:
    return _skip_content('State conflict_file_path is not set correctly')
  root_dir = callback_context.state.get('resolver_root_dir')
  if not root_dir:
    return _skip_content('State resolver_root_dir is not set correctly')

  abs_file_path = os.path.join(root_dir, conflict_file_path)
  if not os.path.isfile(abs_file_path):
    return _skip_content(f'{abs_file_path} is not an existing file')
  if not conflict_utils.file_has_conflict(abs_file_path=abs_file_path):
    return _skip_content(f'No conflicts found in {abs_file_path}')

  # Clear the state of the previous run.
  for key in ['summary', 'conflict_resolver_output']:
    callback_context.state[key] = None

  await artifact_operations.read_file_to_artifact(
      file_path=abs_file_path,
      artifact_key=conflict_file_path,
      context=callback_context,
  )
  artifact_operations.backup_file(abs_file_path)
  callback_context.state['conflict_blocks'] = (
      conflict_utils.get_conflict_blocks(
          abs_file_path=abs_file_path,
      )
  )
  logging.info('Conflict blocks: %s', callback_context.state['conflict_blocks'])
  logging.info('Is git repo: %s', callback_context.state['is_git_repo'])

  # Customized Playbooks discovery & stacking.
  enable_playbook = callback_context.state.get('enable_playbook', False)
  # Get original CLI instructions
  cli_extra_instructions = callback_context.state.get(
      'resolver_original_extra_instructions'
  )

  # Default to original CLI instructions first.
  callback_context.state['resolver_extra_instructions'] = cli_extra_instructions

  if not enable_playbook:
    return None

  try:
    abs_root = pathlib.Path(root_dir).resolve()
    abs_conflict = (abs_root / conflict_file_path).resolve()
    logging.info(
        'Discovering playbooks for %s (root: %s)',
        abs_conflict,
        abs_root,
    )
    max_size_kb = callback_context.state.get(
        'resolver_max_playbook_size_kb', playbook.DEFAULT_MAX_PLAYBOOK_SIZE_KB
    )
    matched_playbooks = playbook.discover_playbooks(
        conflict_file_path=abs_conflict,
        root_dir=abs_root,
        max_size_bytes=max_size_kb * 1024,
    )
    stacked_instructions = playbook.stack_playbooks(
        matched_playbooks, cli_extra_instructions
    )
    callback_context.state['resolver_extra_instructions'] = stacked_instructions
    if matched_playbooks:
      logging.info('Discovered %s matching playbooks.', len(matched_playbooks))
  except playbook.PlaybookValidationError:
    logging.exception('Fatal: Invalid playbook encountered.')
    raise
  except Exception:  # pylint: disable=broad-except
    logging.exception('Failed to discover customized playbooks.')

  return None


async def _after_conflict_resolver_callback(
    callback_context: context.CallbackContext,
) -> None:
  """Move the conflict resolver agent output to the top level.

  We always return None from this callback, because we only want to save the
  output to the state. Instead of overriding the final response.

  Args:
    callback_context: The callback context of the agent.

  Returns:
    None.
  """
  resolver_output = callback_context.state.get('conflict_resolver_output')
  if resolver_output and isinstance(resolver_output, types.Content):
    callback_context.state['summary'] = resolver_output.parts[0].text  # pyrefly: ignore[unsupported-operation]
  elif resolver_output:
    callback_context.state['summary'] = str(resolver_output)
  conflict_file_path = callback_context.state['conflict_file_path']
  abs_file_path = os.path.join(
      callback_context.state['resolver_root_dir'], conflict_file_path
  )
  await artifact_operations.store_artifact_to_file(
      artifact_key=conflict_file_path,
      file_path=abs_file_path,
      context=callback_context,
  )
  return None


async def _before_tool_callback(
    tool: base_tool.BaseTool,
    args: dict[str, Any],
    tool_context: agent_tool.ToolContext,
) -> Any | None:
  """Logs function call before execution (no-op if agent_log_path is unset)."""
  # log_functions checks log_path internally and no-ops if unset.
  log_functions.log_function_call(tool.name, args)
  tool_context.state['start_time'] = time.perf_counter()
  return None


async def _after_tool_callback(
    tool: base_tool.BaseTool,
    args: dict[str, Any],
    tool_context: agent_tool.ToolContext,
    tool_response: dict[str, Any],
) -> dict[str, Any] | None:
  """Logs function response and latency after execution (no-op if agent_log_path is unset)."""
  if tool_response:
    result = (
        tool_response.get('observation')
        if 'observation' in tool_response
        else tool_response
    )
    dict_result = (
        result.model_dump() if hasattr(result, 'model_dump') else result
    )
    start_time = tool_context.state.get('start_time', time.perf_counter())
    execution_time = time.perf_counter() - start_time
    # log_functions checks log_path internally and no-ops if unset.
    log_functions.log_function_response(
        tool.name,
        args,
        dict_result,  # pyrefly: ignore[bad-argument-type]
        execution_time,
    )
  return None


async def _after_model_callback(
    *,
    callback_context: Any,
    llm_response: adk_llm_response.LlmResponse,
) -> adk_llm_response.LlmResponse | None:
  """Logs LLM thought and response after generation (no-op if agent_log_path is unset)."""
  del callback_context  # Unused.
  thought = ''
  response_text = ''
  if hasattr(llm_response, 'content') and llm_response.content:
    for part in getattr(llm_response.content, 'parts', []):
      text = getattr(part, 'text', None)
      if text:
        if getattr(part, 'thought', False):
          thought += text
        else:
          response_text += text
  # log_functions checks log_path internally and no-ops if unset.
  log_functions.log_llm_response(
      llm_thought=thought, llm_response=response_text
  )
  return None


def get_conflict_resolver_agent(
    model: dori_types.ModelType,
    thinking_level: types.ThinkingLevel | None = None,
    max_output_tokens: int = dori_constants.DEFAULT_MAX_OUTPUT_TOKENS,
    model_temperature: float = dori_constants.DEFAULT_MODEL_TEMPERATURE,
) -> llm_agent.LlmAgent:
  """Returns the agent for resolving conflicts.

  Args:
    model: Target BaseLlm instance.
    thinking_level: Optional reasoning level; when None, defaults to dynamic
      thinking budget on models that support it.
    max_output_tokens: Maximum number of output tokens for each response.
    model_temperature: The temperature to use for the model.

  Returns:
    The configured conflict resolver LlmAgent.
  """
  context_miner = context_miner_agent.get_context_miner_agent(
      model=model,
      thinking_level=thinking_level,
      max_output_tokens=max_output_tokens,
      model_temperature=model_temperature,
  )
  context_miner_tool = agent_tool.AgentTool(agent=context_miner)
  return llm_agent.LlmAgent(
      name=_AGENT_NAME,
      model=model,
      description='The agent for resolving conflicts.',
      output_key='conflict_resolver_output',
      instruction=_INSTRUCTION,
      tools=[
          artifact_operations.get_first_conflict_metadata,
          artifact_operations.read_artifact_hashline,
          artifact_operations.grep_artifact_hashline,
          artifact_operations.get_first_conflict_block_hashline,
          artifact_operations.resolve_conflict_hashline,
          artifact_operations.edit_artifact_hashline,
          context_miner_tool,
      ],
      generate_content_config=types.GenerateContentConfig(
          max_output_tokens=max_output_tokens,
          temperature=model_temperature,
          http_options=types.HttpOptions(
              retry_options=types.HttpRetryOptions(
                  attempts=10,
                  initial_delay=1.0,
                  max_delay=60.0,
                  exp_base=2,
              ),
          ),
      ),
      planner=dori_types.build_planner(
          model=model,
          thinking_level=thinking_level,
      ),
      before_agent_callback=_before_conflict_resolver_callback,
      after_agent_callback=_after_conflict_resolver_callback,
      before_tool_callback=_before_tool_callback,
      after_tool_callback=_after_tool_callback,
      after_model_callback=_after_model_callback,
  )
