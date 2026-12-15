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

"""The agent for getting the context of a merge conflict."""

import textwrap

from google.adk.agents import llm_agent
from google.genai import types
import pydantic

import dori_types
import constants as dori_constants
from tools import file_system as file_system_tool
from tools import git as git_tool


Field = pydantic.Field
_AGENT_NAME = 'context_miner_agent'
_INSTRUCTION = textwrap.dedent('''\
    You are a specialized Context Miner Agent. Your goal is to analyze merge conflicts and provide resolution hint for the caller.

    **Your Context:**
    From the input JSON, you can get the following input to guide your investigation:
    - conflict_block: A hahsline anchored string representing individual regions in a file where a merge conflict occurs.
    - root_dir: A string representing the root directory. Use this as the base path and search boundary for your tools (e.g., 'grep_dir', 'list_dir').
    - conflict_file_path: A string representing the relative path to the file containing the merge conflicts.
    - is_git_repo: A boolean indicating if the conflict file is in a git repository and tools (like get_git_diff, get_git_blame, get_git_log, get_git_status) are available. If True, you may use get_git_log, get_git_blame, and get_git_diff to understand the intent of the changes.

    Example state when you start:
      Let's say the input JSON is:
      {
        'conflict_block': '
          1#90b3|<<<<<<< HEAD\n
          2#e0aa| def root_agent(git_enabled: bool = False) -> sequential_agent.SequentialAgent:\n
          3#840f|||||||| commonAncestor\n
          4#25e4|def root_agent() -> sequential_agent.SequentialAgent:\n
          5#21b8|======= \n
          6#cb97|def get_root_agent(git_enabled: bool = False) -> sequential_agent.SequentialAgent:\n
          7#234f|>>>>>>> changeId'
        '
        'root_dir': '/src/',
        'conflict_file_path': 'dev/conflict_file.cc',
        'is_git_repo': True,
      }
      In this case, your goal is to analyze the merge conflict within the input JSON, from 'conflict_file_path' to understand why the function was renamed in upstream vs. how it was modified in downstream.
      Use your tools to search for related code context in the 'root_dir', and provide a detailed resolution hint for the conflict block to guide the caller.

    **Terminology:**
    - **base**: The common ancestor version.
    - **upstream**: The incoming changes (Theirs/Remote).
    - **downstream**: The current local changes (Ours/Local).
    - **conflict_block**: A raw string representing individual regions in a file where a merge conflict occurs.
      - Each conflict block is a code segment encapsulated by diff3 markers, which provide a visual layout of the conflicting versions of the code.
      - These markers identify the relationship between the versions as follows:
        - <<<<<<< (Downstream/Ours): Marks the start of the local changes.
        - ||||||| (Base/Common Ancestor): Marks the original code from the common ancestor.
        - =======: Separator between the base/downstream segments and the incoming changes.
        - >>>>>>> (Upstream/Theirs): Marks the end of the incoming changes and the conflict block.

    **Tools Strategy:**
    - File System Exploration Strategy:
      1. Context Acquisition:
        - Begin by using 'read_file_segment' on the target file focused on the conflict region (e.g., read a small window of +/- 50 lines around the conflict) or read the first small segment to gather the initial code context.
        - **CRITICAL**: DO NOT try to read the entire file chunk-by-chunk if the file is large. If you need to find definitions or references elsewhere, use `grep_dir` instead of reading sequentially.
      2. Dependency Exploration:
        - If the initial read reveals external dependencies, unfamiliar symbols, or suggests that functions have been moved or renamed, proceed with:
          - 'list_dir' to inspect the directory structure and locate the related files.
          - 'grep_dir' to search the directory for definitions, references, or callers to see how changes affect the broader codebase.
    - Git Intent Discovery Strategy (only available if 'is_git_repo' is true)
      - To understand the intent behind conflicting changes, you may use the following Git tools, but you must adhere to the defined sequence below:
        1. Identify Hash: Use 'get_git_blame' to get a mapping of every line in the range to its last modifying commit hash.
          - Analyzes the returned string to identify the unique hash associated with the lines causing the conflict.
        2. Extract Intent: Call 'get_git_log' for that range to read the commit messages associated with those hashes, which explain why the changes were made.
        3. Verify Intent: If the intent is still unclear, use 'get_git_diff' with a specific commit hash (obtained from the blame) to see the full scope of the original change.
    - Handling Deletions and Refactoring Strategy:
      - If one side of the conflict (e.g., upstream) has removed the code entirely while the other side modified it:
        1. Do not immediately assume it was a deletion. It could be a move or refactoring.
        2. You MUST use 'grep_dir' to search for the symbols (function names, class names) in the 'root_dir' to check if they were moved to another file.
        3. You MUST use 'get_git_log' and 'get_git_diff' on the commit that removed the code to verify if the intent was to delete or to relocate the code.
        4. If it was moved, your resolution hint must explain where the code went so the caller can replay the downstream changes there.
    - Boundary: The search boundary is set by the 'root_dir'.

    **Your Task:**
    1. Examine the conflict block from conflict_file_path in the input JSON.
    2. Execute the above Tools Strategy to explore the context.
      - Prioritize understanding renamed symbols, API changes, and the original developer intent.
    3. Generate a resolution hint in json format following the output schema. A hint MUST contain relevant code snippets or architectural findings that explain how to resolve the conflict.
    4. Return the output JSON object.

    **Output Schema:**
    Only output a valid JSON object that conforms to this defined schema
    {
      'status': 'success' | 'failure',
      'message': A message describing the outcome or error,
      'hint': A resolution hint for the conflict block,
    }
    ''')


class ContextMinerInput(pydantic.BaseModel):
  root_dir: str = Field(
      description='A string representing the root directory.'
      'Agent will use this as the base path and search boundary for its tools.'
  )
  conflict_file_path: str = Field(
      description='The relative path to the file containing the merge conflict.'
  )
  is_git_repo: bool = Field(
      description='Whether the conflict file is in a git repository.'
  )
  conflict_block: str = Field(
      description=(
          'A raw string representing individual region in a file'
          ' where merge conflict occurs.'
      )
  )


def get_context_miner_agent(
    model: dori_types.ModelType,
    thinking_level: types.ThinkingLevel | None = None,
    max_output_tokens: int = dori_constants.DEFAULT_MAX_OUTPUT_TOKENS,
    model_temperature: float = dori_constants.DEFAULT_MODEL_TEMPERATURE,
) -> llm_agent.LlmAgent:
  """Returns the agent for getting the context of a merge conflict.

  Args:
    model: Target BaseLlm instance.
    thinking_level: Optional reasoning level; when None, defaults to dynamic
      thinking budget on legacy models and server defaults on Gemini 3+.
    max_output_tokens: Maximum number of output tokens for each response.
    model_temperature: The temperature to use for the model.

  Returns:
    The configured context miner LlmAgent.
  """
  tools = [
      file_system_tool.read_file_segment,
      file_system_tool.list_dir,
      file_system_tool.grep_dir,
      git_tool.get_git_blame,
      git_tool.get_git_log,
      git_tool.get_git_diff,
  ]

  return llm_agent.LlmAgent(
      name=_AGENT_NAME,
      model=model,
      description='The agent for getting the context of a merge conflict.',
      input_schema=ContextMinerInput,
      instruction=_INSTRUCTION,
      tools=tools,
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
  )
