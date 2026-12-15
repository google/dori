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

"""Orchestrator for determining which agent to run."""

import logging
import os
import time
from typing import Any, AsyncGenerator
import uuid

from google.adk.agents import base_agent as BaseAgent
from google.adk.agents import invocation_context as InvocationContext
from google.adk.agents import llm_agent as LlmAgent
from google.adk.events import event as adk_event
from google.adk.events import event_actions
from google.genai import types
from typing_extensions import override

import constants as dori_constants
from tools import file_system
from utils import conflict as conflict_utils


async def _update_session_state(
    ctx: InvocationContext.InvocationContext,
    state_changes: dict[str, Any],
) -> None:
  """Updates the session state with the given changes."""
  current_time = time.time()
  actions_with_update = event_actions.EventActions(state_delta=state_changes)
  system_event = adk_event.Event(
      invocation_id='initial_state_update',
      author='system',
      actions=actions_with_update,
      timestamp=current_time,
  )
  await ctx.session_service.append_event(ctx.session, system_event)


def _create_branch_ctx(
    invocation_context: InvocationContext.InvocationContext,
) -> InvocationContext.InvocationContext:
  """Create isolated branch for the current agent run."""
  ctx_copy = invocation_context.model_copy()
  branch_name = f'branch-{uuid.uuid4().hex[:6]}'
  ctx_copy.branch = branch_name
  return ctx_copy


class OrchestratorAgent(BaseAgent.BaseAgent):
  """Orchestrator agent for Dori's workflow.

  This agent orchestrates a sequence of LLM calls including the merge conflict
  resolver and the build error fixer.
  """

  build_error_fixer: LlmAgent.LlmAgent
  conflict_resolver: LlmAgent.LlmAgent
  model_config = {'arbitrary_types_allowed': True}

  def __init__(
      self,
      name: str,
      build_error_fixer: LlmAgent.LlmAgent,
      conflict_resolver: LlmAgent.LlmAgent,
  ):
    """Initializes the OrchestratorAgent.

    Args:
        name: The name of the agent.
        build_error_fixer: An LlmAgent to fix the build errors.
        conflict_resolver: An LlmAgent to resolve the merge conflict.
    """
    sub_agents_list = [
        build_error_fixer,
        conflict_resolver,
    ]

    super().__init__(
        name=name,
        build_error_fixer=build_error_fixer,  # pyrefly: ignore[unexpected-keyword]
        conflict_resolver=conflict_resolver,  # pyrefly: ignore[unexpected-keyword]
        sub_agents=sub_agents_list,
    )

  @override
  async def _run_async_impl(
      self, ctx: InvocationContext.InvocationContext
  ) -> AsyncGenerator[adk_event.Event, None]:
    """Implements the orchestration logic for Dori's workflow.

    Args:
      ctx: The invocation context of the agent.
    """
    resolver_enable = ctx.session.state.get('resolver_enable', False)
    build_error_fixer_enable = ctx.session.state.get(
        'build_error_fixer_enable', False
    )

    if not resolver_enable and not build_error_fixer_enable:
      logging.info(
          '[%s] Neither resolver_enable nor build_error_fixer_enable is set,'
          ' ending agent.',
          self.name,
      )
      return

    if resolver_enable:
      
      # legacy clients are migrated. Use resolver_conflict_files instead.
      conflict_path = ctx.session.state.get('resolver_conflict_path')
      if not conflict_path:
        raise ValueError(
            '`resolver_conflict_path` is required in the session state.'
        )
      root_dir = ctx.session.state.get('resolver_root_dir')
      if not root_dir:
        # Implicitly set the root directory because ADK web may not pass it.
        logging.warning(
            'resolver_root_dir not set in session state, defaulting to %s',
            conflict_path,
        )
        root_dir = (
            conflict_path
            if os.path.isdir(conflict_path)
            else os.path.dirname(conflict_path)
        )
        await _update_session_state(ctx, {'resolver_root_dir': root_dir})

      # Set state to `root_dir` because the agent tools need this value.
      await _update_session_state(ctx, {'root_dir': root_dir})
      resolver_conflict_files = ctx.session.state.get('resolver_conflict_files')
      if resolver_conflict_files is not None:
        abs_file_paths = [
            os.path.join(root_dir, f)
            if root_dir and not os.path.isabs(f)
            else f
            for f in resolver_conflict_files
        ]
      else:
        abs_file_paths = conflict_utils.find_conflict_files(
            abs_path=conflict_path,
            recursive=ctx.session.state.get('resolver_recursive', False),
        )
      logging.info(
          'Found %d files with merge conflicts: %s',
          len(abs_file_paths),
          abs_file_paths,
      )
      resolved_files = []
      logging.info(
          '[%s] Starting merge conflict resolution workflow.', self.name
      )
      for file_path in abs_file_paths:
        rel_file_path = os.path.relpath(file_path, root_dir)
        max_retries = ctx.session.state.get(
            'resolver_max_retries',
            dori_constants.DEFAULT_RESOLVER_MAX_RETRIES,
        )
        if not isinstance(max_retries, int) or not (
            1 <= max_retries <= dori_constants.MAX_ALLOWED_RESOLVER_RETRIES
        ):
          raise ValueError(
              f'resolver_max_retries ({max_retries!r}) must be an integer '
              'between 1 and '
              f'{dori_constants.MAX_ALLOWED_RESOLVER_RETRIES}.'
          )
        for attempt in range(max_retries):
          branched_ctx = _create_branch_ctx(ctx)
          # Update the session state with the current conflict file path.
          await _update_session_state(
              branched_ctx,
              {
                  'conflict_file_path': rel_file_path,
                  'is_git_repo': file_system.is_git_repo(file_path),
              },
          )
          yield self._next_conflict_file_event(rel_file_path, branched_ctx)
          async for event in self.conflict_resolver.run_async(branched_ctx):
            yield event
          conflict_resolver_output = branched_ctx.session.state.get(
              'conflict_resolver_output'
          )
          if conflict_resolver_output:
            logging.info(
                '[%s] Conflict resolver output: %s',
                self.name,
                conflict_resolver_output,
            )
          if not conflict_utils.file_has_conflict(abs_file_path=file_path):
            resolved_files.append(file_path)
            break
          else:
            logging.warning(
                'Conflict still exists in %s after resolution attempt %d.',
                file_path,
                attempt + 1,
            )

        # Clear the agent state for the next conflict file.
        ctx.set_agent_state(self.conflict_resolver.name)
        ctx.reset_sub_agent_states(self.conflict_resolver.name)

      logging.info('[%s] Conflict resolver finished.', self.name)
      if resolved_files:
        logging.info(
            'Successfully resolved conflicts in %d files: %s',
            len(resolved_files),
            resolved_files,
        )

    if build_error_fixer_enable:
      root_dir = ctx.session.state.get('build_error_fixer_root_dir')
      if not root_dir:
        root_dir = os.getcwd()
        await _update_session_state(
            ctx, {'build_error_fixer_root_dir': root_dir}
        )
      # Set state to `root_dir` because the agent tools need this value.
      await _update_session_state(ctx, {'root_dir': root_dir})

      logging.info('[%s] Starting build error fixing workflow.', self.name)
      async for event in self.build_error_fixer.run_async(ctx):
        yield event

  def _next_conflict_file_event(
      self,
      rel_file_path: str,
      ctx: InvocationContext.InvocationContext,
  ) -> adk_event.Event:
    """Returns an event for the given relative file path.

    This event will tell the conflict resolver agent to resolve the conflicts in
    the given file.

    Args:
      rel_file_path: The relative file path of the conflict file.
      ctx: The invocation context of the agent.

    Returns:
      An event for the given relative file path.
    """
    return adk_event.Event(
        invocation_id=ctx.invocation_id,
        author='user',
        branch=ctx.branch,
        content=types.Content(
            parts=[types.Part(text=f'Resolve conflicts in {rel_file_path}')],
            role='user',
        ),
        timestamp=time.time(),
    )
