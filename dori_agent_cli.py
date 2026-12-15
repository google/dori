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

"""Command line runner for the Dori ADK agent.

The tool supports the following agents:
  - Conflict Resolver (--resolver_enable): Resolves merge conflicts.
  - Build Error Fixer (--build_error_fixer_enable): Fixes build errors.
"""

import abc
import asyncio
from collections.abc import AsyncGenerator, Sequence
import dataclasses
import os
import pathlib
import sys
import time
import traceback
import typing
from typing import Any
import uuid

from absl import app
from absl import flags
from absl import logging
from google.adk.agents import run_config as adk_run_config
from google.adk.apps import app as adk_app
from google.adk.apps import llm_event_summarizer
from google.adk.artifacts import in_memory_artifact_service
from google.adk.events import event as adk_event
from google.adk.events import event_actions
from google.adk.sessions import in_memory_session_service
from google.adk.sessions import session
from google.genai import types as genai_types
from typing_extensions import override

from google.adk import runners
import agent
import dori_startup
import dori_types
import config as dori_config
import constants as dori_constants
import version
from build_error_fix_agent import agent as build_error_fix_agent
from build_error_fix_agent import flags as build_error_fix_agent_flags
from conflict_resolver_agent import flags as conflict_resolver_flags
from utils import extra_prompt
from utils import log_functions
from utils import log_item
from utils import stats_plugin
from playbook import playbook

_APP_NAME = 'dori_agent_cli'

_FLAGS_VERSION = flags.DEFINE_bool(
    'version',
    False,
    'Print version and exit.',
)

# Include flags for config, startup setup, and sub-agents in the help message.
flags.adopt_module_key_flags(dori_config)
flags.adopt_module_key_flags(dori_startup)
flags.adopt_module_key_flags(build_error_fix_agent_flags)
flags.adopt_module_key_flags(conflict_resolver_flags)


@dataclasses.dataclass
class AgentTaskInput:
  """Input parameters for an agent task.

  Attributes:
    prompt_text: The prompt text to use for running the agent task.
    state: The session state to set before running the agent task.
  """

  prompt_text: str
  state: dict[str, Any]


class AgentRuntime(abc.ABC):
  """Manages agent runtime components.

  Provides access to the session, artifact services, and the agent runner.
  """

  def __init__(
      self,
      global_config: dori_config.DoriConfig,
      session_service: in_memory_session_service.InMemorySessionService,
  ):
    """Initializes the agent runtime."""
    self._global_config = global_config
    self._session_service = session_service
    self._artifact_service = (
        in_memory_artifact_service.InMemoryArtifactService()
    )
    llm = dori_types.build_model(
        global_config.model_name,
        api_key=global_config.api_key,
        api_base=global_config.api_base,
    )
    summarizer = llm_event_summarizer.LlmEventSummarizer(llm=llm)
    dori_app = adk_app.App(
        name=_APP_NAME,
        root_agent=agent.root_agent(
            model_name=global_config.model_name,
            gcp_project_id=global_config.gcp_project_id,
            gcp_location=global_config.gcp_location,
            thinking_level=global_config.thinking_level,
            api_key=global_config.api_key,
            api_base=global_config.api_base,
            max_output_tokens=global_config.max_output_tokens,
            model_temperature=global_config.model_temperature,
        ),
        plugins=[stats_plugin.StatsPlugin(output_file=global_config.stats_out)],
        events_compaction_config=adk_app.EventsCompactionConfig(
            compaction_interval=5,
            overlap_size=1,
            token_threshold=30000,
            event_retention_size=2,
            summarizer=summarizer,
        ),
    )
    self._runner = runners.Runner(
        app=dori_app,
        artifact_service=self._artifact_service,
        session_service=self._session_service,
    )

  async def update_session_state(
      self, *, user_id: str, session_id: str, state: dict[str, Any]
  ) -> None:
    """Updates the state of the session for the given user_id and session_id."""
    current_session = await self.get_session(
        session_id=session_id, user_id=user_id
    )
    if current_session is None:
      raise ValueError(f'Session not found for {user_id} and {session_id}.')
    current_time = time.time()
    actions_with_update = event_actions.EventActions(state_delta=state)
    system_event = adk_event.Event(
        invocation_id='initial_state_update',
        author='system',
        actions=actions_with_update,
        timestamp=current_time,
    )
    await self._session_service.append_event(current_session, system_event)

  async def get_session(
      self, *, user_id: str, session_id: str
  ) -> session.Session | None:
    """Returns the session for the given user and session_id."""
    return await self._session_service.get_session(
        app_name=_APP_NAME,
        session_id=session_id,
        user_id=user_id,
    )

  async def run_async(
      self,
      *,
      user_id: str,
      session_id: str,
      prompt_text: str,
  ) -> AsyncGenerator[adk_event.Event, None]:
    """Wraps the agent runner to run the agent asynchronously."""
    run_config = None
    if self._global_config.max_llm_calls is not None:
      run_config = adk_run_config.RunConfig(
          max_llm_calls=self._global_config.max_llm_calls
      )

    async for event in self._runner.run_async(
        user_id=user_id,
        session_id=session_id,
        new_message=genai_types.Content(
            role='user',
            parts=[genai_types.Part(text=prompt_text)],
        ),
        run_config=run_config,
    ):
      yield event

  def _on_event(self, event: adk_event.Event) -> None:
    """Handles every received event. Can be overridden by subclasses.

    Args:
      event: The ADK event received.
    """
    del self, event

  @abc.abstractmethod
  def _prepare_task(self) -> AgentTaskInput:
    """Prepares prompt_text and initial state."""

  @abc.abstractmethod
  def _postprocess_result(self, final_event: adk_event.Event | None) -> Any:
    """Postprocesses the final event."""

  async def run(self, *, user_id: str, session_id: str) -> Any:
    """Runs the agent task.

    Args:
      user_id: The ID of the user.
      session_id: The ID of the session to run.

    Returns:
      The postprocessed result of the agent task, which can be of any type
      depending on the agent implementation.
    """
    task_input = self._prepare_task()
    final_event = await self.run_agent_task(
        task_input, user_id=user_id, session_id=session_id
    )
    return self._postprocess_result(final_event)

  async def run_agent_task(
      self,
      task_input: AgentTaskInput,
      *,
      user_id: str,
      session_id: str,
  ) -> adk_event.Event | None:
    """Runs a Dori agent task and returns the final event.

    Args:
      task_input: The input parameters for the agent task.
      user_id: The ID of the user.
      session_id: The ID of the session to run the agent task.

    Returns:
      The final ADK event from the agent run, or None if an error occurred.
    """
    if task_input.state:
      try:
        await self.update_session_state(
            user_id=user_id, session_id=session_id, state=task_input.state
        )
      except ValueError:
        logging.exception('Failed to update session state.')
        return None

    for key, value in task_input.state.items():
      logging.info('%s: %s', key, value)

    response_generator = self.run_async(
        user_id=user_id,
        session_id=session_id,
        prompt_text=task_input.prompt_text,
    )

    final_response_event = None
    async for event in response_generator:
      self._on_event(event)
      if event.content and event.content.parts:
        if event.is_final_response():
          final_response_event = event
        if event.get_function_calls():
          calls = event.get_function_calls()
          for call in calls:
            logging.info(
                'Call function `%s` with args: %r', call.name, call.args
            )
        elif event.get_function_responses():
          responses = event.get_function_responses()
          for response in responses:
            logging.info(
                'Function response `%s` with response: %s',
                response.name,
                response.response,
            )
        elif event.content.parts[0].text:
          for part in event.content.parts:
            if not part.text:
              continue
            if part.thought and self._global_config.thoughts:
              logging.info('Thought response: %r', part.text)
            else:
              logging.info('Text response: %r', part.text)
        else:
          logging.info(
              'Response has no text or function calls or function responses.'
          )
    return final_response_event


class ConflictResolverRuntime(AgentRuntime):
  """Runtime for the conflict resolver agent."""

  def __init__(
      self,
      *,
      global_config: dori_config.DoriConfig,
      params: dori_config.ConflictResolverParams,
      session_service: in_memory_session_service.InMemorySessionService,
  ):
    """Initializes the conflict resolver runtime.

    Args:
      global_config: The global Dori configuration.
      params: Parameters for the conflict resolver agent.
      session_service: The in-memory session service.
    """
    super().__init__(
        global_config=global_config, session_service=session_service
    )
    self._params = params

  def _prepare_task(self) -> AgentTaskInput:
    """Prepares the conflict resolver task input."""
    params = self._params
    if params.enable_playbook and params.interactive_playbook_review:
      if sys.stdin.isatty():
        matched_playbooks = []
        abs_root = pathlib.Path(params.root_dir).resolve()
        for f in params.conflict_files:
          abs_conflict = (pathlib.Path(params.root_dir) / f).resolve()
          try:
            discovered = playbook.discover_playbooks(
                conflict_file_path=abs_conflict,
                root_dir=abs_root,
                max_size_bytes=params.max_playbook_size_kb * 1024,
            )
          except OSError as e:
            logging.warning('Failed to discover playbooks for %s: %s', f, e)
          else:
            matched_playbooks.extend(discovered)

        unique_playbooks = {}
        for path, content in matched_playbooks:
          unique_playbooks[path] = content

        if unique_playbooks:
          print(f'\n{"=" * 80}')
          print(
              'NOTICE: Dori will apply the following customized playbooks:'
          )
          print('=' * 80)
          for path, content in unique_playbooks.items():
            print(f'\n Playbook: {path}')
            print('-' * 80)
            print(content.strip())
            print('-' * 80)
          print('=' * 80)
          try:
            response = input(
                'Do you approve these playbooks for this run? (y/N): '
            )
          except (KeyboardInterrupt, EOFError) as exc:
            print('\n❌ Execution aborted.')
            raise SystemExit(1) from exc

          if response.strip().lower() not in ('y', 'yes'):
            print('❌ Execution aborted: Playbooks not approved.')
            raise SystemExit(1)

    logging.info(
        'Starting conflict resolution. Conflict_files: %s',
        params.conflict_files,
    )

    log_functions.log_basic_agent_info(
        version=version.get_version(),
        agent_type=log_item.AgentType.CONFLICT_RESOLVER.value,
    )
    
    # and OrchestratorAgent, and consolidate to resolver_root_dir.
    state = {
        'resolver_enable': True,
        'resolver_root_dir': params.root_dir,
        'resolver_conflict_path': params.root_dir,
        'resolver_recursive': params.recursive,
        'enable_playbook': params.enable_playbook,
        'resolver_max_playbook_size_kb': params.max_playbook_size_kb,
        'resolver_conflict_files': params.conflict_files,
        'resolver_extra_instructions': params.extra_instructions,
        'resolver_original_extra_instructions': params.extra_instructions,
        'resolver_max_retries': params.max_retries,
    }

    files_list = '\n'.join(f'  - {f}' for f in params.conflict_files)
    prompt_text = (
        'Please solve the merge conflicts in the following files (paths are'
        ' relative to the search boundary root'
        f' directory):\n{files_list}\n\nThe search boundary root directory is:'
        f' {params.root_dir}\n'
    )
    return AgentTaskInput(prompt_text=prompt_text, state=state)

  def _postprocess_result(
      self, final_event: adk_event.Event | None
  ) -> str | None:
    """Postprocesses the final event."""
    if final_event and final_event.content and final_event.content.parts:
      return final_event.content.parts[0].text
    return None


class BuildErrorFixerRuntime(AgentRuntime):
  """Runtime for the build error fixer agent."""

  def __init__(
      self,
      *,
      global_config: dori_config.DoriConfig,
      params: dori_config.BuildErrorFixerParams,
      session_service: in_memory_session_service.InMemorySessionService,
  ):
    """Initializes the build error fixer runtime."""
    super().__init__(
        global_config=global_config, session_service=session_service
    )
    self._params = params
    self._success = False
    self._give_up = False

  @override
  def _on_event(self, event: adk_event.Event) -> None:
    if event.get_function_calls():
      for call in event.get_function_calls():
        if call.name == 'exit_with_success':
          self._success = True
        elif call.name == 'exit_with_error':
          self._give_up = True

  def _prepare_task(self) -> AgentTaskInput:
    """Prepares the build error fixer task input."""
    params = self._params
    logging.info(
        'Starting build error fixing, build command: %s', params.build_command
    )
    log_functions.log_basic_agent_info(
        version=version.get_version(),
        agent_type=log_item.AgentType.BUILD_ERROR_FIXER.value,
    )

    # Handle extra prompt file path
    causal_meta = extra_prompt.read_extra_prompt(params.extra_prompt_path)  # pyrefly: ignore[bad-argument-type]

    # Auto-resolve build_error_proto_path if enabled.
    build_error_proto_path = None
    if params.use_build_error_proto:
      build_error_proto_path = params.build_error_proto_path
      if not build_error_proto_path and params.error_log_path:
        build_error_proto_path = str(
            pathlib.Path(params.error_log_path).parent / 'build_error'
        )

    state = {
        'build_error_fixer_enable': True,
        'build_error_fixer_root_dir': params.root_dir,
        'upload_cl_branch': params.upload_cl_branch,
        'upload_cl_remote': params.upload_cl_remote,
        'previous_cl_hashtags': params.previous_cl_hashtags,
        'cl_hashtags': params.cl_hashtags,
        'build_command': params.build_command,
        'error_log_path': params.error_log_path,
        'build_error_proto_path': build_error_proto_path,
        'agent_log_path': params.agent_log_path,
    }
    prompt_text = build_error_fix_agent.INITIAL_PROMPT.format(
        upload_cl_prompt=(
            build_error_fix_agent.UPLOAD_CL_PROMPT
            if params.upload_cl_branch
            else ''
        ),
        error_log_path=params.error_log_path,
        causal_meta=causal_meta,
    )
    return AgentTaskInput(prompt_text=prompt_text, state=state)

  def _postprocess_result(self, final_event: adk_event.Event | None) -> None:
    """Postprocesses the final event."""
    
    return None

  async def run(self, *, user_id: str, session_id: str) -> bool | None:
    """Runs the build error fixer agent task autonomously with recovery loop.

    Args:
      user_id: The ID of the user.
      session_id: The ID of the session.

    Returns:
      True if the build error was fixed successfully, False if it failed
      or gave up, or None if the session state update failed.
    """
    task_input = self._prepare_task()
    if task_input.state:
      try:
        await self.update_session_state(
            user_id=user_id, session_id=session_id, state=task_input.state
        )
      except ValueError:
        logging.exception('Failed to update session state.')
        return None

    logging.info('Agent requesting rules of thumb...')
    rule_of_thumb_prompt = (
        build_error_fix_agent.RULE_OF_THUMB_PROMPT
        + '\nIMPORTANT: Do not use any tools for this response. '
        'Just list the rules of thumb.'
    )
    rule_of_thumb_task = AgentTaskInput(
        prompt_text=rule_of_thumb_prompt, state={}
    )
    await self.run_agent_task(
        rule_of_thumb_task, user_id=user_id, session_id=session_id
    )

    logging.info('Agent starting autonomous build error fixing loop...')
    current_prompt = task_input.prompt_text

    for step in range(build_error_fix_agent.MAX_FALLBACK_STEPS):
      if self._success or self._give_up:
        break
      try:
        loop_task = AgentTaskInput(prompt_text=current_prompt, state={})
        await self.run_agent_task(
            loop_task, user_id=user_id, session_id=session_id
        )
        current_prompt = build_error_fix_agent.FALLBACK_PROMPT.format(
            step=step + 1
        )
      except Exception as inner_e:  # pylint: disable=broad-except
        logging.exception('Transient error at loop step %d', step + 1)
        error_msg = ''.join(
            traceback.format_exception_only(type(inner_e), inner_e)
        ).strip()
        error_msg = error_msg[:500]
        current_prompt = build_error_fix_agent.ERROR_PROMPT.format(
            error_msg=error_msg, step=step + 1
        )

        if step == build_error_fix_agent.MAX_FALLBACK_STEPS - 1:
          logging.exception(
              'Build error fixer failed after max recovery loops.'
          )

        await asyncio.sleep(
            build_error_fix_agent.FALLBACK_DELAY.total_seconds()
        )

    self._postprocess_result(None)
    return self._success


def main(_: Sequence[str]):
  if _FLAGS_VERSION.value:
    print(f'    Dori Version: {version.get_version()}')

  dori_startup.run()

  logging.info('Starting Dori agent CLI.')

  config = dori_config.load_from_flags()

  if not config.workflow:
    logging.info('No active workflow steps found, skipping agent execution.')
    return

  if config.api_key and dori_types.is_gemini_model(config.model_name):
    os.environ['GOOGLE_API_KEY'] = config.api_key

  # Create a single session ID for the entire workflow.
  session_id = str(uuid.uuid4())
  user_id = str(uuid.uuid4())

  session_service = in_memory_session_service.InMemorySessionService()
  asyncio.run(
      session_service.create_session(
          app_name=_APP_NAME, session_id=session_id, user_id=user_id
      )
  )

  # Iterate and execute the steps sequentially.
  try:
    for step in config.workflow:
      logging.info('Executing step: %s', step.step)

      match step:
        case dori_config.ConflictResolverStep(config=step_config):
          params = step_config.get_params()
          if not params.conflict_files:
            logging.info(
                'No files with conflict markers found, skipping conflict'
                ' resolution step.'
            )
            continue
          if params.agent_log_path:
            log_functions.set_log_path(params.agent_log_path)
          runtime = ConflictResolverRuntime(
              global_config=config,
              params=params,
              session_service=session_service,
          )
          result = asyncio.run(
              runtime.run(session_id=session_id, user_id=user_id)
          )
          if result:
            logging.info('Resolution result: %s', result)

        case dori_config.BuildErrorFixerStep(config=step_config):
          params = step_config.get_params()
          if params.agent_log_path:
            log_functions.set_log_path(params.agent_log_path)
          runtime = BuildErrorFixerRuntime(
              global_config=config,
              params=params,
              session_service=session_service,
          )
          asyncio.run(runtime.run(session_id=session_id, user_id=user_id))

        case _:
          typing.assert_never(step)

  except playbook.PlaybookValidationError as e:
    logging.error('Invalid playbook encountered: %s', e)
    return 1
  except KeyboardInterrupt:
    logging.info('Interrupted by user.')
    return


if __name__ == '__main__':
  app.run(main)
