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

r"""Integration tests for the ADK-based Conflict Resolver Agent.

Example command to run this test:
bazel test //:conflict_resolver_test \
    --test_arg=--api_key=<your-api-key>
"""

import asyncio
import json
import os
import shutil
import stat
import sys
import textwrap
from typing import Any
from unittest import mock
import uuid

from absl import flags
from absl import logging
from absl.testing import flagsaver
from absl.testing import parameterized
from google.adk.agents import llm_agent
from google.adk.apps import llm_event_summarizer
from google.adk.models import google_llm
from google.adk.models import lite_llm
from google.adk.planners import built_in_planner
from google.adk.sessions import in_memory_session_service
from google.adk.tools import agent_tool
from google.genai import types as genai_types

from python.runfiles import runfiles
from absl.testing import absltest
import agent as dori_agent
import dori_agent_cli
import dori_types
import config as dori_config
import constants as dori_constants
from build_error_fix_agent import agent as build_error_fix_agent_module
from conflict_resolver_agent import agent as conflict_resolver_agent_module
from utils import conflict as conflict_utils
from playbook import playbook


def _get_test_cases_dir() -> str:
  """Returns the directory containing the test cases."""
  r = runfiles.Create()

  repo_name = r.CurrentRepository()
  if not repo_name:
      repo_name = "_main"

  return runfiles.Create().Rlocation(os.path.join(repo_name, 'test_cases'))


def _setup_test_case_dir(test_case_name: str, temp_dir: str) -> str:
  """Copies the 'input' directory to a temporary working directory."""
  test_case_dir = os.path.join(_get_test_cases_dir(), test_case_name)
  target_working_dir = os.path.join(temp_dir, 'input')

  shutil.copytree(
      os.path.join(test_case_dir, 'input'),
      target_working_dir,
  )

  # Ensure files are writable
  for root, dirs, files in os.walk(target_working_dir):
    for item in dirs + files:
      os.chmod(os.path.join(root, item), stat.S_IRWXU)

  os.chmod(target_working_dir, stat.S_IRWXU)

  return target_working_dir


def _read_file(file_path: str) -> str:
  """Returns the contents of a file."""
  with open(file_path, 'r', newline='') as f:
    return f.read()


async def _mock_run_async_impl(*_args, **_kwargs):
  for _ in ():
    yield


class ConflictResolverTest(parameterized.TestCase):
  """End-to-end test cases for the Conflict Resolver Agent."""

  def setUp(self):
    super().setUp()

    api_key = flags.FLAGS.api_key
    if api_key:
      os.environ['GOOGLE_API_KEY'] = api_key
    else:
      if 'GOOGLE_API_KEY' in os.environ:
        del os.environ['GOOGLE_API_KEY']

    self.session_service = in_memory_session_service.InMemorySessionService()
    self.agent_runtime = None

  async def _run_agent(
      self,
      working_dir: str,
      extra_state: dict[str, Any] | None = None,
  ) -> tuple[set[str], dict[str, Any]]:
    """Runs the agent using the existing AgentRuntime and captures tools."""
    user_id = str(uuid.uuid4())
    session_id = str(uuid.uuid4())

    global_config = dori_config.DoriConfig(
        model_name='gemini-3.8-flash',
        gcp_project_id='',
        gcp_location='global',
    )
    conflict_files = None
    enable_playbook = False
    interactive_playbook_review = False
    extra_instructions = None
    max_retries = dori_constants.DEFAULT_RESOLVER_MAX_RETRIES
    if extra_state:
      if 'resolver_conflict_files' in extra_state:
        conflict_files = extra_state['resolver_conflict_files']
      if 'enable_playbook' in extra_state:
        enable_playbook = extra_state['enable_playbook']
      if 'resolver_interactive_playbook_review' in extra_state:
        interactive_playbook_review = extra_state[
            'resolver_interactive_playbook_review'
        ]
      elif 'interactive_playbook_review' in extra_state:
        interactive_playbook_review = extra_state['interactive_playbook_review']
      if 'resolver_extra_instructions' in extra_state:
        extra_instructions = extra_state['resolver_extra_instructions']
      elif 'extra_instructions' in extra_state:
        extra_instructions = extra_state['extra_instructions']
      if 'resolver_max_retries' in extra_state:
        max_retries = extra_state['resolver_max_retries']

    if conflict_files is None:
      expanded = conflict_utils.find_conflict_files(
          abs_path=working_dir, recursive=True
      )
      conflict_files = [os.path.relpath(f, working_dir) for f in expanded]

    params = dori_config.ConflictResolverParams(
        root_dir=working_dir,
        recursive=True,
        enable_playbook=enable_playbook,
        interactive_playbook_review=interactive_playbook_review,
        extra_instructions=extra_instructions,
        conflict_files=conflict_files,
        max_retries=max_retries,
    )

    self.agent_runtime = dori_agent_cli.ConflictResolverRuntime(
        global_config=global_config,
        params=params,
        session_service=self.session_service,
    )

    await self.session_service.create_session(
        app_name='dori_agent_cli', user_id=user_id, session_id=session_id
    )
    if extra_state:
      await self.agent_runtime.update_session_state(
          user_id=user_id, session_id=session_id, state=extra_state
      )

    await self.agent_runtime.run(user_id=user_id, session_id=session_id)

    final_session = await self.agent_runtime.get_session(
        user_id=user_id, session_id=session_id
    )
    if final_session is None:
      raise ValueError(
          f'Session {session_id} for user {user_id} was not found.'
      )

    tools_called = set()
    for event in final_session.events:
      if event.get_function_calls():
        for call in event.get_function_calls():
          tools_called.add(call.name)
    return tools_called, final_session.state

  def _assert_files_equal(self, expected_dir: str, working_dir: str):
    """Asserts that the files in the working directory match the expected files."""
    self.assertTrue(
        os.path.isdir(expected_dir),
        f'Expected directory not found: {expected_dir}',
    )
    for root, _, files in os.walk(expected_dir):
      for file in files:
        file_path_from_root = os.path.relpath(
            os.path.join(root, file), expected_dir
        )
        expected_content = _read_file(
            os.path.join(expected_dir, file_path_from_root)
        )
        resolved_content = _read_file(
            os.path.join(working_dir, file_path_from_root)
        )

        self.assertEqual(
            expected_content,
            resolved_content,
            f'The resolved file {file_path_from_root} does not match the'
            ' expected output.',
        )

  def test_simple_conflict_resolution(self):
    """Test 1: Verifies a simple conflict is resolved correctly."""
    if not os.environ.get('GOOGLE_API_KEY') and not flags.FLAGS.api_key:
      self.skipTest('Skipping integration test: No API key provided.')

    temp_dir = self.create_tempdir()
    working_dir = _setup_test_case_dir(
        'simple_conflict_001',
        temp_dir.full_path,
    )

    tools_called, final_state = asyncio.run(self._run_agent(working_dir))
    logging.info('tools_called: %s', tools_called)
    logging.info('final_state: %s', final_state)

    # Assert: Tool function calls
    
    # self.assertIn('load_text_artifact', tools_called)
    self.assertIn('resolve_conflict_hashline', tools_called)

    # Assert: Verify output file with the 'expected' file
    expected_dir = os.path.join(
        _get_test_cases_dir(), 'simple_conflict_001', 'expected'
    )
    self._assert_files_equal(expected_dir, working_dir)

  def test_complex_conflict_triggers_context_miner(self):
    """Test 2: Verifies the Context Miner is called for a complex refactor conflict."""
    if not os.environ.get('GOOGLE_API_KEY') and not flags.FLAGS.api_key:
      self.skipTest('Skipping integration test: No API key provided.')

    temp_dir = self.create_tempdir()
    working_dir = _setup_test_case_dir('hard_conflict_001', temp_dir.full_path)

    tools_called, final_state = asyncio.run(self._run_agent(working_dir))
    logging.info('tools_called: %s', tools_called)
    logging.info('final_state: %s', final_state)

    # Assert: The prompt successfully triggered the context miner
    self.assertIn(
        'context_miner_agent',
        tools_called,
        'REGRESSION: The conflict resolver failed to call the '
        'context_miner_agent when faced with an upstream '
        'deletion/architectural refactor.',
    )

    # Assert: Verify the conflict was resolved successfully
    self.assertFalse(
        conflict_utils.file_has_conflict(
            abs_file_path=os.path.join(working_dir, 'DisplayManager.cpp')
        )
    )

    # Assert: Verify output file with the 'expected' file
    expected_dir = os.path.join(
        _get_test_cases_dir(), 'hard_conflict_001', 'expected'
    )
    self._assert_files_equal(expected_dir, working_dir)

  def test_nested_conflict_resolution(self):
    """Test 3: Verifies a nested conflict is resolved correctly."""
    if not os.environ.get('GOOGLE_API_KEY') and not flags.FLAGS.api_key:
      self.skipTest('Skipping integration test: No API key provided.')

    temp_dir = self.create_tempdir()
    working_dir = _setup_test_case_dir(
        'nested_conflict_001',
        temp_dir.full_path,
    )

    tools_called, final_state = asyncio.run(self._run_agent(working_dir))
    logging.info('tools_called: %s', tools_called)
    logging.info('final_state: %s', final_state)

    # Assert: Tool function calls
    
    # self.assertIn('load_text_artifact', tools_called)
    self.assertIn('resolve_conflict_hashline', tools_called)

    # Assert: Verify output file with the 'expected' file
    expected_dir = os.path.join(
        _get_test_cases_dir(), 'nested_conflict_001', 'expected'
    )
    self._assert_files_equal(expected_dir, working_dir)

  @mock.patch.object(
      conflict_resolver_agent_module, 'get_conflict_resolver_agent'
  )
  @mock.patch.object(conflict_utils, 'find_conflict_files')
  def test_use_conflict_files_from_session_state(
      self, mock_find_files, mock_get_agent
  ):
    """Verifies that resolver_conflict_files from session state are used."""
    temp_dir = self.create_tempdir()
    working_dir = _setup_test_case_dir(
        'simple_conflict_001', temp_dir.full_path
    )

    extra_state = {'resolver_conflict_files': ['example.sh']}

    mock_find_files.side_effect = RuntimeError('Should not be called')

    # Avoid failure in google.auth.default() by setting a placeholder key
    os.environ['GOOGLE_API_KEY'] = 'placeholder_key'
    # Force using API key by removing project/location from env
    os.environ.pop('GOOGLE_CLOUD_PROJECT', None)
    os.environ.pop('GOOGLE_CLOUD_LOCATION', None)
    os.environ['GOOGLE_GENAI_USE_VERTEXAI'] = 'false'

    class FakeLlmAgent(llm_agent.LlmAgent):
      sub_agents: list[Any] = []

    mock_agent = mock.MagicMock(spec=FakeLlmAgent)
    mock_agent.name = 'conflict_resolver'
    mock_agent.parent_agent = None
    mock_agent.sub_agents = []
    mock_get_agent.return_value = mock_agent

    async def mock_run_async(*_args, **_kwargs):
      for _ in ():
        yield

    mock_agent.run_async.side_effect = mock_run_async

    try:
      asyncio.run(self._run_agent(working_dir, extra_state=extra_state))
    except RuntimeError as e:
      if str(e) == 'Should not be called':
        self.fail('find_conflict_files was called when it should not have been')

    mock_find_files.assert_not_called()

  def test_get_conflict_resolver_params_deduplicates_after_resolution(self):
    """Verifies that file paths are deduplicated after resolution."""
    temp_dir = self.create_tempdir().full_path
    self.create_tempfile(
        file_path=os.path.join(temp_dir, 'file1'), content='placeholder'
    )

    old_cwd = os.getcwd()
    os.chdir(temp_dir)
    try:
      config = dori_config.ConflictResolverConfig(
          conflict_paths=['file1', './file1'],
          root_dir=temp_dir,
      )
      params = config.get_params()
      self.assertEqual(params.conflict_files, ['file1'])
    finally:
      os.chdir(old_cwd)

  def test_get_conflict_resolver_params_resolves_relative_to_cwd(self):
    """Verifies that relative paths are correctly resolved relative to CWD."""
    temp_dir = self.create_tempdir().full_path
    sub_dir = os.path.join(temp_dir, 'subdir')
    self.create_tempfile(
        file_path=os.path.join(sub_dir, 'file1'), content='placeholder'
    )

    old_cwd = os.getcwd()
    os.chdir(sub_dir)
    try:
      config = dori_config.ConflictResolverConfig(
          conflict_paths=['file1'],
          root_dir=temp_dir,
      )
      params = config.get_params()
      self.assertEqual(params.conflict_files, ['subdir/file1'])
    finally:
      os.chdir(old_cwd)

  def test_get_conflict_resolver_params_with_invalid_conflict_files(self):
    """Verifies that invalid conflict_files raise ValueError."""
    temp_dir = self.create_tempdir().full_path
    with self.assertRaises(ValueError):
      dori_config.ConflictResolverConfig(
          conflict_paths=['/outside/dir/file1'],
          root_dir=temp_dir,
      )

  def test_get_conflict_resolver_params_with_list_of_files(self):
    """Verifies that passing a list of files to conflict_path works."""
    temp_dir = self.create_tempdir().full_path
    sub_dir1 = os.path.join(temp_dir, 'subdir1')
    sub_dir2 = os.path.join(temp_dir, 'subdir2')
    os.mkdir(sub_dir1)
    os.mkdir(sub_dir2)

    file1 = os.path.join(sub_dir1, 'file1')
    file2 = os.path.join(sub_dir2, 'file2')
    with open(file1, 'w') as f:
      f.write('placeholder')
    with open(file2, 'w') as f:
      f.write('placeholder')

    config = dori_config.ConflictResolverConfig(
        conflict_paths=[file1, file2],
        root_dir=None,
    )
    params = config.get_params()

    self.assertEqual(params.root_dir, os.path.abspath(temp_dir))
    self.assertEqual(params.conflict_files, ['subdir1/file1', 'subdir2/file2'])

  def test_get_conflict_resolver_params_returns_relative_paths(self):
    """Verifies that conflict_files are returned as relative paths."""
    temp_dir = self.create_tempdir().full_path
    sub_dir1 = os.path.join(temp_dir, 'subdir1')
    sub_dir2 = os.path.join(temp_dir, 'subdir2')
    os.mkdir(sub_dir1)
    os.mkdir(sub_dir2)

    file1 = os.path.join(sub_dir1, 'file1')
    file2 = os.path.join(sub_dir2, 'file2')
    with open(file1, 'w') as f:
      f.write('placeholder')
    with open(file2, 'w') as f:
      f.write('placeholder')

    config = dori_config.ConflictResolverConfig(
        conflict_paths=[file1, file2],
        root_dir=None,
    )
    params = config.get_params()

    self.assertEqual(params.root_dir, os.path.abspath(temp_dir))
    self.assertEqual(params.conflict_files, ['subdir1/file1', 'subdir2/file2'])

  @mock.patch.object(conflict_utils, 'find_conflict_files')
  def test_get_conflict_resolver_params_with_list_of_dirs(
      self, mock_find_files
  ):
    """Verifies that passing a list of dirs expands them."""
    temp_dir = self.create_tempdir().full_path
    sub_dir1 = os.path.join(temp_dir, 'subdir1')
    sub_dir2 = os.path.join(temp_dir, 'subdir2')
    os.mkdir(sub_dir1)
    os.mkdir(sub_dir2)

    file1 = os.path.join(sub_dir1, 'file1')
    file2 = os.path.join(sub_dir2, 'file2')

    mock_find_files.side_effect = [
        [file1],
        [file2],
    ]

    config = dori_config.ConflictResolverConfig(
        conflict_paths=[sub_dir1, sub_dir2],
        root_dir=None,
        recursive=True,
    )
    params = config.get_params()

    self.assertEqual(params.root_dir, os.path.abspath(temp_dir))
    self.assertEqual(params.conflict_files, ['subdir1/file1', 'subdir2/file2'])

  def test_get_conflict_resolver_params_sets_max_retries(self):
    """Verifies that ConflictResolverConfig sets max_retries."""
    temp_dir = self.create_tempdir().full_path
    config = dori_config.ConflictResolverConfig(
        conflict_paths=[temp_dir],
        max_retries=8,
    )
    params = config.get_params()
    self.assertEqual(params.max_retries, 8)

  def test_conflict_resolver_config_rejects_max_retries_over_10(self):
    """Verifies that ConflictResolverConfig rejects max_retries > 10."""
    temp_dir = self.create_tempdir().full_path
    with self.assertRaises(ValueError):
      dori_config.ConflictResolverConfig(
          conflict_paths=[temp_dir],
          max_retries=dori_constants.MAX_ALLOWED_RESOLVER_RETRIES + 1,
      )

  def test_run_conflict_resolver_passes_conflict_files_to_state(self):
    """Verifies that run_conflict_resolver passes conflict_files to session state."""
    temp_dir = self.create_tempdir()
    working_dir = temp_dir.full_path

    with mock.patch.object(
        dori_agent_cli.ConflictResolverRuntime,
        'run_agent_task',
        autospec=True,
    ) as mock_run:

      async def mock_run_agent_task(*unused_args, **unused_kwargs):
        return None

      mock_run.side_effect = mock_run_agent_task

      extra_state = {'resolver_conflict_files': ['file1', 'file2']}
      asyncio.run(self._run_agent(working_dir, extra_state=extra_state))

      args, _ = mock_run.call_args
      state = args[1].state
      self.assertEqual(state.get('resolver_conflict_files'), ['file1', 'file2'])

  def test_run_conflict_resolver_passes_empty_conflict_files_to_state(self):
    """Verifies that run_conflict_resolver passes empty conflict_files to session state."""
    temp_dir = self.create_tempdir()
    working_dir = temp_dir.full_path

    with mock.patch.object(
        dori_agent_cli.ConflictResolverRuntime,
        'run_agent_task',
        autospec=True,
    ) as mock_run:

      async def mock_run_agent_task(*unused_args, **unused_kwargs):
        return None

      mock_run.side_effect = mock_run_agent_task

      extra_state = {'resolver_conflict_files': []}
      asyncio.run(self._run_agent(working_dir, extra_state=extra_state))

      args, _ = mock_run.call_args
      state = args[1].state
      self.assertEqual(state.get('resolver_conflict_files'), [])

  def test_playbook_disabled(self):
    mock_run_impl = self.enter_context(
        mock.patch.object(
            llm_agent.LlmAgent,
            '_run_async_impl',
            autospec=True,
            spec_set=True,
        )
    )
    temp_dir = self.create_tempdir()
    working_dir = temp_dir.full_path

    _ = self.create_tempfile(
        file_path=os.path.join(working_dir, 'conflict.java'),
        content=textwrap.dedent("""\
            <<<<<<< HEAD
            local
            =======
            remote
            >>>>>>> branch
            """),
    ).full_path

    _ = self.create_tempfile(
        file_path=os.path.join(working_dir, '_agents/dori/rules.md'),
        content='# Rules\nSome rules here.',
    ).full_path

    async def mock_run_async_impl(*_args, **_kwargs):
      for _ in ():
        yield

    mock_run_impl.side_effect = mock_run_async_impl

    extra_state = {
        'enable_playbook': False,
        'resolver_extra_instructions': 'CLI extra instructions',
    }

    _, final_state = asyncio.run(
        self._run_agent(working_dir, extra_state=extra_state)
    )

    self.assertEqual(
        final_state.get('resolver_extra_instructions'), 'CLI extra instructions'
    )

  def test_playbook_discovery_and_stacking(self):
    mock_run_impl = self.enter_context(
        mock.patch.object(
            llm_agent.LlmAgent,
            '_run_async_impl',
            autospec=True,
            spec_set=True,
        )
    )
    temp_dir = self.create_tempdir()
    root_dir = temp_dir.full_path

    root_pb = self.create_tempfile(
        file_path=os.path.join(root_dir, '_agents/dori/global.md'),
        content=textwrap.dedent("""\
            ---
            globs: '*.java'
            ---
            # Global Rules
            Rule A"""),
    ).full_path

    sub_dir = os.path.join(root_dir, 'sub')
    sub_pb = self.create_tempfile(
        file_path=os.path.join(sub_dir, '_agents/dori/rules.md'),
        content=textwrap.dedent("""\
            ---
            globs: '*.java'
            ---
            # Sub Rules
            Rule B"""),
    ).full_path

    conflict_file = self.create_tempfile(
        file_path=os.path.join(sub_dir, 'conflict.java'),
        content=textwrap.dedent("""\
            <<<<<<< HEAD
            local
            =======
            remote
            >>>>>>> branch
            """),
    ).full_path

    async def mock_run_async_impl(*_args, **_kwargs):
      for _ in ():
        yield

    mock_run_impl.side_effect = mock_run_async_impl

    extra_state = {
        'enable_playbook': True,
        'resolver_extra_instructions': 'CLI extra',
        'resolver_conflict_files': [conflict_file],
    }

    _, final_state = asyncio.run(
        self._run_agent(root_dir, extra_state=extra_state)
    )

    expected = textwrap.dedent(f"""\
        [Playbook File: {root_pb}]
        # Global Rules
        Rule A

        [Playbook File: {sub_pb}]
        # Sub Rules
        Rule B

        [Run-specific Instructions]
        CLI extra""")
    self.assertEqual(final_state.get('resolver_extra_instructions'), expected)

  def test_playbook_glob_filtering(self):
    mock_run_impl = self.enter_context(
        mock.patch.object(
            llm_agent.LlmAgent,
            '_run_async_impl',
            autospec=True,
            spec_set=True,
        )
    )
    temp_dir = self.create_tempdir()
    root_dir = temp_dir.full_path

    # Java playbook.
    _ = self.create_tempfile(
        file_path=os.path.join(root_dir, '_agents/dori/java.md'),
        content=textwrap.dedent("""\
            ---
            globs: '*.java'
            ---
            Java Instruction"""),
    ).full_path

    # Kotlin playbook.
    _ = self.create_tempfile(
        file_path=os.path.join(root_dir, '_agents/dori/kotlin.md'),
        content=textwrap.dedent("""\
            ---
            globs: '*.kt'
            ---
            Kotlin Instruction"""),
    ).full_path

    conflict_file = self.create_tempfile(
        file_path=os.path.join(root_dir, 'conflict.java'),
        content=textwrap.dedent("""\
            <<<<<<< HEAD
            local
            =======
            remote
            >>>>>>> branch
            """),
    ).full_path

    async def mock_run_async_impl(*_args, **_kwargs):
      for _ in ():
        yield

    mock_run_impl.side_effect = mock_run_async_impl

    extra_state = {
        'enable_playbook': True,
        'resolver_extra_instructions': None,
        'resolver_conflict_files': [conflict_file],
    }

    _, final_state = asyncio.run(
        self._run_agent(root_dir, extra_state=extra_state)
    )

    resolver_extra_instructions = final_state.get('resolver_extra_instructions')
    self.assertIsNotNone(resolver_extra_instructions)
    self.assertIn(
        'Java Instruction', resolver_extra_instructions
    )
    self.assertNotIn(
        'Kotlin Instruction', resolver_extra_instructions
    )

  @parameterized.named_parameters(
      ('approved_tty', True, 'y', True, False),
      ('rejected_tty', True, 'n', False, True),
      ('bypass_non_tty', False, None, True, False),
  )
  def test_interactive_playbook_review(
      self, is_tty, user_input, expected_approved, expected_exit
  ):
    mock_run_impl = self.enter_context(
        mock.patch.object(
            llm_agent.LlmAgent,
            '_run_async_impl',
            autospec=True,
            spec_set=True,
        )
    )
    temp_dir = self.create_tempdir()
    root_dir = temp_dir.full_path

    _ = self.create_tempfile(
        file_path=os.path.join(root_dir, '_agents/dori/global.md'),
        content=textwrap.dedent("""\
            ---
            globs: '*.java'
            ---
            # Global Rules
            Rule A"""),
    ).full_path

    conflict_file = self.create_tempfile(
        file_path=os.path.join(root_dir, 'conflict.java'),
        content=textwrap.dedent("""\
            <<<<<<< HEAD
            local
            =======
            remote
            >>>>>>> branch
            """),
    ).full_path

    mock_run_impl.side_effect = _mock_run_async_impl

    extra_state = {
        'enable_playbook': True,
        'resolver_interactive_playbook_review': True,
        'resolver_conflict_files': [conflict_file],
    }

    mock_stdin = mock.create_autospec(sys.stdin, spec_set=True)
    mock_stdin.isatty.return_value = is_tty

    with mock.patch('sys.stdin', mock_stdin), \
         mock.patch('builtins.input', return_value=user_input) as mock_input:

      if expected_exit:
        with self.assertRaises(SystemExit) as cm:
          asyncio.run(self._run_agent(root_dir, extra_state=extra_state))
        self.assertEqual(cm.exception.code, 1)
      else:
        asyncio.run(self._run_agent(root_dir, extra_state=extra_state))

      if is_tty:
        mock_input.assert_called_once()
      else:
        mock_input.assert_not_called()

      self.assertEqual(mock_run_impl.called, expected_approved)

  def test_runtime_validation_failure(self):
    mock_run_impl = self.enter_context(
        mock.patch.object(
            llm_agent.LlmAgent,
            '_run_async_impl',
            autospec=True,
            spec_set=True,
        )
    )
    temp_dir = self.create_tempdir()
    root_dir = temp_dir.full_path

    # Create an invalid playbook (oversized)
    _ = self.create_tempfile(
        file_path=os.path.join(root_dir, '_agents/dori/global.md'),
        content='a' * 11000,
    ).full_path

    conflict_file = self.create_tempfile(
        file_path=os.path.join(root_dir, 'conflict.java'),
        content=textwrap.dedent("""\
            <<<<<<< HEAD
            local
            =======
            remote
            >>>>>>> branch
            """),
    ).full_path

    extra_state = {
        'enable_playbook': True,
        'resolver_interactive_playbook_review': True,
        'resolver_conflict_files': [conflict_file],
    }

    with self.assertRaises(playbook.PlaybookValidationError):
      asyncio.run(self._run_agent(root_dir, extra_state=extra_state))

    self.assertFalse(mock_run_impl.called)

  @mock.patch.object(
      llm_agent.LlmAgent,
      'run_async',
      autospec=True,
      side_effect=_mock_run_async_impl,
  )
  def test_orchestrator_agent_respects_resolver_max_retries_state(
      self, mock_resolver_run
  ):
    """Verifies that OrchestratorAgent retries up to resolver_max_retries times."""
    temp_dir = self.create_tempdir()
    root_dir = temp_dir.full_path
    conflict_file = self.create_tempfile(
        file_path=os.path.join(root_dir, 'conflict.java'),
        content=textwrap.dedent("""\
            <<<<<<< HEAD
            local
            =======
            remote
            >>>>>>> branch
            """),
    ).full_path

    extra_state = {
        'resolver_conflict_files': [conflict_file],
        'resolver_max_retries': 2,
    }
    asyncio.run(self._run_agent(root_dir, extra_state=extra_state))
    self.assertEqual(mock_resolver_run.call_count, 2)

  @mock.patch.object(
      llm_agent.LlmAgent,
      'run_async',
      autospec=True,
      side_effect=_mock_run_async_impl,
  )
  def test_orchestrator_agent_raises_on_invalid_resolver_max_retries_state(
      self, _
  ):
    """Verifies that OrchestratorAgent raises ValueError if resolver_max_retries > 10."""
    temp_dir = self.create_tempdir()
    root_dir = temp_dir.full_path
    conflict_file = self.create_tempfile(
        file_path=os.path.join(root_dir, 'conflict.java'),
        content=textwrap.dedent("""\
            <<<<<<< HEAD
            local
            =======
            remote
            >>>>>>> branch
            """),
    ).full_path

    extra_state = {
        'resolver_conflict_files': [conflict_file],
        'resolver_max_retries': 999,
    }
    with self.assertRaises(ValueError):
      asyncio.run(self._run_agent(root_dir, extra_state=extra_state))

  def test_conflict_resolver_propagates_thinking_level_to_context_miner(self):
    for level in (genai_types.ThinkingLevel.HIGH, None):
      resolver = conflict_resolver_agent_module.get_conflict_resolver_agent(
          model=google_llm.Gemini(model='gemini-4-argon'),
          thinking_level=level,
      )
      self.assertIsInstance(resolver.planner, built_in_planner.BuiltInPlanner)
      assert isinstance(resolver.planner, built_in_planner.BuiltInPlanner)
      self.assertEqual(
          resolver.planner.thinking_config.thinking_level,
          level,
      )
      self.assertIsNone(resolver.planner.thinking_config.thinking_budget)

      miner_tools = [
          tool
          for tool in resolver.tools
          if isinstance(tool, agent_tool.AgentTool)
      ]
      self.assertLen(miner_tools, 1)
      miner_agent = miner_tools[0].agent
      self.assertIsInstance(miner_agent, llm_agent.LlmAgent)
      assert isinstance(miner_agent, llm_agent.LlmAgent)
      self.assertIsInstance(
          miner_agent.planner, built_in_planner.BuiltInPlanner
      )
      assert isinstance(miner_agent.planner, built_in_planner.BuiltInPlanner)
      self.assertEqual(
          miner_agent.planner.thinking_config.thinking_level,
          level,
      )
      self.assertIsNone(miner_agent.planner.thinking_config.thinking_budget)

  def test_build_thinking_config_across_model_generations(self):
    gemini4_default = dori_types.build_thinking_config(
        model=google_llm.Gemini(model='gemini-4-argon'),
        thinking_level=None,
    )
    self.assertIsNone(gemini4_default.thinking_level)
    self.assertIsNone(gemini4_default.thinking_budget)

    gemini3_default = dori_types.build_thinking_config(
        model=google_llm.Gemini(model='gemini-3.8-flash'),
        thinking_level=None,
    )
    self.assertIsNone(gemini3_default.thinking_level)
    self.assertIsNone(gemini3_default.thinking_budget)

    gemini25_default = dori_types.build_thinking_config(
        model=google_llm.Gemini(model='gemini-2.5-pro'),
        thinking_level=None,
    )
    self.assertIsNone(gemini25_default.thinking_level)
    self.assertEqual(gemini25_default.thinking_budget, -1)

    with self.assertRaisesRegex(ValueError, 'not supported for legacy model'):
      dori_types.build_thinking_config(
          model=google_llm.Gemini(model='gemini-2.5-pro'),
          thinking_level=genai_types.ThinkingLevel.HIGH,
      )

    for model_id in (
        'gemini-4-argon',
        'gemini-3.8-flash',
        'gemini-3.1-pro',
        'gemini-3.0-pro',
        'models/gemini-3.1-pro-preview',
    ):
      with self.assertRaisesRegex(
          ValueError, 'thinking_level=MINIMAL is not supported'
      ):
        dori_types.build_thinking_config(
            model=google_llm.Gemini(model=model_id),
            thinking_level=genai_types.ThinkingLevel.MINIMAL,
        )

    flash35_minimal = dori_types.build_thinking_config(
        model=google_llm.Gemini(model='gemini-3.5-flash'),
        thinking_level=genai_types.ThinkingLevel.MINIMAL,
    )
    self.assertEqual(
        flash35_minimal.thinking_level,
        genai_types.ThinkingLevel.MINIMAL,
    )
    self.assertIsNone(flash35_minimal.thinking_budget)

    fixer = build_error_fix_agent_module.get_build_error_fix_agent(
        model=google_llm.Gemini(model='gemini-4-argon'),
        thinking_level=genai_types.ThinkingLevel.LOW,
    )
    self.assertIsInstance(fixer.planner, built_in_planner.BuiltInPlanner)
    assert isinstance(fixer.planner, built_in_planner.BuiltInPlanner)
    self.assertEqual(
        fixer.planner.thinking_config.thinking_level,
        genai_types.ThinkingLevel.LOW,
    )
    self.assertIsNone(fixer.planner.thinking_config.thinking_budget)

  @parameterized.product(
      model_id=(
          'gemini-4-hydrogen',
          'models/gemini-4-hydrogen',
          'gemini-4-neon',
          'models/gemini-4-neon',
      ),
      level=(
          None,
          genai_types.ThinkingLevel.LOW,
          genai_types.ThinkingLevel.MEDIUM,
          genai_types.ThinkingLevel.HIGH,
          genai_types.ThinkingLevel.XHIGH,
      ),
  )
  def test_xhigh_models_support_expected_thinking_levels(
      self,
      model_id: str,
      level: genai_types.ThinkingLevel | None,
  ):
    cfg = dori_types.build_thinking_config(
        model=google_llm.Gemini(model=model_id),
        thinking_level=level,
    )
    self.assertEqual(cfg.thinking_level, level)
    self.assertIsNone(cfg.thinking_budget)

  @parameterized.named_parameters(
      dict(testcase_name='hydrogen', model_id='gemini-4-hydrogen'),
      dict(
          testcase_name='hydrogen_prefixed',
          model_id='models/gemini-4-hydrogen',
      ),
      dict(testcase_name='neon', model_id='gemini-4-neon'),
      dict(testcase_name='neon_prefixed', model_id='models/gemini-4-neon'),
  )
  def test_xhigh_models_reject_minimal_thinking_level(self, model_id: str):
    with self.assertRaisesRegex(
        ValueError,
        r'thinking_level=MINIMAL is not supported.*use LOW, MEDIUM, HIGH,'
        r' XHIGH\.',
    ):
      dori_types.build_thinking_config(
          model=google_llm.Gemini(model=model_id),
          thinking_level=genai_types.ThinkingLevel.MINIMAL,
      )

  @parameterized.named_parameters(
      dict(testcase_name='carbon', model_id='gemini-4-carbon'),
      dict(testcase_name='argon', model_id='gemini-4-argon'),
      dict(testcase_name='gemini_3_8_flash', model_id='gemini-3.8-flash'),
      dict(testcase_name='gemini_3_5_flash', model_id='gemini-3.5-flash'),
      dict(testcase_name='gemini_3_1_pro', model_id='gemini-3.1-pro'),
  )
  def test_non_xhigh_models_reject_xhigh_thinking_level(self, model_id: str):
    with self.assertRaisesRegex(
        ValueError, 'thinking_level=XHIGH is not supported'
    ):
      dori_types.build_thinking_config(
          model=google_llm.Gemini(model=model_id),
          thinking_level=genai_types.ThinkingLevel.XHIGH,
      )

  def test_legacy_model_rejects_xhigh_thinking_level(self):
    with self.assertRaisesRegex(ValueError, 'not supported for legacy model'):
      dori_types.build_thinking_config(
          model=google_llm.Gemini(model='gemini-2.5-pro'),
          thinking_level=genai_types.ThinkingLevel.XHIGH,
      )

  @parameterized.named_parameters(
      dict(testcase_name='hydrogen', model_id='gemini-4-hydrogen'),
      dict(testcase_name='neon', model_id='gemini-4-neon'),
  )
  def test_xhigh_thinking_level_propagates_to_agents_and_config(
      self, model_id: str
  ):
    resolver = conflict_resolver_agent_module.get_conflict_resolver_agent(
        model=google_llm.Gemini(model=model_id),
        thinking_level=genai_types.ThinkingLevel.XHIGH,
    )
    self.assertIsInstance(resolver.planner, built_in_planner.BuiltInPlanner)
    assert isinstance(resolver.planner, built_in_planner.BuiltInPlanner)
    self.assertEqual(
        resolver.planner.thinking_config.thinking_level,
        genai_types.ThinkingLevel.XHIGH,
    )
    self.assertIsNone(resolver.planner.thinking_config.thinking_budget)

    miner_tools = [
        tool
        for tool in resolver.tools
        if isinstance(tool, agent_tool.AgentTool)
    ]
    self.assertLen(miner_tools, 1)
    miner_agent = miner_tools[0].agent
    self.assertIsInstance(miner_agent, llm_agent.LlmAgent)
    assert isinstance(miner_agent, llm_agent.LlmAgent)
    self.assertIsInstance(miner_agent.planner, built_in_planner.BuiltInPlanner)
    assert isinstance(miner_agent.planner, built_in_planner.BuiltInPlanner)
    self.assertEqual(
        miner_agent.planner.thinking_config.thinking_level,
        genai_types.ThinkingLevel.XHIGH,
    )
    self.assertIsNone(miner_agent.planner.thinking_config.thinking_budget)

    fixer = build_error_fix_agent_module.get_build_error_fix_agent(
        model=google_llm.Gemini(model=model_id),
        thinking_level=genai_types.ThinkingLevel.XHIGH,
    )
    self.assertIsInstance(fixer.planner, built_in_planner.BuiltInPlanner)
    assert isinstance(fixer.planner, built_in_planner.BuiltInPlanner)
    self.assertEqual(
        fixer.planner.thinking_config.thinking_level,
        genai_types.ThinkingLevel.XHIGH,
    )
    self.assertIsNone(fixer.planner.thinking_config.thinking_budget)

    parsed_config = dori_config.DoriConfig.model_validate_json(
        f'{{"model_name": "{model_id}", "thinking_level": "xhigh"}}'
    )
    self.assertEqual(
        parsed_config.thinking_level,
        genai_types.ThinkingLevel.XHIGH,
    )

  def test_thinking_level_flag_accepts_xhigh(self):
    thinking_level_parser = flags.FLAGS['thinking_level'].parser
    self.assertIsInstance(thinking_level_parser, flags.EnumParser)
    assert isinstance(thinking_level_parser, flags.EnumParser)
    self.assertIn('xhigh', thinking_level_parser.enum_values)
    self.assertEqual(thinking_level_parser.parse('xhigh'), 'xhigh')

  def test_litellm_auto_routing_and_planner(self):
    self.assertTrue(dori_types.is_gemini_model('gemini-3.8-flash'))
    self.assertTrue(
        dori_types.is_gemini_model('models/gemini-3.1-pro-preview')
    )
    self.assertFalse(dori_types.is_gemini_model('openai/gpt-4o'))
    self.assertFalse(
        dori_types.is_gemini_model('anthropic/claude-sonnet-4-20250514')
    )
    self.assertFalse(dori_types.is_gemini_model('gemini/gemini-2.5-pro'))

    gemini_resolved = dori_types.build_model(
        'gemini-3.8-flash',
        api_key='should-not-wrap',
        api_base='https://example.invalid',
    )
    self.assertIsInstance(gemini_resolved, google_llm.Gemini)
    self.assertEqual(gemini_resolved.model, 'gemini-3.8-flash')
    self.assertIsInstance(
        dori_types.build_planner(gemini_resolved),
        built_in_planner.BuiltInPlanner,
    )

    litellm_resolved = dori_types.build_model(
        'openai/gpt-4o',
        api_key='sk-test',
        api_base='https://llm.example.com/v1',
    )
    self.assertIsInstance(litellm_resolved, lite_llm.LiteLlm)
    assert isinstance(litellm_resolved, lite_llm.LiteLlm)
    self.assertEqual(litellm_resolved.model, 'openai/gpt-4o')
    self.assertIsNone(dori_types.build_planner(litellm_resolved))
    self.assertIsNone(
        dori_types.build_planner(
            lite_llm.LiteLlm(model='gemini/gemini-2.5-pro')
        )
    )

    with mock.patch.dict(os.environ, {}, clear=True):
      root = dori_agent.root_agent(
          model_name='openai/gpt-4o',
          api_key='sk-test',
          api_base='https://llm.example.com/v1',
      )
      self.assertNotIn('GOOGLE_GENAI_USE_VERTEXAI', os.environ)
      self.assertIsInstance(root.conflict_resolver.model, lite_llm.LiteLlm)
      self.assertIsInstance(root.build_error_fixer.model, lite_llm.LiteLlm)
      self.assertIsNone(root.conflict_resolver.planner)
      self.assertIsNone(root.build_error_fixer.planner)

    # A model instance passed as model_name is used as-is.
    with mock.patch.dict(os.environ, {}, clear=True):
      root = dori_agent.root_agent(model_name=litellm_resolved)
      self.assertNotIn('GOOGLE_GENAI_USE_VERTEXAI', os.environ)
      self.assertIs(root.conflict_resolver.model, litellm_resolved)
      self.assertIs(root.build_error_fixer.model, litellm_resolved)

    gemini_model = google_llm.Gemini(model='gemini-3.8-flash')
    with mock.patch.dict(os.environ, {'GOOGLE_API_KEY': 'k'}, clear=True):
      root = dori_agent.root_agent(model_name=gemini_model)
      self.assertEqual(os.environ['GOOGLE_GENAI_USE_VERTEXAI'], 'false')
      self.assertIs(root.conflict_resolver.model, gemini_model)
      self.assertIsInstance(
          root.conflict_resolver.planner, built_in_planner.BuiltInPlanner
      )

  def test_build_model_forwards_litellm_args(self):
    model = dori_types.build_model(
        'openai/gpt-4o',
        api_key='sk-test',
        api_base='https://llm.example.com/v1',
    )
    self.assertIsInstance(model, lite_llm.LiteLlm)
    assert isinstance(model, lite_llm.LiteLlm)
    args = model._additional_args  # pylint: disable=protected-access
    self.assertEqual(args['api_key'], 'sk-test')
    self.assertEqual(args['api_base'], 'https://llm.example.com/v1')
    self.assertIs(args['drop_params'], True)

  @parameterized.named_parameters(
      ('default', {}, 65535, 0.0),
      (
          'custom',
          {'max_output_tokens': 16384, 'model_temperature': 1.0},
          16384,
          1.0,
      ),
  )
  def test_generation_config_params(
      self, root_agent_kwargs, expected_tokens, expected_temperature
  ):
    with mock.patch.dict(os.environ, {}, clear=True):
      root = dori_agent.root_agent(
          model_name='openai/gpt-4o', **root_agent_kwargs
      )
    miners = [
        tool.agent
        for tool in root.conflict_resolver.tools
        if isinstance(tool, agent_tool.AgentTool)
    ]
    self.assertLen(miners, 1)
    sub_agents = (root.conflict_resolver, root.build_error_fixer, *miners)
    for sub_agent in sub_agents:
      self.assertIsInstance(sub_agent, llm_agent.LlmAgent)
      assert isinstance(sub_agent, llm_agent.LlmAgent)
      sub_config = sub_agent.generate_content_config
      self.assertIsNotNone(sub_config)
      assert sub_config is not None
      self.assertEqual(sub_config.max_output_tokens, expected_tokens)
      self.assertEqual(sub_config.temperature, expected_temperature)
      self.assertIsNone(sub_config.thinking_config)

  def test_summarizer_uses_litellm_model(self):
    global_config = dori_config.DoriConfig(
        model_name='openai/gpt-4o',
        api_key='sk-test',
        api_base='https://llm.example.com/v1',
    )
    params = dori_config.ConflictResolverParams(
        root_dir='/tmp',
        recursive=True,
        enable_playbook=False,
        interactive_playbook_review=False,
        extra_instructions=None,
        conflict_files=['file1'],
    )
    with (
        mock.patch.object(
            llm_event_summarizer,
            'LlmEventSummarizer',
            wraps=llm_event_summarizer.LlmEventSummarizer,
        ) as mock_summarizer,
        mock.patch.dict(os.environ, {}, clear=True),
    ):
      dori_agent_cli.ConflictResolverRuntime(
          global_config=global_config,
          params=params,
          session_service=self.session_service,
      )
    llm = mock_summarizer.call_args.kwargs['llm']
    self.assertIsInstance(llm, lite_llm.LiteLlm)
    self.assertEqual(llm.model, 'openai/gpt-4o')
    args = llm._additional_args  # pylint: disable=protected-access
    self.assertEqual(args['api_key'], 'sk-test')
    self.assertEqual(args['api_base'], 'https://llm.example.com/v1')

  @parameterized.named_parameters(
      ('litellm', 'openai/gpt-4o', False),
      ('gemini', 'gemini-3.8-flash', True),
  )
  def test_main_sets_google_api_key_only_for_gemini(
      self, model_name, expect_set
  ):
    root_dir = self.create_tempdir()
    root_dir.create_file('no_conflict.txt', content='no conflict\n')
    config_file = self.create_tempfile(
        'config.json',
        content=json.dumps({
            'model_name': model_name,
            'api_key': 'test-key',
            'workflow': [{
                'agent': 'conflict_resolver',
                'config': {'conflict_paths': [root_dir.full_path]},
            }],
        }),
    )
    with (
        mock.patch.object(
            dori_agent_cli.dori_startup, 'run', autospec=True
        ),
        mock.patch.dict(os.environ, {}, clear=True),
        flagsaver.flagsaver(config=config_file.full_path),
    ):
      dori_agent_cli.main([])
      self.assertEqual('GOOGLE_API_KEY' in os.environ, expect_set)

  def test_llm_config_loading(self):
    config_file = self.create_tempfile(
        'config.json',
        content=json.dumps({
            'model_name': 'ollama_chat/gemma4',
            'api_base': 'http://localhost:11434',
            'max_output_tokens': 8192,
            'model_temperature': 0.5,
        }),
    )
    with flagsaver.flagsaver(config=config_file.full_path):
      config = dori_config.load_from_flags()
    self.assertEqual(config.api_base, 'http://localhost:11434')
    self.assertEqual(config.max_output_tokens, 8192)
    self.assertEqual(config.model_temperature, 0.5)

    with flagsaver.as_parsed(
        config=config_file.full_path,
        api_base='http://other:11434',
        max_output_tokens='4096',
        model_temperature='1.0',
    ):
      config = dori_config.load_from_flags()
    self.assertEqual(config.api_base, 'http://other:11434')
    self.assertEqual(config.max_output_tokens, 4096)
    self.assertEqual(config.model_temperature, 1.0)

    with flagsaver.as_parsed(
        model_name='ollama_chat/gemma4', api_base='http://localhost:11434'
    ):
      config = dori_config.load_from_flags()
    self.assertEqual(config.api_base, 'http://localhost:11434')
    self.assertEqual(config.max_output_tokens, 65535)
    self.assertEqual(config.model_temperature, 0.0)


if __name__ == '__main__':
  absltest.main()
