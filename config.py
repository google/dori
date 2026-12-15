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

"""Configurations for Dori ADK agents and workflows."""

import dataclasses
import os
from typing import Any, Literal

from absl import flags
from google.genai import types as genai_types
import pydantic

import constants as dori_constants
from build_error_fix_agent import flags as build_error_fix_agent_flags
from conflict_resolver_agent import flags as conflict_resolver_flags
from utils import conflict as conflict_utils
from playbook import playbook


DEFAULT_MODEL_NAME = 'gemini-3.8-flash'
DEFAULT_GCP_PROJECT_ID = ''
DEFAULT_GCP_LOCATION = 'global'


CONFIG = flags.DEFINE_string(
    'config',
    None,
    'Path to the JSON configuration file.',
)
THOUGHTS = flags.DEFINE_bool(
    'thoughts', False, 'Whether to include thoughts in the LLM response.'
)
THINKING_LEVEL = flags.DEFINE_enum(
    'thinking_level',
    None,
    ['minimal', 'low', 'medium', 'high', 'xhigh'],
    'Thinking level to use for the agents.',
)
API_KEY = flags.DEFINE_string(
    'api_key',
    None,
    'API key to use for the LLM API.',
)
API_BASE = flags.DEFINE_string(
    'api_base',
    None,
    'Base URL for custom LLM API endpoints.',
)
GCP_PROJECT_ID = flags.DEFINE_string(
    'gcp_project_id',
    DEFAULT_GCP_PROJECT_ID,
    'GCP project ID for Gemini API.',
)
GCP_LOCATION = flags.DEFINE_string(
    'gcp_location',
    DEFAULT_GCP_LOCATION,
    'GCP location for Gemini API.',
)
MODEL_NAME = flags.DEFINE_string(
    'model_name',
    DEFAULT_MODEL_NAME,
    'Model name to use for the agents.',
)
STATS_OUT = flags.DEFINE_string(
    'stats_out',
    None,
    'Path to write structured execution statistics in JSON format.',
)
MAX_OUTPUT_TOKENS = flags.DEFINE_integer(
    'max_output_tokens',
    dori_constants.DEFAULT_MAX_OUTPUT_TOKENS,
    'Maximum number of output tokens for each LLM response.',
    lower_bound=1,
)
MODEL_TEMPERATURE = flags.DEFINE_float(
    'model_temperature',
    dori_constants.DEFAULT_MODEL_TEMPERATURE,
    'Sampling temperature for LLM responses.',
)
MAX_LLM_CALLS = flags.DEFINE_integer(
    'max_llm_calls',
    None,
    'Maximum number of LLM calls allowed for the entire agent run.',
    lower_bound=1,
)


@flags.multi_flags_validator(
    flag_names=['gcp_project_id', 'api_key'],
    message='--gcp_project_id and --api_key cannot be set at the same time.',
)
def _check_gcp_flags_and_api_key_mutually_exclusive(
    _: dict[str, Any],
) -> bool:
  """Validates that --gcp_project_id and --api_key are mutually exclusive."""
  api_key = flags.FLAGS['api_key']
  project_id = flags.FLAGS['gcp_project_id']

  proj_active = api_key.present and api_key.value is not None
  key_active = project_id.present and project_id.value is not None
  if proj_active and key_active:
    return False
  return True


@dataclasses.dataclass(frozen=True)
class ConflictResolverParams:
  """Parameters for the Dori merge conflict resolver agent.

  Attributes:
    root_dir: The root directory to search for conflicts.
    recursive: Whether to search recursively for conflicts.
    extra_instructions: Extra instructions to pass to the LLM.
    conflict_files: A list of conflict files to resolve, relative to root_dir.
    enable_playbook: Whether to discover and stack playbooks.
    interactive_playbook_review: Whether to interactively prompt the user to
      review playbooks.
    max_playbook_size_kb: Maximum allowed playbook file size in KB.
    agent_log_path: The path to the agent log file.
    max_retries: The maximum number of retry attempts for conflict resolution.
  """

  root_dir: str
  recursive: bool
  enable_playbook: bool
  interactive_playbook_review: bool
  max_playbook_size_kb: int = playbook.DEFAULT_MAX_PLAYBOOK_SIZE_KB
  extra_instructions: str | None = None
  conflict_files: list[str] = dataclasses.field(default_factory=list)
  agent_log_path: str | None = None
  max_retries: int = dori_constants.DEFAULT_RESOLVER_MAX_RETRIES


@dataclasses.dataclass(frozen=True)
class BuildErrorFixerParams:
  """Parameters for the Dori build error fixer agent."""

  root_dir: str | None
  upload_cl_branch: str | None
  upload_cl_remote: str
  previous_cl_hashtags: list[str]
  cl_hashtags: list[str] | None
  build_command: str
  error_log_path: str | None
  use_build_error_proto: bool
  build_error_proto_path: str | None
  extra_prompt_path: str | None
  agent_log_path: str | None


class ConflictResolverConfig(pydantic.BaseModel):
  """Configuration schema for the merge conflict resolver agent."""

  conflict_paths: list[str]
  recursive: bool = False
  enable_playbook: bool = False
  interactive_playbook_review: bool = True
  max_playbook_size_kb: int = playbook.DEFAULT_MAX_PLAYBOOK_SIZE_KB
  root_dir: str | None = None
  extra_instructions: str | None = None
  agent_log_path: str | None = None
  max_retries: int = dori_constants.DEFAULT_RESOLVER_MAX_RETRIES

  @pydantic.model_validator(mode='after')
  def validate_config(self) -> 'ConflictResolverConfig':
    if not (
        1 <= self.max_retries <= dori_constants.MAX_ALLOWED_RESOLVER_RETRIES
    ):
      raise ValueError(
          'max_retries must be between 1 and'
          f' {dori_constants.MAX_ALLOWED_RESOLVER_RETRIES} (hard limit is'
          f' {dori_constants.MAX_ALLOWED_RESOLVER_RETRIES}).'
      )
    for p in self.conflict_paths:
      if not os.path.exists(p):
        raise ValueError(f'Conflict path does not exist: {p}')
    if self.root_dir and not os.path.isdir(self.root_dir):
      raise ValueError(f'Root dir is not a directory: {self.root_dir}')
    return self

  def get_params(self) -> ConflictResolverParams:
    """Resolves and returns ConflictResolverParams."""
    abs_all_paths = [os.path.abspath(p) for p in self.conflict_paths]

    if self.root_dir is not None:
      root_dir = os.path.abspath(self.root_dir)
    elif abs_all_paths:
      root_dir = os.path.commonpath(abs_all_paths)
      if not os.path.isdir(root_dir):
        root_dir = os.path.dirname(root_dir)
    else:
      raise ValueError('Cannot determine root_dir.')

    conflict_files = []
    for path in abs_all_paths:
      if os.path.isdir(path):
        expanded_files = conflict_utils.find_conflict_files(
            abs_path=path,
            recursive=self.recursive,
        )
        conflict_files.extend(
            [os.path.relpath(f, root_dir) for f in expanded_files]
        )
      elif os.path.isfile(path):
        conflict_files.append(os.path.relpath(path, root_dir))

    return ConflictResolverParams(
        root_dir=root_dir,
        recursive=self.recursive,
        enable_playbook=self.enable_playbook,
        interactive_playbook_review=self.interactive_playbook_review,
        max_playbook_size_kb=self.max_playbook_size_kb,
        extra_instructions=self.extra_instructions,
        conflict_files=list(dict.fromkeys(conflict_files)),
        agent_log_path=self.agent_log_path,
        max_retries=self.max_retries,
    )


class BuildErrorFixerConfig(pydantic.BaseModel):
  """Configuration schema for the build error fixer agent."""

  build_command: str
  root_dir: str | None = None
  upload_cl_branch: str | None = None
  upload_cl_remote: str = 'origin'
  previous_cl_hashtags: list[str] = pydantic.Field(
      default_factory=lambda: []
  )
  cl_hashtags: list[str] | None = None
  error_log_path: str | None = None
  use_build_error_proto: bool = True
  build_error_proto_path: str | None = None
  extra_prompt_path: str | None = None
  agent_log_path: str | None = None

  @pydantic.model_validator(mode='after')
  def validate_paths(self) -> 'BuildErrorFixerConfig':
    if self.root_dir and not os.path.isdir(self.root_dir):
      raise ValueError(
          f'Root dir does not exist or is not a directory: {self.root_dir}'
      )
    return self

  def get_params(self) -> BuildErrorFixerParams:
    """Returns BuildErrorFixerParams."""
    return BuildErrorFixerParams(
        root_dir=self.root_dir,
        upload_cl_branch=self.upload_cl_branch,
        upload_cl_remote=self.upload_cl_remote,
        previous_cl_hashtags=self.previous_cl_hashtags,
        cl_hashtags=self.cl_hashtags,
        build_command=self.build_command,
        error_log_path=self.error_log_path,
        use_build_error_proto=self.use_build_error_proto,
        build_error_proto_path=self.build_error_proto_path,
        extra_prompt_path=self.extra_prompt_path,
        agent_log_path=self.agent_log_path,
    )


class ConflictResolverStep(pydantic.BaseModel):
  agent: Literal['conflict_resolver']
  config: ConflictResolverConfig
  step: str = 'Resolve conflicts'


class BuildErrorFixerStep(pydantic.BaseModel):
  agent: Literal['build_error_fixer']
  config: BuildErrorFixerConfig
  step: str = 'Fix build errors'


WorkflowStep = ConflictResolverStep | BuildErrorFixerStep


class DoriConfig(pydantic.BaseModel):
  """Root configuration schema for Dori agents."""

  # GCP & LLM Settings
  model_name: str = DEFAULT_MODEL_NAME
  gcp_project_id: str = DEFAULT_GCP_PROJECT_ID
  gcp_location: str = DEFAULT_GCP_LOCATION
  api_key: str | None = None
  api_base: str | None = None
  thinking_level: genai_types.ThinkingLevel | None = None
  max_output_tokens: int = pydantic.Field(
      default=dori_constants.DEFAULT_MAX_OUTPUT_TOKENS, ge=1
  )
  model_temperature: float = dori_constants.DEFAULT_MODEL_TEMPERATURE

  # Execution & Telemetry Settings
  thoughts: bool = False
  stats_out: str | None = None
  max_llm_calls: int | None = None

  # Workflow Pipeline
  workflow: list[WorkflowStep] = pydantic.Field(default_factory=list)

  @pydantic.model_validator(mode='after')
  def validate_mutually_exclusive(self) -> 'DoriConfig':
    if self.api_key and self.gcp_project_id != DEFAULT_GCP_PROJECT_ID:
      raise ValueError(
          'api_key and gcp_project_id cannot be set at the same time.'
      )
    return self



def load_from_flags() -> DoriConfig:
  """Loads and parses the DoriConfig, supporting legacy flags override.

  Returns:
    The merged DoriConfig instance.
  """
  config_path = CONFIG.value

  if config_path:
    with open(config_path, 'r') as f:
      config = DoriConfig.model_validate_json(f.read())

    # Merge / Override with command-line flags if explicitly provided
    if THOUGHTS.present:
      config.thoughts = THOUGHTS.value
    if API_KEY.present:
      config.api_key = API_KEY.value
    if API_BASE.present:
      config.api_base = API_BASE.value
    if GCP_PROJECT_ID.present:
      config.gcp_project_id = GCP_PROJECT_ID.value
    if GCP_LOCATION.present:
      config.gcp_location = GCP_LOCATION.value
    if MODEL_NAME.present:
      config.model_name = MODEL_NAME.value
    if THINKING_LEVEL.present:
      config.thinking_level = (
          genai_types.ThinkingLevel(THINKING_LEVEL.value)
          if THINKING_LEVEL.value
          else None
      )
    if STATS_OUT.present:
      config.stats_out = STATS_OUT.value
    if MAX_LLM_CALLS.present:
      config.max_llm_calls = MAX_LLM_CALLS.value
    if MAX_OUTPUT_TOKENS.present:
      config.max_output_tokens = MAX_OUTPUT_TOKENS.value
    if MODEL_TEMPERATURE.present:
      config.model_temperature = MODEL_TEMPERATURE.value
    if conflict_resolver_flags.RESOLVER_MAX_RETRIES.present:
      for step in config.workflow:
        if isinstance(step, ConflictResolverStep):
          step.config.max_retries = (
              conflict_resolver_flags.RESOLVER_MAX_RETRIES.value
          )
  else:
    # Build config from legacy flat flags
    bef_flags = build_error_fix_agent_flags
    cr_flags = conflict_resolver_flags
    workflow = []

    if cr_flags.RESOLVER_ENABLE.value:
      cr_config = ConflictResolverConfig(
          conflict_paths=cr_flags.RESOLVER_CONFLICT_PATH.value or [],
          recursive=cr_flags.RESOLVER_RECURSIVE.value,
          root_dir=cr_flags.RESOLVER_ROOT_DIR.value,
          extra_instructions=cr_flags.RESOLVER_EXTRA_INSTRUCTIONS.value,
          enable_playbook=cr_flags.RESOLVER_ENABLE_PLAYBOOK.value,
          interactive_playbook_review=cr_flags.RESOLVER_INTERACTIVE_PLAYBOOK_REVIEW.value,
          agent_log_path=cr_flags.RESOLVER_AGENT_LOG_PATH.value,
          max_retries=cr_flags.RESOLVER_MAX_RETRIES.value,
      )

      workflow.append(
          ConflictResolverStep(
              agent='conflict_resolver',
              config=cr_config,
          )
      )

    if bef_flags.BUILD_ERROR_FIXER_ENABLE.value:
      bef_config = BuildErrorFixerConfig(
          build_command=bef_flags.BUILD_ERROR_FIXER_BUILD_COMMAND.value,  # pyrefly: ignore[bad-argument-type]
          root_dir=bef_flags.BUILD_ERROR_FIXER_ROOT_DIR.value,
          upload_cl_branch=bef_flags.BUILD_ERROR_FIXER_UPLOAD_CL_BRANCH.value,
          upload_cl_remote=bef_flags.BUILD_ERROR_FIXER_UPLOAD_CL_REMOTE.value,
          previous_cl_hashtags=(
              bef_flags.BUILD_ERROR_FIXER_PREVIOUS_CL_HASHTAGS.value
          ),
          cl_hashtags=bef_flags.BUILD_ERROR_FIXER_CL_HASHTAGS.value,
          error_log_path=bef_flags.BUILD_ERROR_FIXER_ERROR_LOG_PATH.value,
          use_build_error_proto=(
              bef_flags.BUILD_ERROR_FIXER_USE_BUILD_ERROR_PROTO.value
          ),
          build_error_proto_path=(
              bef_flags.BUILD_ERROR_FIXER_BUILD_ERROR_PROTO_PATH.value
          ),
          extra_prompt_path=bef_flags.BUILD_ERROR_FIXER_EXTRA_PROMPT_PATH.value,
          agent_log_path=bef_flags.BUILD_ERROR_FIXER_AGENT_LOG_PATH.value,
      )
      workflow.append(
          BuildErrorFixerStep(
              agent='build_error_fixer',
              config=bef_config,
          )
      )

    config = DoriConfig(
        thoughts=THOUGHTS.value,
        api_key=API_KEY.value,
        api_base=API_BASE.value,
        gcp_project_id=GCP_PROJECT_ID.value,
        gcp_location=GCP_LOCATION.value,
        model_name=MODEL_NAME.value,
        stats_out=STATS_OUT.value,
        max_llm_calls=MAX_LLM_CALLS.value,
        max_output_tokens=MAX_OUTPUT_TOKENS.value,
        model_temperature=MODEL_TEMPERATURE.value,
        thinking_level=(
            genai_types.ThinkingLevel(THINKING_LEVEL.value)
            if THINKING_LEVEL.value
            else None
        ),
        workflow=workflow,
    )

  return config
