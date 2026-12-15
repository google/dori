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

"""Tools for merging manifest and projects."""

import asyncio
import datetime
import logging
import os
import re
import shutil
import tempfile
import time
from typing import Any, Callable, Dict, List, Tuple
import xml.etree.ElementTree as ET
import zoneinfo

from google.adk.tools import tool_context as ToolContext
from tools import repo

# Project Specific Groups
REMOVE_GROUPS = frozenset({
    'intel',
    'intel_sensors',
    'invensense',
    'hikey',
    'beagle_x15',
    'darwin',
    'platform-darwin',
    'qcom_wlan',
    'pixel',
})

# Gerrit Specific Constants
MANIFEST_UPDATE_HASHTAG = 'dori_new_project'
MANIFEST_MERGE_HASHTAG = 'dori_manifest'
MAX_PUSH_RETRIES = 5
MAX_CONCURRENT_MERGES = 8

# Global state to track platform update tasks
_platform_update_tasks = {}

# Regex pattern template to match a <project> tag (self-closing
# or with children) supporting multi-line attributes. {name} must
# be escaped before formatting.
_PROJECT_REMOVE_PATTERN_TEMPLATE = (
    r'(?:^[ \t]*)?<project\b[^>]*?\bname=["\']{name}["\'][^>]*?'
    r'(?:\s*/>|>.*?</project>)[ \t]*\n?'
)

# Regex to match a 40-character SHA1 hash
_SHA1_PATTERN = re.compile(r'^[0-9a-fA-F]{40}$')


def _is_sha1(maybe_sha1: str | None) -> bool:
  """Determine if the given string is a 40-character SHA1 hash."""
  if not maybe_sha1:
    return False
  return bool(_SHA1_PATTERN.fullmatch(maybe_sha1))


async def _run_git_command(
    args: List[str],
    cwd: str | None = None
) -> Tuple[bool, str]:
  """Internal helper to execute 'git' commands asynchronously.

  Args:
    args: List of arguments to pass to the git command.
    cwd: Directory in which to execute the command.

  Returns:
    A tuple of (success_boolean, output_string).
  """
  try:
    proc = await asyncio.create_subprocess_exec(
        'git',
        *args,
        cwd=cwd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    stdout, _ = await proc.communicate()
    output = stdout.decode('utf-8', errors='replace').strip()
    return proc.returncode == 0, output
  except OSError as e:
    return False, f'OS error during git command: {str(e)}'
  except UnicodeDecodeError as e:
    return False, f'Failed to decode git output: {str(e)}'


async def _run_repo_command(
    args: List[str],
    cwd: str | None = None
) -> Tuple[bool, str]:
  """Internal helper to execute 'repo' commands asynchronously.

  Args:
    args: List of arguments to pass to the repo command.
    cwd: Directory in which to execute the command.

  Returns:
    A tuple of (success_boolean, output_string).
  """
  try:
    proc = await asyncio.create_subprocess_exec(
        'repo',
        *args,
        cwd=cwd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    stdout, _ = await proc.communicate()
    output = stdout.decode('utf-8', errors='replace').strip()
    return proc.returncode == 0, output
  except OSError as e:
    return False, f'OS error during repo command: {str(e)}'
  except UnicodeDecodeError as e:
    return False, f'Failed to decode repo output: {str(e)}'


def _is_relevant_project(
    project_element: ET.Element
) -> bool:
  """Checks if a project element matches the system group rules.

  Args:
    project_element: The XML element of the project to check.

  Returns:
    True if the project belongs to the relevant groups, False otherwise.
  """
  groups_str = project_element.get('groups', '')
  groups = set(groups_str.replace(',', ' ').split())

  if groups.intersection(REMOVE_GROUPS):
    return False
  return True


async def _fetch_remote_manifest(
    gerrit_url: str,
    target_branch: str,
    commit_id: str,
    file_name: str,
    manifest_project: str = 'platform/manifest',
    tool_context: ToolContext.ToolContext | None = None,
) -> str:
  """Internal helper to fetch XML content with local cache prioritization.

  Args:
    gerrit_url: The target Gerrit URL.
    target_branch: The branch to fetch.
    commit_id: The commit to show.
    file_name: The XML filename.
    manifest_project: The manifest repository path.
    tool_context: Optional tool context for retrieving root_dir.

  Returns:
    The raw XML string or an empty string on failure.
  """
  # 1. Prioritize local manifest repository cache if available
  root_dir = (
      tool_context.state.get('root_dir', '/workspace')
      if tool_context
      else '/workspace'
  )
  remote_name = (
      tool_context.state.get('upload_cl_remote', 'origin')
      if tool_context
      else 'origin'
  )
  local_manifest_dir = os.path.join(root_dir, '.repo', 'manifests')

  if os.path.exists(local_manifest_dir):
    logging.info(
        '[merge_agent] Fetching remote manifest from local cache: %s (branch:'
        ' %s, commit: %s)',
        local_manifest_dir,
        target_branch,
        commit_id,
    )
    await _run_git_command(
        ['fetch', remote_name, target_branch], cwd=local_manifest_dir
    )
    if commit_id not in ('HEAD', 'FETCH_HEAD'):
      await _run_git_command(
          ['fetch', remote_name, commit_id], cwd=local_manifest_dir
      )

    show_commit = (
        'FETCH_HEAD' if commit_id in ('HEAD', 'FETCH_HEAD') else commit_id
    )
    success, output = await _run_git_command(
        ['show', f'{show_commit}:{file_name}'], cwd=local_manifest_dir
    )
    if success and output:
      return output
    logging.warning(
        '[merge_agent] Local cache git show failed for %s:%s. Triggering temp'
        ' clone fallback...',
        show_commit,
        file_name,
    )

  # 2. Fallback to temporary directory clone if local cache misses
  manifest_url = f'{gerrit_url}/{manifest_project}'
  with tempfile.TemporaryDirectory() as temp_dir:
    logging.info(
        '[merge_agent] Fallback: Fetching remote manifest via temp clone: %s'
        ' (branch: %s, commit: %s)',
        manifest_url,
        target_branch,
        commit_id,
    )
    await _run_git_command(['init'], cwd=temp_dir)
    await _run_git_command(
        ['remote', 'add', remote_name, manifest_url], cwd=temp_dir
    )
    await _run_git_command(['fetch', remote_name, target_branch], cwd=temp_dir)
    if commit_id not in ('HEAD', 'FETCH_HEAD'):
      await _run_git_command(['fetch', remote_name, commit_id], cwd=temp_dir)

    show_commit = (
        'FETCH_HEAD' if commit_id in ('HEAD', 'FETCH_HEAD') else commit_id
    )
    success, output = await _run_git_command(
        ['show', f'{show_commit}:{file_name}'], cwd=temp_dir
    )
    if not success:
      logging.error(
          '[merge_agent] CRITICAL: Temp clone git show also failed for %s:%s.',
          show_commit,
          file_name,
      )
      return ''
    return output


async def _extract_project_revision_from_manifest(
    project_name: str,
    target_branch: str,
    commit_id: str,
    tool_context: ToolContext.ToolContext,
    file_name: str = 'default.xml',
) -> str:
  """Fetches manifest internally and finds the revision of a specific project.

  Args:
    project_name: The name of the project (e.g., 'platform/build').
    target_branch: The branch containing the manifest.
    commit_id: The specific commit-id of the manifest.
    tool_context: The tool context.
    file_name: The XML file to read (default: 'default.xml').

  Returns:
    A success message with the revision string, or an error message.
  """
  gerrit_url = tool_context.state.get('gerrit_url')
  manifest_project = tool_context.state.get('manifest_project')

  xml_content = await _fetch_remote_manifest(
      gerrit_url,
      target_branch,
      commit_id,
      file_name,
      manifest_project,
      tool_context=tool_context,
  )
  if not xml_content:
    return f'ERROR: Could not fetch {file_name} from {commit_id}.'

  try:
    root = ET.fromstring(xml_content)
    for project in root.findall('project'):
      if project.get('name') == project_name:
        revision = project.get('revision')
        if revision:
          return f'SUCCESS: Found revision for {project_name}: {revision}'
    return f'ERROR: Project {project_name} not found in manifest.'
  except (ET.ParseError, TypeError) as e:
    return f'ERROR: XML parsing failed. {str(e)}'


async def _ensure_remote_branches_exist(
    gerrit_url: str,
    project_names: List[str],
    source_branch: str,
    destination_branch: str,
    remote_name: str = 'origin',
) -> None:
  """Checks and creates missing destination branches for new projects.

  Args:
    gerrit_url: The target Gerrit URL.
    project_names: A list of project names to verify.
    source_branch: The branch name used to fetch history for root resolution.
    destination_branch: The target branch name that must exist on the remote.
    remote_name: The remote repository name.

  Returns:
    None.
  """
  for name in project_names:
    url = f'{gerrit_url}/{name}'
    # Check if branch already exists
    success, out = await _run_git_command(['ls-remote', '--heads', url])
    if success and f'refs/heads/{destination_branch}' in out:
      continue

    # Branch doesn't exist, need to create it from root commit
    with tempfile.TemporaryDirectory() as temp_git_dir:
      await _run_git_command(['init'], cwd=temp_git_dir)
      await _run_git_command(
          ['remote', 'add', remote_name, url], cwd=temp_git_dir
      )
      # Fetch source_branch to get history and find the root commit
      success, _ = await _run_git_command(
          ['fetch', remote_name, source_branch], cwd=temp_git_dir
      )
      if not success:
        continue

      success, out = await _run_git_command(
          ['rev-list', '--max-parents=0', 'FETCH_HEAD'], cwd=temp_git_dir
      )
      if not success or not out.strip():
        continue

      # If there are multiple root commits, just use the first one
      root_commit = out.strip().split()[0]
      refspec = f'{root_commit}:refs/heads/{destination_branch}'
      await _run_git_command(['push', remote_name, refspec], cwd=temp_git_dir)


async def _apply_initial_manifest_update(
    workspace_dir: str,
    file_name: str,
    source_commit_id: str,
    added_names: List[str],
    build_id: str,
    tool_context: ToolContext.ToolContext,
    source_file_name: str = 'default.xml',
) -> str:
  """Phase 3: Adds new projects to local manifest and PUSHES to Gerrit.

  Args:
    workspace_dir: The local directory for the workspace.
    file_name: Destination XML to update (e.g., 'sc-dev.xml').
    source_commit_id: The Source commit-id to extract project tags from.
    added_names: List of project names to add.
    build_id: Build ID for the commit message.
    tool_context: The tool context.
    source_file_name: Source XML file (default: 'default.xml').

  Returns:
    Success message with push output, or an error message.
  """
  gerrit_url = tool_context.state.get('gerrit_url')
  source_branch = tool_context.state.get('source_branch')
  destination_branch = tool_context.state.get('destination_branch')
  manifest_project = tool_context.state.get('manifest_project')
  remote_name = tool_context.state.get('upload_cl_remote', 'origin')

  manifest_dir = os.path.join(workspace_dir, '.repo', 'manifests')
  if not os.path.exists(manifest_dir):
    return f'ERROR: Manifest directory not found at {manifest_dir}'

  if added_names:
    await _ensure_remote_branches_exist(
        gerrit_url,
        added_names,
        source_branch,
        destination_branch,
        remote_name,
    )

  source_xml = await _fetch_remote_manifest(
      gerrit_url,
      source_branch,
      source_commit_id,
      source_file_name,
      manifest_project,
      tool_context=tool_context,
  )
  if not source_xml:
    return 'ERROR: Could not fetch Source XML content.'

  commit_msg = f'Add new projects up to {build_id} on {destination_branch}'

  try:
    t_root = ET.fromstring(source_xml)
    dest_path = os.path.join(manifest_dir, file_name)

    # Read the original manifest text to preserve comments and formatting.
    with open(dest_path, 'r', encoding='utf-8') as f:
      manifest_content = f.read()

    existing_names = set()
    try:
      dest_root = ET.fromstring(manifest_content)
      existing_names = {
          p.get('name') for p in dest_root.findall('project') if p.get('name')
      }
    except (ET.ParseError, TypeError) as e:
      logging.warning('[merge_agent] Failed to parse existing manifest: %s', e)

    added_set = set(added_names)
    source_projects = list(t_root.findall('project'))
    actually_added_count = 0

    for i, tp in enumerate(source_projects):
      name = tp.get('name')
      if name in added_set:
        if name in existing_names:
          logging.info(
              '[merge_agent] Project %s already exists in %s. Skipping'
              ' addition.',
              name,
              file_name,
          )
          continue

        actually_added_count += 1
        # Remove remote and revision attributes before generating XML string.
        tp.attrib.pop('remote', None)
        tp.attrib.pop('revision', None)
        proj_str = ET.tostring(tp, encoding='unicode').strip()
        replacement_str = f'    {proj_str}'

        # Search backwards for a sibling project anchor in the source manifest.
        anchor_found = False
        for j in range(i - 1, -1, -1):
          prev_name = source_projects[j].get('name')
          if prev_name:
            safe_prev_name = re.escape(prev_name)
            # Match project tag preserving multiline attributes and children.
            pattern = (
                r'(<project\b[^>]*?\bname=["\']'
                + safe_prev_name
                + r'["\'][^>]*?(?:/>|>.*?</project>))'
            )
            if re.search(pattern, manifest_content, flags=re.DOTALL):
              manifest_content = re.sub(
                  pattern,
                  lambda m, r=replacement_str: f'{m.group(1)}\n{r}',
                  manifest_content,
                  count=1,
                  flags=re.DOTALL,
              )
              anchor_found = True
              break

        # If no anchor was found (e.g. inserting as the first project).
        if not anchor_found:
          if re.search(r'(<manifest[^>]*>)', manifest_content):
            manifest_content = re.sub(
                r'(<manifest[^>]*>)',
                lambda m, r=replacement_str: f'{m.group(1)}\n{r}',
                manifest_content,
                count=1,
                flags=re.DOTALL,
            )
          else:
            # Fallback: insert above the closing </manifest> tag.
            manifest_content = re.sub(
                r'</manifest>\s*$',
                lambda m, r=replacement_str: f'{r}\n</manifest>',
                manifest_content,
                flags=re.MULTILINE,
            )

    if actually_added_count == 0:
      logging.info(
          'No new projects to add (all already exist in %s). Skipping'
          ' commit/push.',
          file_name,
      )
      return 'SUCCESS: No new projects attached (already exist in manifest).'

    with open(dest_path, 'w', encoding='utf-8') as f:
      f.write(manifest_content)

  except (ET.ParseError, OSError) as e:
    return f'ERROR: XML manipulation failed. {str(e)}'

  await _run_git_command(['add', file_name], cwd=manifest_dir)
  success, out = await _run_git_command(
      ['commit', '-m', commit_msg],
      cwd=manifest_dir,
  )
  if not success:
    return f'ERROR: Commit failed. {out}'

  refspec = (
      f'HEAD:refs/for/{destination_branch}%hashtag={MANIFEST_UPDATE_HASHTAG}'
      ',label=Code-Review+1,label=Verified+1,label=Presubmit-Ready+1'
  )

  success, out = await _run_git_command(
      ['push', remote_name, refspec], cwd=manifest_dir
  )
  if success:
    cl_match = re.search(r'/manifest/\+/(\d+)', out)
    if cl_match:
      cl_num = cl_match.group(1)
      tool_context.state['new_projects'] = [cl_num]
      logging.info(
          '[merge_agent] Directly saved new project manifest CL %s to state.',
          cl_num,
      )
    return f'SUCCESS: Initial manifest updated and pushed.\n{out}'
  return f'ERROR: Push failed.\n{out}'


async def _finalize_manifest_merge(
    workspace_dir: str,
    source_commit_id: str,
    build_id: str,
    tool_context: ToolContext.ToolContext,
    removed_projects: List[Dict[str, Any]] | None = None,
) -> str:
  """Phase 4: Finalizes manifest by applying rules and COMMITTING only.

  Follows rules: Merge commit message, Delete Removed projects, 
  Copy Source manifest, and Update Build ID file. No push performed.

  Args:
    workspace_dir: The local directory for the workspace.
    source_commit_id: The Source commit-id to copy the XML from.
    build_id: Current Build ID to write into {source_branch}_build_id file.
    tool_context: The tool context.
    removed_projects: List of project dicts to delete from manifest and disk.

  Returns:
    Success message with commit hash, or an error message.
  """
  gerrit_url = tool_context.state.get('gerrit_url')
  source_branch = tool_context.state.get('source_branch')
  manifest_project = tool_context.state.get('manifest_project')
  source_file_name = 'default.xml'

  manifest_dir = os.path.join(workspace_dir, '.repo', 'manifests')
  if not os.path.exists(manifest_dir):
    return f'ERROR: Manifest directory not found at {manifest_dir}'

  source_xml = await _fetch_remote_manifest(
      gerrit_url,
      source_branch,
      source_commit_id,
      source_file_name,
      manifest_project,
      tool_context=tool_context,
  )
  if not source_xml:
    return 'ERROR: Could not fetch Source XML content.'

  commit_msg = f'Merge {build_id}'

  try:
    # Rule 3: Copy Source manifest to {source_branch}.xml
    source_branch_filename = f'{source_branch}.xml'
    source_branch_path = os.path.join(manifest_dir, source_branch_filename)
    with open(source_branch_path, 'w', encoding='utf-8') as f:
      f.write(source_xml)

    # Rule 2: Delete unnecessary projects from existing default.xml
    # Using bulletproof regex to preserve comments and raw formatting.
    file_name = 'default.xml'
    dest_path = os.path.join(manifest_dir, file_name)

    with open(dest_path, 'r', encoding='utf-8') as f:
      manifest_content = f.read()

    if removed_projects:
      for p_info in removed_projects:
        name = p_info.get('name')
        if not name:
          continue
        safe_name = re.sub(r'([.*+?^$()[\]{}|\\])', r'\\\1', name)
        pattern = _PROJECT_REMOVE_PATTERN_TEMPLATE.format(name=safe_name)
        manifest_content = re.sub(
            pattern, '', manifest_content, flags=re.MULTILINE | re.DOTALL
        )

        # Remove physical project directory from workspace disk
        path = p_info.get('path', name)
        proj_dir = os.path.join(workspace_dir, path)  # pyrefly: ignore[no-matching-overload]
        if os.path.exists(proj_dir) and proj_dir != workspace_dir:
          try:
            shutil.rmtree(proj_dir)
            logging.info(
                '[merge_agent] Removed obsolete project directory: %s', proj_dir
            )
          except (IOError, OSError) as rm_e:
            logging.warning(
                '[merge_agent] Failed to remove obsolete project directory %s:'
                ' %s',
                proj_dir,
                rm_e,
            )

    with open(dest_path, 'w', encoding='utf-8') as f:
      f.write(manifest_content)

    # Rule 4: Update the explicit build_id file
    build_id_filename = f'{source_branch}_build_id'
    build_id_path = os.path.join(manifest_dir, build_id_filename)
    with open(build_id_path, 'w', encoding='utf-8') as f:
      f.write(build_id.strip())

    # Create/Update latest.xml symlink pointing to {source_branch}.xml
    latest_link_path = os.path.join(manifest_dir, 'latest.xml')
    if os.path.exists(latest_link_path) or os.path.islink(latest_link_path):
      os.unlink(latest_link_path)
    os.symlink(source_branch_filename, latest_link_path)

  except OSError as e:
    return f'ERROR: File manipulation failed. {str(e)}'
  await _run_git_command(
      [
          'add',
          file_name,
          source_branch_filename,
          build_id_filename,
          'latest.xml',
      ],
      cwd=manifest_dir,
  )

  # Rule 1: Commit message is exactly Merge {build_id}
  success, out = await _run_git_command(
      ['commit', '-m', commit_msg],
      cwd=manifest_dir,
  )
  if success:
    return f'SUCCESS: Manifest finalized locally (Committed).\n{out}'
  return f'ERROR: Commit failed.\n{out}'


async def _execute_merge(
    project_dir: str,
    target_revision: str,
    build_id: str,
    topic_name: str,
    tool_context: ToolContext.ToolContext,
) -> str:
  """Executes a git merge using specific strategies (Fast/Synchronous).

  Args:
    project_dir: The local path to the project repository.
    target_revision: The Source revision string to merge FROM.
    build_id: The Build ID to be included in the commit message.
    topic_name: The unique dynamic topic name for the merge branch.
    tool_context: The tool context.

  Returns:
    A status code: 'SUCCESS', 'CONFLICT_RECORDED', or 'ERROR' with logs.
  """
  skip_automerger = tool_context.state.get('skip_automerger', False)
  skip_if_no_diff = tool_context.state.get('skip_if_no_diff', False)
  disable_hook_name = tool_context.state.get('disable_hook_name')

  if disable_hook_name:
    await _run_git_command(
        ['config', '--local', disable_hook_name, 'false'],
        cwd=project_dir,
    )

  anc_args = ['merge-base', '--is-ancestor', target_revision, 'HEAD']
  success, _ = await _run_git_command(anc_args, cwd=project_dir)
  if success:
    return 'SUCCESS: Skipped (Up-to-date).'

  if skip_if_no_diff:
    diff_args = [
        'diff', '--no-patch', '--exit-code', 'HEAD', target_revision
    ]
    success, _ = await _run_git_command(diff_args, cwd=project_dir)
    if success:
      return 'SUCCESS: Skipped (No diff).'

  await _run_repo_command(['abandon', topic_name, '.'], cwd=project_dir)
  await _run_repo_command(['start', topic_name, '.'], cwd=project_dir)

  success_head_before, head_before = await _run_git_command(
      ['rev-parse', 'HEAD'], cwd=project_dir
  )

  commit_msg = f'Merge {build_id}'
  if skip_automerger:
    commit_msg = f'[RESTRICT AUTOMERGE] {commit_msg}'

  allow_fast_forward = tool_context.state.get('allow_fast_forward', False)
  merge_strategy = tool_context.state.get('merge_strategy')

  is_ancestor_args = ['merge-base', '--is-ancestor', 'HEAD', target_revision]
  is_linear_history, _ = await _run_git_command(
      is_ancestor_args, cwd=project_dir
  )

  if merge_strategy == 'theirs' and not is_linear_history:
    success_rev, cur_head = await _run_git_command(
        ['rev-parse', 'HEAD'], cwd=project_dir
    )
    cur_head = cur_head.strip() if success_rev else 'HEAD'
    await _run_git_command(
        ['reset', '--hard', target_revision], cwd=project_dir
    )
    merge_args = [
        'merge',
        '-s',
        'ours',
        '-m',
        commit_msg,
        '-m',
        '',
        cur_head,
    ]
  else:
    merge_args = ['-c', 'merge.conflictstyle=diff3', 'merge']
    if not allow_fast_forward:
      merge_args.append('--no-ff')

    if merge_strategy in ('ours', 'theirs'):
      merge_args.extend(['-X', merge_strategy])
    elif merge_strategy:
      merge_args.extend(['-s', merge_strategy])

    merge_args.extend(['-m', commit_msg, '-m', '', target_revision])

  success, out = await _run_git_command(merge_args, cwd=project_dir)

  if success:
    success_head_after, head_after = await _run_git_command(
        ['rev-parse', 'HEAD'], cwd=project_dir
    )
    if (
        (
            success_head_before
            and success_head_after
            and head_before.strip() == head_after.strip()
        )
        or 'already up to date' in out.lower()
        or 'already up-to-date' in out.lower()
    ):
      return f'SUCCESS: Skipped (Already up to date).\nOutput: {out}'
    return f'SUCCESS: Merged successfully.\nOutput: {out}'

  commit_args = ['commit', '--all', '--message', commit_msg]
  _, c_out = await _run_git_command(commit_args, cwd=project_dir)
  return (
      'CONFLICT_RECORDED: Merge failed, conflicts committed.\n'
      f'Merge Output: {out}\nCommit Output: {c_out}'
  )


async def _resolve_version_to_commit(
    version_string: str,
    tool_context: ToolContext.ToolContext,
) -> str:
  """Resolves a version string to a commit hash from the manifest repo.

  Args:
    version_string: The version or build ID to search for in logs.
    tool_context: The tool context.

  Returns:
    A success message with the commit hash, or an error message.
  """
  gerrit_url = tool_context.state.get('gerrit_url')
  source_branch = tool_context.state.get('source_branch')
  manifest_project = tool_context.state.get('manifest_project')

  manifest_url = f'{gerrit_url}/{manifest_project}'

  with tempfile.TemporaryDirectory() as temp_dir:
    logging.info(
        '[merge_agent] Resolving version %s: Cloning manifest repo %s (branch:'
        ' %s)',
        version_string,
        manifest_url,
        source_branch,
    )
    clone_args = [
        'clone',
        '--no-checkout',
        '--single-branch',
        '--branch',
        source_branch,
        manifest_url,
        '.',
    ]
    success, out = await _run_git_command(clone_args, cwd=temp_dir)
    if not success:
      return f'ERROR: Failed to clone manifest repository. Output: {out}'

    log_args = [
        'log',
        '--all',
        f'--grep={re.escape(version_string)}',
        '--format=%H %s',
    ]
    success, output = await _run_git_command(log_args, cwd=temp_dir)
    if success and output:
      for line in output.splitlines():
        parts = line.strip().split(maxsplit=1)
        if not parts:
          continue
        commit_hash = parts[0]
        commit_msg = parts[1] if len(parts) > 1 else ''
        # Verifies exact word boundaries to reject suffix matches like .W1
        if re.search(
            r'\b' + re.escape(version_string) + r'(?![.a-zA-Z0-9_])', commit_msg
        ):
          return f'SUCCESS: Commit Hash found: {commit_hash}'

      return (
          'ERROR: Could not find exact commit match for version'
          f" '{version_string}'. Found partial matches but rejected suffix"
          f' variations (e.g. .W1).\nOutput: {output}'
      )

    return (
        f"ERROR: Could not find commit for version '{version_string}'.\n"
        f'Output: {output}'
    )


async def _get_commit_message(
    commit_id: str,
    tool_context: ToolContext.ToolContext,
) -> str:
  """Retrieves the commit message for a specific commit in manifest repo.

  Args:
    commit_id: The specific commit-id to inspect.
    tool_context: The tool context.

  Returns:
    The one-line commit message or an error message.
  """
  gerrit_url = tool_context.state.get('gerrit_url')
  source_branch = tool_context.state.get('source_branch')
  manifest_project = tool_context.state.get('manifest_project')
  remote_name = tool_context.state.get('upload_cl_remote', 'origin')

  manifest_url = f'{gerrit_url}/{manifest_project}'
  with tempfile.TemporaryDirectory() as temp_dir:
    await _run_git_command(['init'], cwd=temp_dir)
    await _run_git_command(
        ['remote', 'add', remote_name, manifest_url], cwd=temp_dir
    )
    success, out = await _run_git_command(
        ['fetch', remote_name, source_branch], cwd=temp_dir
    )
    if not success:
      return f'ERROR: Fetch failed.\n{out}'

    success, output = await _run_git_command(
        ['show', '--pretty=oneline', '--no-patch', commit_id],
        cwd=temp_dir,
    )
    if success:
      return f'SUCCESS: {output}'
    return f'ERROR: Failed to get message for commit {commit_id}.'


async def _extract_build_id_from_source(
    target_revision: str,
    tool_context: ToolContext.ToolContext,
) -> str:
  """Extracts BUILD_ID from remote platform/build at a specific commit.

  Args:
    target_revision: Specific commit-id or revision of platform/build.
    tool_context: The tool context.

  Returns:
    A success message with the extracted BUILD_ID, or an error message.
  """
  gerrit_url = tool_context.state.get('gerrit_url')
  source_branch = tool_context.state.get('source_branch')
  remote_name = tool_context.state.get('upload_cl_remote', 'origin')

  build_url = f'{gerrit_url}/platform/build'

  with tempfile.TemporaryDirectory() as temp_dir:
    await _run_git_command(['init'], cwd=temp_dir)
    await _run_git_command(
        ['remote', 'add', remote_name, build_url], cwd=temp_dir
    )

    success, out = await _run_git_command(
        ['fetch', remote_name, source_branch], cwd=temp_dir
    )
    if not success:
      return f'ERROR: Failed to fetch {source_branch}.\nOutput: {out}'

    success, out = await _run_git_command(
        ['checkout', target_revision], cwd=temp_dir
    )
    if not success:
      return f'ERROR: Failed to checkout {target_revision}.\nOutput: {out}'

    build_id_file = os.path.join(temp_dir, 'core', 'build_id.mk')
    if not os.path.exists(build_id_file):
      return f'ERROR: core/build_id.mk not found in {build_url}'

    try:
      with open(build_id_file, 'r', encoding='utf-8') as f:
        for line in f:
          if 'BUILD_ID=' in line:
            build_id = line.split('BUILD_ID=')[1].strip()
            return f'SUCCESS: Extracted BUILD_ID: {build_id}'
      return 'ERROR: BUILD_ID= not found in file'
    except OSError as e:
      return f'ERROR: Failed to read file. OS error: {str(e)}'


async def _push_to_gerrit(
    project_dir: str,
    topic_name: str,
    tool_context: ToolContext.ToolContext,
    is_conflicted: bool = False,
    is_snapped: bool = False,
    label_reviewed: bool = False,
    is_manifest: bool = False,
) -> str:
  """Builds the complex Gerrit refspec and pushes the changes to the host.

  Args:
    project_dir: Local path to the project git repository.
    topic_name: The Gerrit topic name for tracking the change.
    tool_context: The tool context.
    is_conflicted: If True, adds conflict and unresolved hashtags to the push.
    is_snapped: If True, adds the snap hashtag to the push.
    label_reviewed: If True, adds Code-Review+1 and Verified+1 labels.
    is_manifest: If True, adds dori_manifest hashtag to the push.

  Returns:
    A status string starting with 'SUCCESS:' or 'ERROR:'.
  """
  destination_branch = tool_context.state.get('destination_branch')
  remote_name = tool_context.state.get('upload_cl_remote', 'origin')

  refspec = f'HEAD:refs/for/{destination_branch}%topic={topic_name}'
  if is_conflicted:
    refspec += ',hashtag=conflicts,hashtag=unresolved'
  if is_snapped:
    refspec += ',hashtag=snap'
  if label_reviewed and not is_conflicted:
    refspec += ',label=Code-Review+1,label=Verified+1'
  if is_manifest:
    refspec += f',hashtag={MANIFEST_MERGE_HASHTAG}'

  if destination_branch:
    remote_ref = f'{remote_name}/{destination_branch}'
    has_revs, count_str = await _run_git_command(
        ['rev-list', '--count', f'{remote_ref}..HEAD'], cwd=project_dir
    )
    if has_revs and count_str.strip() == '0':
      return f'SUCCESS: Skipped (0 new commits relative to {remote_ref}).'

  last_output = ''
  for attempt in range(MAX_PUSH_RETRIES):
    success, output = await _run_git_command(
        ['push', remote_name, refspec], cwd=project_dir
    )
    if success:
      return f'SUCCESS: Pushed to Gerrit.\nOutput: {output}'

    if 'no new changes' in output.lower():
      return f'SUCCESS: Skipped (no new changes).\nOutput: {output}'

    last_output = output
    if attempt < MAX_PUSH_RETRIES - 1:
      # Exponential backoff: 2s, 4s, 8s, 16s
      wait_time = 2 ** (attempt + 1)
      await asyncio.sleep(wait_time)

  return (
      f'ERROR: Push failed after {MAX_PUSH_RETRIES} attempts.\nLast Output:'
      f' {last_output}'
  )


async def _run_unshallow(project_dir: str) -> str:
  """Runs git fetch --unshallow and waits for it to finish.

  Args:
    project_dir: Local path to the project git repository.

  Returns:
    A success message, or an error message.
  """
  cmd = 'git fetch --unshallow'
  alt_file = os.path.join(project_dir, '.git', 'objects', 'info', 'alternates')
  if os.path.exists(alt_file):
    try:
      with open(alt_file, 'r', encoding='utf-8') as f:
        alt_content = f.read().strip()
        if alt_content:
          alt_base = alt_content.split(':')[0]
          m_path = os.path.abspath(os.path.join(alt_base, '..'))
          cmd = f'git fetch --unshallow "{m_path}" || git fetch --unshallow'
    except OSError:
      pass

  try:
    proc = await asyncio.create_subprocess_exec(
        '/bin/bash',
        '-c',
        cmd,
        cwd=project_dir,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    stdout, _ = await proc.communicate()
    output = stdout.decode('utf-8', errors='replace').strip()
    if proc.returncode == 0:
      return f'SUCCESS: Unshallow completed.\n{output}'
    return f'ERROR: Unshallow failed.\n{output}'
  except OSError as e:
    return f'ERROR: Failed to run unshallow: {str(e)}'


async def _get_manifest_project_diff_data(
    source_commit_id: str,
    tool_context: ToolContext.ToolContext,
) -> Dict[str, List[Dict[str, Any]]]:
  """Analyzes manifest changes and returns raw structured data.

  Args:
    source_commit_id: The resolved commit ID of the source.
    tool_context: The tool context.

  Returns:
    A dictionary containing 'added', 'changed', and 'removed' project lists.
  """
  gerrit_url = tool_context.state.get('gerrit_url')
  source_branch = tool_context.state.get('source_branch')
  destination_branch = tool_context.state.get('destination_branch')
  manifest_project = tool_context.state.get('manifest_project')
  remote_name = tool_context.state.get('upload_cl_remote', 'origin')

  file_name = 'default.xml'
  dest_xml = None

  source_xml = await _fetch_remote_manifest(
      gerrit_url,
      source_branch,
      source_commit_id,
      file_name,
      manifest_project,
      tool_context=tool_context,
  )

  logging.info(
      '[merge_agent] Initiating baseline resolution for %s...',
      destination_branch,
  )
  old_build_id = ''
  # 1. Try latest.xml from remote destination branch first
  try:
    latest_content = await _fetch_remote_manifest(
        gerrit_url,
        destination_branch,
        'HEAD',
        'latest.xml',
        manifest_project,
        tool_context=tool_context,
    )
    if latest_content:
      target_file = latest_content.strip()
      if target_file.endswith('.xml') and target_file != 'latest.xml':
        logging.info(
            '[merge_agent] latest.xml points to %s. Fetching it...',
            target_file,
        )
        dest_xml = await _fetch_remote_manifest(
            gerrit_url,
            destination_branch,
            'HEAD',
            target_file,
            manifest_project,
            tool_context=tool_context,
        )
      elif latest_content.strip().startswith('<manifest'):
        dest_xml = latest_content
  except Exception as e:  # pylint: disable=broad-except
    logging.warning(
        '[merge_agent] Failed to resolve latest.xml baseline: %s', e
    )

  # 2. Fallback to original build ID logic if latest.xml is missing
  # 2.1. Prioritize local manifest cache for {source_branch}_build_id file
  root_dir = (
      tool_context.state.get('root_dir', '/workspace')
      if tool_context
      else '/workspace'
  )
  cached_b_id_path = os.path.join(
      root_dir, '.repo', 'manifests', f'{source_branch}_build_id'
  )
  if not dest_xml and os.path.exists(cached_b_id_path):
    try:
      with open(cached_b_id_path, 'r', encoding='utf-8') as f:
        old_build_id = f.read().strip()
      logging.info(
          '[merge_agent] Fast Fallback: Read old build ID %s from cached %s.',
          old_build_id,
          cached_b_id_path,
      )
    except OSError as e:
      logging.warning(
          '[merge_agent] Failed to read cached build ID file: %s', e
      )

  # 2.2. Fallback to remote platform/build deep fetch if local cache misses
  if not dest_xml and not old_build_id:
    with tempfile.TemporaryDirectory() as temp_dir:
      build_url = f'{gerrit_url}/platform/build'
      logging.info(
          '[merge_agent] Deep Fallback: Fetching platform/build from %s'
          ' (branch: %s)',
          build_url,
          destination_branch,
      )
      await _run_git_command(['init'], cwd=temp_dir)
      await _run_git_command(
          ['remote', 'add', remote_name, build_url], cwd=temp_dir
      )
      success, _ = await _run_git_command(
          ['fetch', remote_name, destination_branch], cwd=temp_dir
      )
      if success:
        await _run_git_command(['checkout', 'FETCH_HEAD'], cwd=temp_dir)
        build_id_file = os.path.join(temp_dir, 'core', 'build_id.mk')
        if os.path.exists(build_id_file):
          with open(build_id_file, 'r', encoding='utf-8') as f:
            for line in f:
              if 'BUILD_ID=' in line:
                old_build_id = line.split('BUILD_ID=')[1].strip()
                break
          if old_build_id:
            logging.info(
                '[merge_agent] Deep Fallback: Extracted old build ID %s.',
                old_build_id,
            )

  # 3. Resolve old_build_id to commit and fetch dest_xml baseline
  if not dest_xml and old_build_id:
    res = await _resolve_version_to_commit(old_build_id, tool_context)
    if 'SUCCESS:' in res:
      old_commit_id = res.replace(
          'SUCCESS: Commit Hash found: ', ''
      ).strip()
      logging.info(
          '[merge_agent] Resolved old commit ID %s. Fetching baseline XML...',
          old_commit_id,
      )
      dest_xml = await _fetch_remote_manifest(
          gerrit_url,
          source_branch,
          old_commit_id,
          file_name,
          manifest_project,
          tool_context=tool_context,
      )

  if not source_xml or not dest_xml:
    raise ValueError(
        'ERROR: Could not resolve baseline manifest for the current branch'
        ' context.\n'
        '       The old build ID found in `build_id.mk` is not reachable from'
        ' the source branch.\n\n'
        '💡 ACTION REQUIRED:\n'
        f'   Please manually upload or provide the `{source_branch}_build_id`'
        f' (or `{source_branch}.xml`)\n'
        '   to the remote branch first to establish a valid baseline for diff'
        ' comparison.'
    )

  t_tree = ET.fromstring(source_xml)
  c_tree = ET.fromstring(dest_xml)

  t_projs = {p.get('name'): p for p in t_tree.findall('project')}
  c_projs = {p.get('name'): p for p in c_tree.findall('project')}

  result = {'added': [], 'changed': [], 'removed': []}

  for name, tp in t_projs.items():
    if not _is_relevant_project(tp):
      continue
    cp = c_projs.get(name)
    path = tp.get('path', name)
    rev = tp.get('revision')
    if path is None:
      path = name

    if cp is None:
      result['added'].append({'name': name, 'path': path, 'revision': rev})
    elif rev != cp.get('revision'):
      if not _is_sha1(rev):
        continue
      result['changed'].append({'name': name, 'path': path, 'revision': rev})

  for name, cp in c_projs.items():
    if not _is_relevant_project(cp):
      continue
    if name not in t_projs:
      path = cp.get('path', name)
      if path is None:
        path = name
      result['removed'].append({'name': name, 'path': path})

  return result


async def _resolve_target_versions(
    version_string: str,
    tool_context: ToolContext.ToolContext,
    log: Callable[[str], None],
) -> Tuple[bool, str, str, str, str]:
  """Resolves the target version to a commit hash and extracts Build ID.

  Supports comma-separated tuples in the format '{BUILD_ID},{COMMIT_SHA}'.
  When this format is detected, the build ID and commit SHA are extracted
  directly, and the session state version_string is normalized to the
  build ID. Otherwise, it falls back to commit message search or manifest
  repository inspection.

  Args:
    version_string: The version string, commit SHA, or comma-separated
      tuple '{BUILD_ID},{COMMIT_SHA}' to resolve.
    tool_context: The tool context containing repository configuration.
    log: A callable function to log progress messages.

  Returns:
    A tuple of (success_boolean, commit_id, build_id, topic_name,
                workspace_dir).
  """
  log('Starting Phase 1: Target Identification and Version Retrieval')
  build_id = ''
  if ',' in version_string:
    parts = [x.strip() for x in version_string.split(',', 1)]
    build_id = parts[0]
    commit_id = parts[1]
    tool_context.state['version_string'] = build_id
    log(
        'Parsed tuple from version_string:'
        f' build={build_id}, commit={commit_id}'
    )
  else:
    valid_hex = all(c in '0123456789abcdefABCDEF' for c in version_string)
    if len(version_string) == 40 and valid_hex:
      commit_id = version_string
    else:
      res = await _resolve_version_to_commit(version_string, tool_context)
      if 'ERROR:' in res:
        log(res)
        return False, '', '', '', ''
      commit_id = res.replace('SUCCESS: Commit Hash found: ', '').strip()
      # Directly bind to exact user requested version
      build_id = version_string

  log(f'Resolved Commit ID: {commit_id}')

  if not build_id:
    msg_res = await _get_commit_message(commit_id, tool_context)
    if 'SUCCESS:' in msg_res:
      msg = msg_res.replace('SUCCESS:', '').strip()
      words = msg.split()
      if words:
        build_id = words[-1]

  if not build_id or len(build_id) < 5:
    source_branch = tool_context.state.get('source_branch')
    rev_res = await _extract_project_revision_from_manifest(
        'platform/build',
        source_branch,
        commit_id,
        tool_context,
    )
    if 'SUCCESS:' in rev_res:
      rev = rev_res.split()[-1]
      bid_res = await _extract_build_id_from_source(rev, tool_context)
      if 'SUCCESS:' in bid_res:
        build_id = bid_res.replace('SUCCESS: Extracted BUILD_ID:', '').strip()

  if not build_id:
    build_id = f'MERGE_{commit_id[:8]}'
  log(f'Resolved Build ID: {build_id}')

  pt_timezone = zoneinfo.ZoneInfo('America/Los_Angeles')
  now = datetime.datetime.now(pt_timezone)
  date_str = now.strftime('%Y%m%d_%H%M%S')
  topic_name = f'{build_id}_{date_str}'
  root_dir = tool_context.state.get('root_dir')
  if root_dir:
    workspace_dir = root_dir
  else:
    workspace_dir = os.path.join('/workspace', topic_name)
  log(f'Generated Topic: {topic_name}, Workspace: {workspace_dir}')

  return True, commit_id, build_id, topic_name, workspace_dir


async def _prepare_workspace_and_manifest(
    commit_id: str,
    build_id: str,
    workspace_dir: str,
    tool_context: ToolContext.ToolContext,
    log: Callable[[str], None],
) -> Tuple[bool, List[Dict[str, str]]]:
  """Initializes workspace, calculates diff, and finalizes manifest.

  Args:
    commit_id: The resolved commit ID of the source.
    build_id: The identified build ID.
    workspace_dir: The directory for the workspace.
    tool_context: The tool context.
    log: A callable to log messages.

  Returns:
    A tuple of (success_boolean, projects_to_process).
  """
  try:
    diff_data = await _get_manifest_project_diff_data(commit_id, tool_context)
  except (ValueError, ET.ParseError, TypeError) as e:
    log(f'ERROR: Failed to get diff data: {e}')
    return False, []

  added_names = [p['name'] for p in diff_data['added']]
  removed_names = [p['name'] for p in diff_data['removed']]
  changed_projects = diff_data['changed']

  summary = (
      f'Diff Summary: {len(added_names)} added, '
      f'{len(changed_projects)} changed, {len(removed_names)} removed.'
  )
  log(summary)

  log('Starting Phase 2: Workspace Initialization')
  init_res = await repo.run_repo_init(
      workspace_dir,
      'default.xml',
      tool_context,
  )
  if 'ERROR:' in init_res:
    log(init_res)
    return False, []

  log('Starting Phase 3: Manifest Update (Initial)')
  dest_xml_file = 'default.xml'
  if added_names:
    push_res = await _apply_initial_manifest_update(
        workspace_dir,
        dest_xml_file,
        commit_id,
        added_names,
        build_id,
        tool_context,
    )
    if 'ERROR:' in push_res:
      log(push_res)
      return False, []

    log(f'Synchronizing and unshallowing {len(added_names)} new projects...')
    for name in added_names:
      sync_proj_args = [
          'sync',
          '-j1',
          '--detach',
          '--force-sync',
          '--no-clone-bundle',
          name,
      ]
      success_sync, out_sync = await _run_repo_command(
          sync_proj_args, cwd=workspace_dir
      )
      if not success_sync:
        log(f'Warning: repo sync failed for new project {name}: {out_sync}')

      p_path = name
      for p_info in diff_data['added']:
        if p_info['name'] == name:
          p_path = p_info.get('path', name)
          break

      new_proj_dir = os.path.join(workspace_dir, p_path)
      if os.path.exists(new_proj_dir):
        unshallow_res = await _run_unshallow(new_proj_dir)
        if 'ERROR:' in unshallow_res:
          err_msg = unshallow_res.splitlines()[0]
          log(f'Warning: unshallow failed for new project {name}: {err_msg}')
      else:
        log(
            f'Warning: New project directory {new_proj_dir} not found'
            ' after sync.'
        )

  log('Starting Phase 4: Finalize Manifest')
  final_res = await _finalize_manifest_merge(
      workspace_dir,
      commit_id,
      build_id,
      tool_context,
      diff_data['removed'],
  )
  if 'ERROR:' in final_res:
    log(final_res)
    return False, []

  return True, diff_data['added'] + diff_data['changed']


async def _sync_and_merge(
    workspace_dir: str,
    commit_id: str,
    build_id: str,
    topic_name: str,
    projects_to_process: List[Dict[str, str]],
    tool_context: ToolContext.ToolContext,
    log: Callable[[str], None],
    progress_callback: Callable[[], None] | None = None,
) -> Tuple[bool, List[str]]:
  """Handles Repo Sync, Unshallow, and Merging concurrently.

  Args:
    workspace_dir: The workspace directory.
    commit_id: The resolved commit ID.
    build_id: The build ID.
    topic_name: The topic name for Gerrit.
    projects_to_process: List of project dicts with 'name', 'path', 'revision'.
    tool_context: The tool context.
    log: A callable to log messages.
    progress_callback: A callable to update progress count.

  Returns:
    A tuple of (success_boolean, merges_attempted_list).
  """
  log('Starting Phase 5: Workspace Sync')
  if tool_context.state.get('skip_sync'):
    log('SUCCESS: Repo sync skipped as requested by tool_context.state.')
  else:
    sync_res = await repo.run_repo_sync(workspace_dir)
    if 'ERROR:' in sync_res:
      log(sync_res)
      return False, []

  log('Starting Phase 6: Iterative Project Merging (Concurrent)')
  merges_attempted = []
  semaphore = asyncio.Semaphore(MAX_CONCURRENT_MERGES)

  async def _process_project(p: Dict[str, str]) -> str:
    path = p['path']
    rev = p.get('revision', commit_id)
    proj_dir = os.path.join(workspace_dir, path)
    remote_name = tool_context.state.get('upload_cl_remote', 'origin')
    if not os.path.exists(proj_dir):
      return ''

    async with semaphore:
      if tool_context.state.get('skip_sync'):
        log(f'SUCCESS: Unshallow skipped for {p["name"]}.')
      else:
        unshallow_res = await _run_unshallow(proj_dir)
        if 'ERROR:' in unshallow_res:
          err_msg = unshallow_res.splitlines()[0]
          log(f'Warning: unshallow failed for {p["name"]}: {err_msg}')

      # Fetch the specific revision from origin to ensure it exists locally
      fetch_args = ['fetch', remote_name, rev]
      fetch_success, fetch_out = await _run_git_command(
          fetch_args,
          cwd=proj_dir,
      )
      if not fetch_success:
        err_out = fetch_out.splitlines()[0] if fetch_out else ''
        log(f'Warning: fetch {rev} failed for {p["name"]}. Output: {err_out}')

      merge_res = await _execute_merge(
          proj_dir,
          rev,
          build_id,
          topic_name,
          tool_context,
      )
      log(f'Project {p["name"]} merge result: {merge_res.splitlines()[0]}')
      if progress_callback:
        progress_callback()
      if 'CONFLICT_RECORDED:' in merge_res:
        tool_context.state.setdefault('conflicted_project_paths', []).append(
            proj_dir
        )
        return proj_dir
      elif 'SUCCESS: Merged successfully' in merge_res:
        return proj_dir
      elif 'SUCCESS: Skipped' in merge_res:
        return ''
    return ''

  tasks = [_process_project(p) for p in projects_to_process]
  results = await asyncio.gather(*tasks)

  for res in results:
    if res:
      merges_attempted.append(res)

  return True, merges_attempted


async def _push_changes(
    workspace_dir: str,
    topic_name: str,
    merges_attempted: List[str],
    tool_context: ToolContext.ToolContext,
    log: Callable[[str], None],
) -> bool:
  """Handles pushing manifest and merged projects to Gerrit concurrently.

  Args:
    workspace_dir: The workspace directory.
    topic_name: The topic name for Gerrit.
    merges_attempted: List of project directories that were merged.
    tool_context: The tool context.
    log: A callable to log messages.

  Returns:
    True if all pushes succeeded, False if any push failed.
  """
  log('Starting Phase 7: Final Push')
  conflicted_paths = tool_context.state.get('conflicted_project_paths', [])
  log(f'Found {len(conflicted_paths)} conflicted projects: {conflicted_paths}')

  failed_pushes = []

  manifest_dir = os.path.join(workspace_dir, '.repo', 'manifests')
  push_manifest_res = await _push_to_gerrit(
      manifest_dir,
      topic_name,
      tool_context,
      is_manifest=True,
  )
  log(f'Manifest Push: {push_manifest_res.splitlines()[0]}')
  if push_manifest_res.startswith('ERROR:'):
    failed_pushes.append(('manifest', push_manifest_res.splitlines()[0]))

  log(f'Pushing {len(merges_attempted)} projects concurrently...')
  semaphore = asyncio.Semaphore(MAX_CONCURRENT_MERGES)

  async def _push_project(m_dir: str) -> None:
    async with semaphore:
      is_conf = m_dir in conflicted_paths
      push_proj_res = await _push_to_gerrit(
          m_dir, topic_name, tool_context, is_conflicted=is_conf
      )
      log(f'Project Push {m_dir}: {push_proj_res.splitlines()[0]}')
      if push_proj_res.startswith('ERROR:'):
        failed_pushes.append((m_dir, push_proj_res.splitlines()[0]))

  tasks = [_push_project(m_dir) for m_dir in merges_attempted]
  await asyncio.gather(*tasks)

  if failed_pushes:
    log(f'ERROR: {len(failed_pushes)} pushes failed: {failed_pushes}')
    return False

  return True


async def _platform_update_worker(
    task_id: str,
    tool_context: ToolContext.ToolContext,
) -> None:
  """Background worker for platform update."""
  task_info = _platform_update_tasks[task_id]
  output_logs = task_info['logs']
  version_string = tool_context.state.get('version_string', '')

  def log(msg: str):
    output_logs.append(msg)
    logging.info('[merge_agent] %s', msg)

  def update_progress():
    task_info['merges_completed'] += 1
    comp = task_info['merges_completed']
    tot = task_info['merges_total']
    logging.info('[merge_agent] Progress: %d / %d projects merged', comp, tot)

  try:
    task_info['phase'] = 'Resolving Target Versions'
    res_ver = await _resolve_target_versions(version_string, tool_context, log)
    success, commit_id, build_id, topic_name, workspace_dir = res_ver
    if not success:
      task_info['status'] = 'FAILURE'
      return

    task_info['topic_name'] = topic_name
    tool_context.state['topic'] = topic_name

    task_info['phase'] = 'Preparing Workspace and Manifest'
    res_man = await _prepare_workspace_and_manifest(
        commit_id, build_id, workspace_dir, tool_context, log
    )
    success, projects_to_process = res_man
    if not success:
      task_info['status'] = 'FAILURE'
      return

    # Sync the new projects list to task_info so that the status monitoring
    # loop can propagate it back to the orchestrator thread.
    task_info['new_projects'] = tool_context.state.get('new_projects', [])

    task_info['merges_total'] = len(projects_to_process)
    task_info['phase'] = 'Syncing and Merging Projects'
    success, merges_attempted = await _sync_and_merge(
        workspace_dir,
        commit_id,
        build_id,
        topic_name,
        projects_to_process,
        tool_context,
        log,
        progress_callback=update_progress,
    )
    task_info['conflicted_project_paths'] = tool_context.state.get(
        'conflicted_project_paths', []
    )
    if not success:
      task_info['status'] = 'FAILURE'
      return

    task_info['phase'] = 'Pushing Changes'
    push_success = await _push_changes(
        workspace_dir, topic_name, merges_attempted, tool_context, log
    )
    if not push_success:
      log('Workflow failed: One or more project pushes failed.')
      task_info['status'] = 'FAILURE'
      return

    log('Workflow completed successfully.')
    task_info['status'] = 'SUCCESS'
    task_info['phase'] = 'Completed'

  except Exception as e:  # pylint: disable=broad-except
    log(f'CRITICAL ERROR in background worker: {str(e)}')
    task_info['status'] = 'FAILURE'


async def start_platform_update(
    tool_context: ToolContext.ToolContext,
) -> str:
  """Starts the complete manifest merge in the background.

  Args:
    tool_context: The tool context containing environment configurations.

  Returns:
    A success message with Task ID.
  """
  task_id = f'platform_update_{int(time.time())}'
  _platform_update_tasks[task_id] = {
      'status': 'IN_PROGRESS',
      'phase': 'Starting',
      'logs': [],
      'merges_completed': 0,
      'merges_total': 0,
  }

  # Create the background task and store a reference to prevent it from being
  # garbage collected.
  task = asyncio.create_task(
      _platform_update_worker(task_id, tool_context)
  )
  _platform_update_tasks[task_id]['task'] = task

  return (
      f'SUCCESS: Background platform update started.\n'
      f'Task ID: {task_id}\n'
      f'Call check_platform_update_status("{task_id}") to check progress.'
  )


async def check_platform_update_status(
    task_id: str,
    tool_context: ToolContext.ToolContext | None = None,
) -> str:
  """Checks the detailed status of a background platform update task.

  Args:
    task_id: The unique ID assigned when the task was started.
    tool_context: The tool context.

  Returns:
    A detailed status message including progress and recent logs.
  """
  if task_id not in _platform_update_tasks:
    return f'ERROR: Task {task_id} not found.'

  task_info = _platform_update_tasks[task_id]
  task = task_info.get('task')

  if tool_context:
    # Synchronize background task state (conflicts, topic, new projects)
    # back to the agent's tool context state during polling.
    if 'conflicted_project_paths' in task_info:
      tool_context.state['conflicted_project_paths'] = task_info[
          'conflicted_project_paths'
      ]
    if 'topic_name' in task_info:
      tool_context.state['topic'] = task_info['topic_name']
    if 'new_projects' in task_info:
      tool_context.state['new_projects'] = task_info['new_projects']

  if task and not task.done():
    # Smart Polling with Real-time Log Streaming:
    # Wait internally for up to 5 minutes, but print new logs as they appear.
    start_wait_time = time.time()
    last_printed_log_idx = len(task_info['logs'])

    print(f'\n--- Monitoring Task: {task_id} (Timeout: 5m) ---')
    while time.time() - start_wait_time < 300 and not task.done():
      await asyncio.sleep(2)  # Check for new logs every 2 seconds

      current_logs = task_info['logs']
      if len(current_logs) > last_printed_log_idx:
        for i in range(last_printed_log_idx, len(current_logs)):
          print(f'  > {current_logs[i]}')
        last_printed_log_idx = len(current_logs)

    if not task.done():
      print(
          '--- 5 minute polling window reached. Returning current status to'
          ' agent. ---'
      )

  status = task_info['status']
  phase = task_info['phase']
  completed = task_info['merges_completed']
  total = task_info['merges_total']
  logs = task_info['logs']

  if total > 0:
    progress_str = f'Progress: {completed} / {total} projects merged'
  else:
    progress_str = 'Progress: Initializing'

  summary = [
      f'Status: {status}',
      f'Current Phase: {phase}',
      progress_str,
      '\nRecent Logs:',
  ]
  # Return last 10 log lines to keep it concise
  summary.extend(logs[-10:])

  if status == 'IN_PROGRESS':
    summary.insert(
        1,
        'Message: Task is still in progress (running for more than 5 minutes).',
    )

  return '\n'.join(summary)
