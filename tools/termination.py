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

"""Tools for agent termination."""


async def exit_with_success() -> dict[str, str | None]:
  """Exit with success when the build error is fixed."""
  return {
      'status': 'success',
      'message': 'Agent finished successfully.',
      'result': None,
  }


async def exit_with_error() -> dict[str, str | None]:
  """Exit with error when the agent fails to fix the build error."""
  return {
      'status': 'failure',
      'message': 'Agent decided to give up fixing build error.',
      'result': None,
  }
