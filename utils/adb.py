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

"""ADB utility functions."""

import os
from google.adk.tools import tool_context as ToolContext


def inject_adb_serial_env(
    tool_context: ToolContext.ToolContext | None,
) -> dict[str, str] | None:
  """Returns an environment dictionary with ANDROID_SERIAL if set."""
  if not tool_context:
    return None
  adb_serial = tool_context.state.get('adb_serial')
  return (
      dict(os.environ, ANDROID_SERIAL=str(adb_serial))
      if adb_serial
      else dict(os.environ)
  )
