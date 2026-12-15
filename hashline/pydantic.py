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

"""Pydantic adapter for Hashline edit protocol.

Supports LLM/agent type generation and serialization requirements.
"""

from typing import Optional

import pydantic

from hashline import core


class HashlineEditSchema(pydantic.BaseModel):
  """A single edit instruction schema optimized for LLM tool calling."""

  type: core.HashlineEditType = (
      pydantic.Field(
          description=(
              'The type of edit: replace_range, insert_after, delete_range.'
          ),
      )
  )
  start_anchor: str = pydantic.Field(
      description=(
          'The starting anchor in the format "{line}#{hash}" (e.g. "10#ab").'
      )
  )
  end_anchor: Optional[str] = pydantic.Field(
      default=None,
      description=(
          'The ending anchor in the format "{line}#{hash}". Only required for'
          ' ranges.'
      ),
  )
  content: str = pydantic.Field(
      default='',
      description=(
          'The text content to insert or use for replacement. Note: Do not '
          'double-escape backslashes for JSON. To insert a literal \\n '
          '(backslash then n) in the file, provide "\\n" in the JSON payload.'
      ),
  )

  def to_hashline_edit(self) -> core.HashlineEdit:
    """Converts the validated LLM schema into a pure Core protocol instance."""
    return core.HashlineEdit(
        type=self.type,
        start_anchor=self.start_anchor,
        end_anchor=self.end_anchor,
        content=self.content,
    )
