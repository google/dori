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

"""Hashline Protocol Library.

Provides strict standard library primitives for precise multiline buffer
alignment and verification.
"""

from hashline import core

HashlineAnchor = core.HashlineAnchor
HashlineEdit = core.HashlineEdit
HashlineEditType = core.HashlineEditType
apply_hashline_edits = core.apply_hashline_edits
hashline_anchored = core.hashline_anchored
hashline_grep = core.hashline_grep


__all__ = [
    'HashlineAnchor',
    'HashlineEdit',
    'HashlineEditType',
    'apply_hashline_edits',
    'hashline_anchored',
    'hashline_grep',
]
