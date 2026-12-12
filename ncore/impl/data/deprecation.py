# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The warning category of deprecated NCore APIs"""


class NCoreDeprecationWarning(DeprecationWarning):
    """Warns of uses of deprecated NCore APIs, which are removed in the next major version.

    Deprecated APIs are marked with ``typing_extensions.deprecated`` (PEP 702), so type checkers and IDEs flag their
    uses as well. Filter the warnings by this category, e.g., ``-W error::ncore.data.NCoreDeprecationWarning`` (pytest)
    or ``warnings.simplefilter("error", NCoreDeprecationWarning)``.
    """
