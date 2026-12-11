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

"""Package exposing methods related to NCore's V4 data interaction APIs"""

from typing import TYPE_CHECKING, Any

from ncore.impl.data.deprecation import deprecated_alias
from ncore.impl.data.itar import IndexTailRetention
from ncore.impl.data.v4 import components
from ncore.impl.data.v4.compat import SequenceLoaderV4
from ncore.impl.data.v4.components import (
    BaseRayBundleSensorComponentReader,
    BaseRayBundleSensorComponentWriter,
    BaseSensorComponentReader,
    BaseSensorComponentWriter,
    CameraLabelsComponent,
    ComponentReader,
    ComponentWriter,
    CuboidsComponent,
    ImageCameraSensorComponent,
    IntrinsicsComponent,
    LidarSensorComponent,
    MasksComponent,
    PointCloudsComponent,
    PosesComponent,
    RadarSensorComponent,
    SequenceComponentGroupsReader,
    SequenceComponentGroupsWriter,
    SequenceMeta,
    VideoCameraSensorComponent,
)
from ncore.impl.data.v4.types import ComponentGroupAssignments


__all__ = [
    # component APIs
    "SequenceComponentGroupsWriter",
    "SequenceComponentGroupsReader",
    "IndexTailRetention",
    "ComponentWriter",
    "ComponentReader",
    "BaseSensorComponentWriter",
    "BaseSensorComponentReader",
    "BaseRayBundleSensorComponentWriter",
    "BaseRayBundleSensorComponentReader",
    "PosesComponent",
    "IntrinsicsComponent",
    "MasksComponent",
    "ImageCameraSensorComponent",
    "VideoCameraSensorComponent",
    "LidarSensorComponent",
    "RadarSensorComponent",
    "CuboidsComponent",
    "PointCloudsComponent",
    "CameraLabelsComponent",
    # sequences
    "SequenceMeta",
    "ComponentGroupAssignments",
    # compat APIs
    "SequenceLoaderV4",
]


if TYPE_CHECKING:
    from ncore.impl.data.v4.components import CameraSensorComponent  # ty: ignore[deprecated]


def __getattr__(name: str) -> Any:
    # Deprecated names of renamed components (the components themselves, warning on use)
    return deprecated_alias(__name__, components._DEPRECATED_ALIASES, name)
