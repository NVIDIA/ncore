<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# nvidia-ncore

A unified data format and library for autonomous vehicle and robotics sensor data.

## Features

- **Neural Reconstruction** - Designed for data-driven neural 3D reconstruction and simulation applications
- **Data Format** - Canonical and extensible component-based data format optimized for efficient training
- **Sensor Models** - GPU-accelerated Camera and LiDAR intrinsic models
- **Converters** - Transform external datasets into a common representation

## Installation

```bash
pip install "nvidia-ncore[pillow]"
```

The `pillow` extra installs the built-in image decoder; add the `torch` extra for the sensor models
(`ncore.sensors`), see the installation docs for the other extras (video decoders).

## Documentation

<https://nvidia.github.io/ncore>
