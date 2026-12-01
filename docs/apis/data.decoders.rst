.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

``ncore.data.decoders`` Package
===============================

.. automodule:: ncore.impl.data.decoders
   :no-members:

.. automodule:: ncore.data.decoders
   :members:
   :exclude-members: DLPackArray

Types
-----

.. autodata:: ncore.data.decoders.DLPackArray
   :no-value:

   A decoded image of shape ``[H, W, C]``: any array implementing the DLPack protocol (``__dlpack__`` /
   ``__dlpack_device__``), e.g., a numpy array, or a GPU array of the decoding device.
