.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

.. _installation:

Installation
============

The NCore Python APIs are provided as ``pip``-installable wheels published to
`PyPI <https://pypi.org/project/nvidia-ncore>`_ under the package name
``nvidia-ncore``:

.. code-block:: bash

   pip install nvidia-ncore

``nvidia-ncore`` supports Python 3.8 and above. It works with zarr-python 2 and zarr-python 3 (see
:ref:`zarr_versions`); zarr-python 3 requires Python 3.11 or above, and is installed by default there (pin
``"zarr<3"`` to keep zarr-python 2, which resolves to zarr-python 2 >= 2.18.7 there). Writing zarr format v3 stores
requires zarr-python 3.

Pre-releases are only installed with ``--pre`` or an exact version:

.. code-block:: bash

   pip install --pre nvidia-ncore

Optional Dependencies
---------------------

- ``video``: the built-in GPU video decoder of video cameras (NVDEC hardware decoding with
  `PyNvVideoCodec <https://pypi.org/project/PyNvVideoCodec>`_, an NVIDIA GPU and Python 3.10 or above), see
  :mod:`ncore.data.camera_codecs` for other (e.g., CPU) video decoders:

  .. code-block:: bash

     pip install "nvidia-ncore[video]"

  Tools decoding video cameras (e.g., ``ncore_export_camera``) use it if it is installed, else they fail with a hint to
  install it (the tools don't depend on it).
