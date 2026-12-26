.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

.. _installation:

Installation
============

The NCore Python APIs are provided as ``pip``-installable wheels published to
`PyPI <https://pypi.org/project/nvidia-ncore>`_ under the package name
``nvidia-ncore``:

.. code-block:: bash

   pip install "nvidia-ncore[pillow]"  # with the built-in image decoder (see the extras below)

``nvidia-ncore`` supports Python 3.8 and above. It works with zarr-python 2 and zarr-python 3 (see
:ref:`zarr_versions`); zarr-python 3 requires Python 3.11 or above, and is installed by default there (pin
``"zarr<3"`` to keep zarr-python 2, which resolves to zarr-python 2 >= 2.18.7 there). Writing zarr format v3 stores
requires zarr-python 3.

Pre-releases are only installed with ``--pre`` or an exact version:

.. code-block:: bash

   pip install --pre nvidia-ncore

Extras install optional dependencies:

- ``pillow``: the built-in image decoder (`Pillow <https://pypi.org/project/pillow>`_), which decodes image cameras,
  masks and image-encoded labels unless reads pass their own image decoder (see :ref:`camera_codecs`), and
  ``DecodedImage.to_pil_image()``. Without it, NCore reads and writes all data, but decoded reads of images need an
  image decoder of their own.
- ``torch``: `PyTorch <https://pypi.org/project/torch>`_ for the sensor models (:mod:`ncore.sensors`: camera and lidar
  models, rectification), which raise :class:`~ncore.data.OptionalDependencyError` on import without it. The data
  APIs (:mod:`ncore.data`, :mod:`ncore.data.v4`, :mod:`ncore.data.camera_codecs`, :mod:`ncore.geometry`) don't need
  it.

The video decoders of video cameras (see :ref:`video_cameras`):

- ``nvdec``: the GPU decoder (NVDEC via `PyNvVideoCodec <https://pypi.org/project/PyNvVideoCodec>`_, an NVIDIA GPU and
  Python 3.10 or above);
- ``pyav``: the CPU decoder (`PyAV <https://pypi.org/project/av>`_, i.e., FFmpeg; ``av>=12``).

Reads decode with NVDEC where it decodes the video, else with PyAV: install both to decode on GPUs where possible and
on the CPU elsewhere (e.g., machines without GPUs, data loader workers forked after CUDA use).

Either one demuxes container files for writing video cameras (``EncodedVideo.create``, no GPU needed).

Both also install torch, which converts their decoded YUV images to RGB.

.. code-block:: bash

   pip install "nvidia-ncore[pillow]"
   pip install "nvidia-ncore[pillow,torch]"  # with the sensor models
   pip install "nvidia-ncore[pillow,nvdec]"
   pip install "nvidia-ncore[pyav]"

Uses of an optional dependency that isn't installed raise :class:`~ncore.data.OptionalDependencyError` (an
``ImportError``) naming the extra installing it, e.g. ``The PyAV video decoder requires av: pip install
nvidia-ncore[pyav]``.

NCore doesn't ship PyAV or FFmpeg. The PyAV wheels on PyPI bundle FFmpeg built with GPL components: treat them as
GPL-2.0-or-later. For deployments that can't use GPL software, build PyAV against an LGPL FFmpeg (``--disable-gpl
--disable-nonfree``, e.g., conda-forge's ``lgpl`` variant): such local builds (e.g., ``av==19.1.0+lgpl1``) satisfy the
extra, which requires a minimum version only.
