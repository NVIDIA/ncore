.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

``ncore.data`` Package
======================

.. automodule:: ncore.data
   :members:

.. toctree::
   :maxdepth: 1

   data.v4
   data.stores
   data.camera_codecs

JSON Types
----------

.. autodata:: ncore.data.Json

   A JSON value as read (e.g., attributes of nodes): of concrete types, dictionaries and lists.

.. autodata:: ncore.data.JsonDocument

   A JSON document as read (a dictionary at the top level).

.. autodata:: ncore.data.JsonLike

   A JSON-like value to write (e.g., attributes of nodes): of any mappings / sequences of JSON-like values (e.g.,
   read-only mappings, tuples), written as JSON objects / arrays. JSON values are JSON-like.

.. autodata:: ncore.data.JsonDocumentLike

   A JSON-like document to write (a mapping at the top level, see :data:`JsonLike`).

Camera Sensor Types
-------------------

.. autodata:: ncore.data.CameraSensorProtocol

   A camera sensor of any kind, the union of :class:`ImageCameraSensorProtocol` and :class:`VideoCameraSensorProtocol`
   (returned by :meth:`SequenceLoaderProtocol.get_camera_sensor`). Narrow it by its kind (``camera.kind is
   CameraKind.IMAGE``), see :ref:`upgrading_21`. A type alias: use :class:`BaseCameraSensorProtocol` (or the kind
   protocols) with ``isinstance`` and as base class.

.. autodata:: ncore.data.AsyncCameraSensorProtocol

   A camera sensor of any kind with asynchronous reads, the union of :class:`AsyncImageCameraSensorProtocol` and
   :class:`AsyncVideoCameraSensorProtocol` (returned by :meth:`AsyncSequenceLoaderProtocol.get_camera_sensor`; for
   ``isinstance`` and as base class: :class:`AsyncBaseCameraSensorProtocol`).
