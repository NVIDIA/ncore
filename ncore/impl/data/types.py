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

from __future__ import annotations

import dataclasses
import math
import sys

from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from enum import IntEnum, auto, unique
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    ClassVar,
    Dict,
    List,
    Literal,
    Mapping,
    Optional,
    Protocol,
    Tuple,
    Type,
    TypedDict,
    TypeVar,
    Union,
    cast,
)

import dataclasses_json
import numpy as np

from dataclasses_json.core import Json
from numpy.polynomial import polynomial as np_polynomial
from typing_extensions import NotRequired


if TYPE_CHECKING:
    import numpy.typing as npt

    from typing_extensions import CapsuleType

from ncore.impl.common.transformations import PoseGraphInterpolator, transform_bbox, transform_point_cloud
from ncore.impl.data import util
from ncore.impl.data.camera_codecs.video_formats import ChromaFormat


if sys.version_info >= (3, 11):
    # Older python versions have issues with type-hints for nested types in
    # combination with typing.get_type_hints() (used by, e.g., 'dataclasses_json')
    # - alias these globally as a workaround
    from typing import Self


## Data classes representing stored data types
@unique
class ShutterType(IntEnum):
    """Enumerates different possible camera imager shutter types"""

    ROLLING_TOP_TO_BOTTOM = auto()  #: Rolling shutter from top to bottom of the imager
    ROLLING_LEFT_TO_RIGHT = auto()  #: Rolling shutter from left to right of the imager
    ROLLING_BOTTOM_TO_TOP = auto()  #: Rolling shutter from bottom to top of the imager
    ROLLING_RIGHT_TO_LEFT = auto()  #: Rolling shutter from right to left of the imager
    GLOBAL = auto()  #: Instantaneous global shutter (no rolling shutter)


@unique
class ReferencePolynomial(IntEnum):
    """Enumerates different possible reference polynomial types"""

    FORWARD = (
        auto()
    )  #: The forward polynomial is the reference polynomial, the backward polynomial is its (approximate) inverse
    BACKWARD = (
        auto()
    )  #: The backward polynomial is the reference polynomial, the forward polynomial is its (approximate) inverse


@dataclass
class ExternalDistortionParameters(dataclasses_json.DataClassJsonMixin, ABC):
    """Represents parameters common to all external distortion models

    External distortion is any source of distortion outside the camera itself (e.g. a windshield).
    The JSON (de)serialization interface (:meth:`to_dict` / :meth:`from_dict`) is provided by
    :class:`dataclasses_json.DataClassJsonMixin` on this base, so that code operating on the
    abstract type can serialize parameters without narrowing to a concrete model first.
    """

    @staticmethod
    @abstractmethod
    def type() -> str:
        """Returns a string-identifier of the external

        Concrete subclasses must provide their own stable identifier; it keys the serialized
        representation (see :func:`CameraModelParameters.to_dict`) and the deserialization registry.
        """

    def __post_init__(self) -> None:
        # `ABC` alone does not prevent instantiation when a class declares no abstract method, and
        # `type()` is deliberately non-abstract here so that out-of-tree subclasses stay
        # instantiable. Guard the base explicitly: `dataclasses_json` constructs whatever type a
        # field is annotated with, so an abstract annotation would otherwise yield a silently
        # useless base instance instead of a concrete model's parameters. (TypeError, as for any abstract class:
        # this is a programming error, not an invalid value.)
        if type(self) is ExternalDistortionParameters:
            raise TypeError(
                "ExternalDistortionParameters is abstract; instantiate a concrete external distortion model's parameters"
            )


#: Type-var for the external distortion parameters registrar
ExternalDistortionParametersT = TypeVar("ExternalDistortionParametersT", bound=ExternalDistortionParameters)


#: Key under which the concrete type identifier is stored *inside* the serialized external
#: distortion parameters. The identifier has to travel with the nested object: `dataclasses_json`
#: reconstructs whatever type the field is annotated with, so without it an abstract annotation
#: cannot be resolved back to a concrete class.
EXTERNAL_DISTORTION_TYPE_KEY = "external_distortion_type"

#: Identifier assumed for external distortion parameters serialized before the type key existed.
#: The bivariate windshield model was the only concrete type at that point, so untagged data is
#: unambiguous.
_LEGACY_EXTERNAL_DISTORTION_TYPE = "bivariate-windshield"

#: Maps the serialized identifier to the concrete external distortion parameters class
_EXTERNAL_DISTORTION_PARAMETERS_BY_TYPE: Dict[str, Type[ExternalDistortionParameters]] = {}


def register_external_distortion_parameters(
    parameters_class: Type[ExternalDistortionParametersT],
) -> Type[ExternalDistortionParametersT]:
    """Registers a concrete external distortion parameters class for deserialization

    Usable as a class decorator. The class is keyed by its :meth:`type` identifier, which is what
    the serialized form carries, so that out-of-tree external distortion parameters round-trip
    through :meth:`CameraModelParameters.from_dict` as well as the in-tree ones.
    """
    identifier = parameters_class.type()
    existing = _EXTERNAL_DISTORTION_PARAMETERS_BY_TYPE.get(identifier)
    if existing is not None and existing is not parameters_class:
        raise ValueError(f"External distortion type {identifier!r} is already registered to {existing.__name__}")
    _EXTERNAL_DISTORTION_PARAMETERS_BY_TYPE[identifier] = parameters_class
    return parameters_class


def external_distortion_parameters_field(default: Optional[ExternalDistortionParameters] = None) -> Any:
    """Field carrying external distortion parameters as a type-tagged (discriminated) object

    Encodes the concrete :meth:`ExternalDistortionParameters.type` alongside the object's own
    fields and dispatches on it when decoding, so the field can be declared against the abstract
    base rather than a closed union of concrete types.
    """

    def encoder(parameters: Optional[ExternalDistortionParameters]) -> Optional[Dict]:
        if parameters is None:
            return None
        return {**parameters.to_dict(), EXTERNAL_DISTORTION_TYPE_KEY: parameters.type()}

    def decoder(encoded: Any) -> Optional[ExternalDistortionParameters]:
        if encoded is None or isinstance(encoded, ExternalDistortionParameters):
            # Already-typed values are passed through: `from_dict` is not the only construction
            # path, and callers assign concrete parameters directly.
            return encoded
        encoded = dict(encoded)
        identifier = encoded.pop(EXTERNAL_DISTORTION_TYPE_KEY, _LEGACY_EXTERNAL_DISTORTION_TYPE)
        parameters_class = _EXTERNAL_DISTORTION_PARAMETERS_BY_TYPE.get(identifier)
        if parameters_class is None:
            raise ValueError(f"Unknown external distortion type: {identifier}")
        return parameters_class.from_dict(encoded)

    return field(default=default, metadata=dataclasses_json.config(encoder=encoder, decoder=decoder))


@register_external_distortion_parameters
@dataclass
class BivariateWindshieldModelParameters(ExternalDistortionParameters):
    """Represents parameters required to create a windshield external distortion model"""

    reference_poly: ReferencePolynomial = util.enum_field(ReferencePolynomial)  #: Reference polynomial of the model

    # Forward correction coefficients (project to sensor)
    horizontal_poly: np.ndarray = util.numpy_array_field(
        np.float32
    )  #: Polynomial coefficients used for forward projection on the horizontal component of a ray via its projected angle phi=asin(x/norm(x,y)). The polynomial is of order N in both phi and theta with the form P(phi,N)*P(theta,0) + P(phi, N-1)*P(theta,1) ... + P(phi, N-N)*P(theta,N), where P(i, N) is a polynomial over "i" of degree N (float32, [(N + 1) * (N + 2) / 2,])
    vertical_poly: np.ndarray = util.numpy_array_field(
        np.float32
    )  #: Polynomial coefficients used for forward projection on the vertical component of a ray via its projected angle theta=asin(y/norm(x,y)). The polynomial is of order M in both phi and theta with the form P(phi,M)*P(theta,0) + P(phi, M-1)*P(theta,1) ... + P(phi, M-M)*P(theta,M), where P(i, M) is a polynomial over "i" of degree M (float32, [(M + 1) * (M + 2) / 2,])

    # Backward correction coefficients (project to world)
    horizontal_poly_inverse: np.ndarray = util.numpy_array_field(
        np.float32
    )  #: Polynomial coefficients used to evaluate the inverse distortion in backprojection of the horizontal component of a ray via its projected angle phi=asin(x/norm(x,y)). The polynomial is of order N in both phi and theta with the form P(phi,N)*P(theta,0) + P(phi, N-1)*P(theta,1) ... + P(phi, N-N)*P(theta,N), where P(i, N) is a polynomial over "i" of degree N (float32, [(N + 1) * (N + 2) / 2,])

    vertical_poly_inverse: np.ndarray = util.numpy_array_field(
        np.float32
    )  #: Polynomial coefficients used to evaluate the inverse distortion in backprojection of the vertical component of a ray via its projected angle theta=asin(y/norm(x,y)). The polynomial is of order M in both phi and theta with the form P(phi,M)*P(theta,0) + P(phi, M-1)*P(theta,1) ... + P(phi, M-M)*P(theta,M), where P(i, M) is a polynomial over "i" of degree M (float32, [(M + 1) * (M + 2) / 2,])

    @staticmethod
    def type() -> str:
        """Returns a string-identifier of the external distortion model"""
        return "bivariate-windshield"

    def __post_init__(self) -> None:
        # Sanity checks
        if not isinstance(self.reference_poly, ReferencePolynomial):
            raise ValueError(f"reference_poly must be a ReferencePolynomial, got {type(self.reference_poly).__name__}")

        if self.horizontal_poly.ndim != 1:
            raise ValueError(f"horizontal_poly must be 1-dimensional, got ndim={self.horizontal_poly.ndim}")
        if self.horizontal_poly.dtype != np.dtype("float32"):
            raise ValueError(f"horizontal_poly must be of dtype float32, got {self.horizontal_poly.dtype}")

        if self.vertical_poly.ndim != 1:
            raise ValueError(f"vertical_poly must be 1-dimensional, got ndim={self.vertical_poly.ndim}")
        if self.vertical_poly.dtype != np.dtype("float32"):
            raise ValueError(f"vertical_poly must be of dtype float32, got {self.vertical_poly.dtype}")

        if self.horizontal_poly_inverse.ndim != 1:
            raise ValueError(
                f"horizontal_poly_inverse must be 1-dimensional, got ndim={self.horizontal_poly_inverse.ndim}"
            )
        if self.horizontal_poly_inverse.dtype != np.dtype("float32"):
            raise ValueError(
                f"horizontal_poly_inverse must be of dtype float32, got {self.horizontal_poly_inverse.dtype}"
            )

        if self.vertical_poly_inverse.ndim != 1:
            raise ValueError(f"vertical_poly_inverse must be 1-dimensional, got ndim={self.vertical_poly_inverse.ndim}")
        if self.vertical_poly_inverse.dtype != np.dtype("float32"):
            raise ValueError(f"vertical_poly_inverse must be of dtype float32, got {self.vertical_poly_inverse.dtype}")


# Represents the collection of all concrete external distortion types
ConcreteExternalDistortionParametersUnion = Union[BivariateWindshieldModelParameters]


@dataclass(frozen=True)
class ParaxialPinholeGeometry:
    """Geometry of the ideal pinhole that best matches a camera model near the optical axis

    The paraxial approximation a model is willing to make of itself: the pinhole agreeing with it
    to first order about the principal direction. It is what
    :meth:`IdealPinholeCameraModelParameters.from_source` builds on, and what
    :meth:`IdealPinholeCameraModelParameters.natural_fov` measures.
    """

    focal_length: np.ndarray  #: Per-axis focal length ``[fu, fv]`` [px] (float32, [2,])
    principal_point: np.ndarray  #: Principal point in image coordinates [px] (float32, [2,])
    resolution: np.ndarray  #: Image resolution ``[width, height]`` [px] (uint64, [2,])

    def __post_init__(self) -> None:
        # Sanity checks. These matter more here than on an in-tree parameter class: the values
        # arrive from an out-of-tree implementation, and a wrong dtype or shape would otherwise
        # surface far away, inside the focal-length arithmetic of `from_source`.
        if self.focal_length.shape != (2,):
            raise ValueError(f"focal_length must have shape (2,), got shape {np.shape(self.focal_length)}")
        if self.focal_length.dtype != np.dtype("float32"):
            raise ValueError(f"focal_length must be of dtype float32, got {self.focal_length.dtype}")
        if not (self.focal_length[0] > 0.0 and self.focal_length[1] > 0.0):
            raise ValueError(f"focal_length must be positive, got {self.focal_length}")

        if self.principal_point.shape != (2,):
            raise ValueError(f"principal_point must have shape (2,), got shape {np.shape(self.principal_point)}")
        if self.principal_point.dtype != np.dtype("float32"):
            raise ValueError(f"principal_point must be of dtype float32, got {self.principal_point.dtype}")

        if self.resolution.shape != (2,):
            raise ValueError(f"resolution must have shape (2,), got shape {np.shape(self.resolution)}")
        if self.resolution.dtype != np.dtype("uint64"):
            raise ValueError(f"resolution must be of dtype uint64, got {self.resolution.dtype}")


@dataclass
class CameraModelParameters(dataclasses_json.DataClassJsonMixin, ABC):
    """Represents parameters common to all camera models

    The JSON (de)serialization interface (:meth:`to_dict` / :meth:`from_dict`) is provided by
    :class:`dataclasses_json.DataClassJsonMixin` on this base, so that code operating on the
    abstract type can serialize parameters without narrowing to a concrete model first.
    """

    resolution: np.ndarray = util.numpy_array_field(
        np.uint64
    )  #: Width and height of the image in pixels (uint64, [2,])
    shutter_type: ShutterType = util.enum_field(ShutterType)  #: Shutter type of the camera's imaging sensor

    external_distortion_parameters: Optional[ExternalDistortionParameters] = (
        external_distortion_parameters_field()
    )  #: Optional external distortion source associated to the camera (e.g. windshield). If a source exists, rays will be distorted prior to reaching the camera and its associated lens distortion if applicable

    @abstractmethod
    def paraxial_pinhole_geometry(self) -> ParaxialPinholeGeometry:
        """The ideal pinhole agreeing with this model to first order about the optical axis

        The single extension point behind :meth:`IdealPinholeCameraModelParameters.from_source` and
        :meth:`IdealPinholeCameraModelParameters.natural_fov`. Implementing it is all a model
        registered out of tree with :func:`ncore.sensors.register_camera_model` needs to be usable
        by both.

        Required rather than defaulted, like :meth:`transform`, so that a new model has to make a
        deliberate decision here instead of inheriting a silent refusal. A model with no meaningful
        paraxial pinhole opts out explicitly by raising :class:`TypeError`.

        Raises:
            TypeError: If the concrete model does not define a paraxial pinhole.
        """

    @abstractmethod
    def transform(
        self,
        image_domain_scale: Union[float, Tuple[float, float]],
        image_domain_offset: Tuple[float, float] = (0.0, 0.0),
        new_resolution: Optional[Tuple[int, int]] = None,
    ) -> Self:
        """
        Applies a transformation to camera model parameter

        Args:
            image_domain_scale: an isotropic (if float) or anisotropic (if tuple of floats) scaling of the
                                full image domain to a scaled image domain (e.g., to account for up-/downsampling).
                                Resulting scaled image resolution needs to be integer if no explicit 'new_resolution' is provided.
            image_domain_offset: an offset of the _scaled_ image domain (e.g., to account for cropping).
            new_resolution: an optional new resolution to set (if None, the full scaled resolution is used).

        Returns:
            a transformed version of the concrete camera model parameters
        """

    @staticmethod
    @abstractmethod
    def type() -> str:
        """Returns a string-identifier of the camera

        Concrete subclasses must provide their own stable identifier; it keys the serialized
        representation (see :func:`encode_camera_model_parameters`) and the deserialization registry.
        """

    def __post_init__(self) -> None:
        # Sanity checks
        if self.resolution.shape != (2,):
            raise ValueError(f"resolution must have shape (2,), got shape {np.shape(self.resolution)}")
        if self.resolution.dtype != np.dtype("uint64"):
            raise ValueError(f"resolution must be of dtype uint64, got {self.resolution.dtype}")
        if not (self.resolution[0] > 0 and self.resolution[1] > 0):
            raise ValueError(f"resolution must be positive, got {self.resolution}")

        if not isinstance(self.shutter_type, ShutterType):
            self.shutter_type = ShutterType(self.shutter_type)
        if self.shutter_type not in ShutterType.__members__.values():
            raise ValueError(f"shutter_type must be a ShutterType, got {self.shutter_type!r}")

        if not isinstance(self.external_distortion_parameters, (type(None), ExternalDistortionParameters)):
            raise ValueError(
                f"external_distortion_parameters must be None or an ExternalDistortionParameters, got {type(self.external_distortion_parameters).__name__}"
            )


CameraModelParametersT = TypeVar("CameraModelParametersT", bound=CameraModelParameters)

#: Serialized camera model identifiers that predate the current :meth:`type` values. Kept so that
#: data written before the rename still resolves to the same concrete class.
_LEGACY_CAMERA_MODEL_TYPE_ALIASES: Dict[str, str] = {
    # 'pinhole' was the identifier for what is now the OpenCV pinhole model
    "pinhole": "opencv-pinhole",
}

#: Maps the serialized identifier to the concrete camera model parameters class
_CAMERA_MODEL_PARAMETERS_BY_TYPE: Dict[str, Type[CameraModelParameters]] = {}

#: Maps the serialized identifier to the concrete lidar model parameters class
_LIDAR_MODEL_PARAMETERS_BY_TYPE: Dict[str, Type["LidarModelParameters"]] = {}


def register_camera_model_parameters(
    parameters_class: Type[CameraModelParametersT],
) -> Type[CameraModelParametersT]:
    """Registers a concrete camera model parameters class for deserialization

    Usable as a class decorator. The class is keyed by its :meth:`type` identifier, which is what
    the serialized form carries in ``camera_model_type``, so that a model registered out of tree
    round-trips through :func:`decode_camera_model_parameters` as the in-tree ones do.

    This is the deserialization counterpart to :func:`ncore.sensors.register_camera_model`, which
    registers the model built *from* these parameters. A model that is registered but whose
    parameters are not can be constructed in memory yet not read back from storage.
    """
    identifier = parameters_class.type()
    existing = _CAMERA_MODEL_PARAMETERS_BY_TYPE.get(identifier)
    if existing is not None and existing is not parameters_class:
        raise ValueError(f"Camera model type {identifier!r} is already registered to {existing.__name__}")
    _CAMERA_MODEL_PARAMETERS_BY_TYPE[identifier] = parameters_class
    return parameters_class


def register_lidar_model_parameters(
    parameters_class: Type["LidarModelParametersT"],
) -> Type["LidarModelParametersT"]:
    """Registers a concrete lidar model parameters class for deserialization

    The lidar counterpart to :func:`register_camera_model_parameters`, keyed by :meth:`type` and
    read back by :func:`decode_lidar_model_parameters`.
    """
    identifier = parameters_class.type()
    existing = _LIDAR_MODEL_PARAMETERS_BY_TYPE.get(identifier)
    if existing is not None and existing is not parameters_class:
        raise ValueError(f"Lidar model type {identifier!r} is already registered to {existing.__name__}")
    _LIDAR_MODEL_PARAMETERS_BY_TYPE[identifier] = parameters_class
    return parameters_class


@register_camera_model_parameters
@dataclass
class FThetaCameraModelParameters(CameraModelParameters):
    """Represents FTheta-specific camera model parameters"""

    def paraxial_pinhole_geometry(self) -> ParaxialPinholeGeometry:
        """First-order term of the angles-to-pixeldistances polynomial, scaled by the linear term

        The forward polynomial maps ``delta = f(theta) = c0 + c1*theta + ...``, and
        ``r = f*tan(theta) ~= f*theta`` near ``theta = 0``, so ``d(delta)/d(theta)|_0 = c1``. The
        linear term contributes a per-axis scale; its shear components ``d`` and ``e`` are not
        representable by a pinhole and are dropped. The principal point is stored in the NVIDIA
        pixel-center convention, so a ``+0.5`` shift brings it into image coordinates.

        Raises:
            ValueError: If the polynomial does not yield a positive focal length.
        """
        if (c1 := float(self.angle_to_pixeldist_poly[1])) <= 0.0:
            raise ValueError(f"Cannot derive a positive focal length for an ideal pinhole (got {c1})")
        c = float(self.linear_cde[0])
        # The tangential term is second order in the normalized coordinates and does not contribute here
        return ParaxialPinholeGeometry(
            np.array([c1 * c, c1], dtype=np.float32),
            (self.principal_point + 0.5).astype(np.float32),
            self.resolution,
        )

    @unique
    class PolynomialType(IntEnum):
        """Enumerates different possible polynomial types"""

        PIXELDIST_TO_ANGLE = (
            auto()
        )  #: Polynomial mapping pixeldistances-to-angles (also known as "backward" polynomial)
        ANGLE_TO_PIXELDIST = auto()  #: Polynomial mapping angles-to-pixeldistances (also known as "forward" polynomial)

    principal_point: np.ndarray = util.numpy_array_field(
        np.float32
    )  #: U and v coordinate of the principal point, following the NVIDIA default convention for FTheta camera models in which the pixel indices represent the center of the pixel (not the top-left corners). Principal point coordinates will be adapted internally in camera model APIs to reflect the :ref:`image coordinate conventions <image_coordinate_conventions>`
    reference_poly: PolynomialType = util.enum_field(
        PolynomialType
    )  #: Indicating which of the two stored polynomials is the model's *reference* polynomial (the other polynomial is only an approximation)
    pixeldist_to_angle_poly: np.ndarray = util.numpy_array_field(
        np.float32
    )  #: Coefficients of the pixeldistances-to-angles polynomial (float32, [6,])
    angle_to_pixeldist_poly: np.ndarray = util.numpy_array_field(
        np.float32
    )  #: Coefficients of the angles-to-pixeldistances polynomial (float32, [6,])
    max_angle: float = 0.0  #: Maximal extrinsic ray angle [rad] with the principal direction (float32)
    linear_cde: np.ndarray = util.numpy_array_field(
        np.float32,
        default=np.array([1.0, 0.0, 0.0], dtype=np.float32),
        exclude_if=lambda v: np.array_equal(v, [1.0, 0.0, 0.0]),
    )  #: Coefficients of the constrained linear term [c,d;e,1] transforming between sensor coordinates (in mm) to image coordinates (in px) (float32, [3,]). The identity [1, 0, 0] (the default) is omitted when serializing
    tangential_coeffs: np.ndarray = util.numpy_array_field(
        np.float32,
        default=np.zeros(2, dtype=np.float32),
        exclude_if=lambda v: not np.any(v),
    )  #: Tangential distortion coefficients [t0, t1] in pixels (float32, [2,]). With normalized coordinates ``x = X/Z, y = Y/Z`` the offsets ``du = 2*t0*x*y + t1*(r^2 + 2*x^2)`` and ``dv = t0*(r^2 + 2*y^2) + 2*t1*x*y`` (``r^2 = x^2 + y^2``) are added to the radial (polynomial) offset from the principal point before the linear term is applied. All zeros (the default) means no tangential distortion; such values are omitted when serializing

    @staticmethod
    def type() -> str:
        """Returns a string-identifier of the camera model"""
        return "ftheta"

    @property
    def has_linear_term(self) -> bool:
        """Whether the linear term differs from the identity [1, 0, 0]"""
        return not np.array_equal(self.linear_cde, [1.0, 0.0, 0.0])

    @property
    def has_tangential_distortion(self) -> bool:
        """Whether any tangential distortion coefficient is non-zero"""
        return bool(np.any(self.tangential_coeffs != 0))

    @property
    def bw_poly(self) -> np.ndarray:
        """Alias for the pixeldistances-to-angles polynomial"""
        return self.pixeldist_to_angle_poly

    @property
    def fw_poly(self) -> np.ndarray:
        """Alias for the angles-to-pixeldistances polynomial"""
        return self.angle_to_pixeldist_poly

    POLYNOMIAL_DEGREE = 6

    def __post_init__(self) -> None:
        # Sanity checks
        super().__post_init__()
        if self.principal_point.shape != (2,):
            raise ValueError(f"principal_point must have shape (2,), got shape {np.shape(self.principal_point)}")
        if self.principal_point.dtype != np.dtype("float32"):
            raise ValueError(f"principal_point must be of dtype float32, got {self.principal_point.dtype}")

        if not isinstance(self.reference_poly, FThetaCameraModelParameters.PolynomialType):
            self.reference_poly = FThetaCameraModelParameters.PolynomialType(self.reference_poly)
        if self.reference_poly not in FThetaCameraModelParameters.PolynomialType.__members__.values():
            raise ValueError(f"reference_poly must be a PolynomialType, got {self.reference_poly!r}")

        if self.pixeldist_to_angle_poly.ndim != 1:
            raise ValueError(
                f"pixeldist_to_angle_poly must be 1-dimensional, got ndim={self.pixeldist_to_angle_poly.ndim}"
            )
        if not (len(self.pixeldist_to_angle_poly) <= self.POLYNOMIAL_DEGREE):
            raise ValueError(
                f"pixeldist_to_angle_poly must have at most {self.POLYNOMIAL_DEGREE} coefficients, got {len(self.pixeldist_to_angle_poly)}"
            )
        if self.pixeldist_to_angle_poly.dtype != np.dtype("float32"):
            raise ValueError(
                f"pixeldist_to_angle_poly must be of dtype float32, got {self.pixeldist_to_angle_poly.dtype}"
            )

        if self.angle_to_pixeldist_poly.ndim != 1:
            raise ValueError(
                f"angle_to_pixeldist_poly must be 1-dimensional, got ndim={self.angle_to_pixeldist_poly.ndim}"
            )
        if not (len(self.angle_to_pixeldist_poly) <= self.POLYNOMIAL_DEGREE):
            raise ValueError(
                f"angle_to_pixeldist_poly must have at most {self.POLYNOMIAL_DEGREE} coefficients, got {len(self.angle_to_pixeldist_poly)}"
            )
        if self.angle_to_pixeldist_poly.dtype != np.dtype("float32"):
            raise ValueError(
                f"angle_to_pixeldist_poly must be of dtype float32, got {self.angle_to_pixeldist_poly.dtype}"
            )

        # pad polynomials to full size
        self.pixeldist_to_angle_poly = np.pad(
            self.pixeldist_to_angle_poly,
            (0, self.POLYNOMIAL_DEGREE - len(self.pixeldist_to_angle_poly)),
            mode="constant",
            constant_values=0.0,
        )
        self.angle_to_pixeldist_poly = np.pad(
            self.angle_to_pixeldist_poly,
            (0, self.POLYNOMIAL_DEGREE - len(self.angle_to_pixeldist_poly)),
            mode="constant",
            constant_values=0.0,
        )

        if not self.max_angle > 0.0:
            raise ValueError(f"max_angle must be positive, got {self.max_angle}")

        if self.linear_cde.shape != (3,):
            raise ValueError(f"linear_cde must have shape (3,), got shape {np.shape(self.linear_cde)}")
        if self.linear_cde.dtype != np.dtype("float32"):
            raise ValueError(f"linear_cde must be of dtype float32, got {self.linear_cde.dtype}")

        # some datasets might store _invalid_ linear terms (all zero) - workaround by setting these to default linear term
        if np.allclose(self.linear_cde, 0.0):
            self.linear_cde = np.array([1.0, 0.0, 0.0], dtype=np.float32)

        if self.tangential_coeffs.shape != (2,):
            raise ValueError(f"tangential_coeffs must have shape (2,), got shape {np.shape(self.tangential_coeffs)}")
        if self.tangential_coeffs.dtype != np.dtype("float32"):
            raise ValueError(f"tangential_coeffs must be of dtype float32, got {self.tangential_coeffs.dtype}")

        # The tangential term grows with tan(theta)^2 and is undefined at 90 degrees, so it is only
        # supported for fields of view below a hemisphere; zero coefficients impose no constraint
        if self.has_tangential_distortion:
            if not self.max_angle < np.pi / 2:
                raise ValueError("Tangential distortion requires max_angle < pi/2")

    def transform(
        self,
        image_domain_scale: Union[float, Tuple[float, float]],
        image_domain_offset: Tuple[float, float] = (0.0, 0.0),
        new_resolution: Optional[Tuple[int, int]] = None,
    ) -> Self:
        """
        Applies a transformation to FTheta camera model parameter

        Args:
            image_domain_scale: an isotropic (if float) or anisotropic (if tuple of floats) scaling of the
                                full image domain to a scaled image domain (e.g., to account for up-/downsampling).
                                Resulting scaled image resolution needs to be integer if no explicit 'new_resolution' is provided.
            image_domain_offset: an offset of the _scaled_ image domain (e.g., to account for cropping).
            new_resolution: an optional new resolution to set (if None, the full scaled resolution is used).

        Returns:
            a transformed version of the FTheta camera model parameters
        """

        # Get scale factors for each image domain dimension
        image_domain_scale_factors: np.ndarray
        if isinstance(image_domain_scale, tuple):
            image_domain_scale_factors = np.array(image_domain_scale, dtype=np.float32)
        else:
            image_domain_scale_factors = np.array([image_domain_scale, image_domain_scale], dtype=np.float32)

        # Use new resolution if provided
        resolution: np.ndarray
        if new_resolution is not None:
            resolution = np.array(new_resolution, dtype=np.uint64)

        # Otherwise make sure the scaled resolution is integer
        else:
            resolution = self.resolution * image_domain_scale_factors
            if not all([r.is_integer() for r in resolution]):
                raise ValueError("Resolution must be integer after scaling")

        # Scale / offset principal point location by transforming it in the scaled image (make sure to account for 0.5px offset
        # of the image domain, as the stored parameters are represented with (0,0) at the center of the first pixel)
        principal_point = (
            (self.principal_point + 0.5) * image_domain_scale_factors
            - 0.5
            - np.array(image_domain_offset, dtype=np.float32)
        )

        # Scale bw polynomial by substituting the input pixel domain transformation with the *v-scale*
        # (backwards polynomial is a pixel-distance to angle map, so the domain needs to be scaled).
        # Potentially anisotropic scaling is handled by the linear term.
        scaled_pixel_map = np.polynomial.Polynomial([0.0, 1.0 / image_domain_scale_factors[1]])
        pixeldist_to_angle_poly = np.polynomial.Polynomial(self.pixeldist_to_angle_poly)(scaled_pixel_map).coef.astype(
            np.float32
        )

        # Scale fw polynomial by simple scaling of the result, i.e., linear scaling of the polynomial coefficients
        angle_to_pixeldist_poly = self.angle_to_pixeldist_poly * image_domain_scale_factors[1]

        # Incorporate anisotropic ratio of u/v-scales into the linear term (as the polynomial is unconditionally scaled with the v-scale,
        # and we need to maintain the structure of the linear term [c,d;e,1])
        scale_ratio = image_domain_scale_factors[0] / image_domain_scale_factors[1]
        linear_cde = np.array(
            [self.linear_cde[0] * scale_ratio, self.linear_cde[1] * scale_ratio, self.linear_cde[2]], dtype=np.float32
        )

        # The tangential offset T is added to the polynomial pixel offset before the linear term, so the
        # scaled projection is S A (rad + T) = A' (sv rad + sv T), with A' the ratio-scaled linear term
        # above: T scales with the v-scale like the fw polynomial. It is relative to the principal
        # point, so the crop offset does not affect it (and zeros stay zeros).
        tangential_coeffs = (self.tangential_coeffs * image_domain_scale_factors[1]).astype(np.float32)

        # Note: as the FOV can't be effectively increased by scaling / cropping operations, the max-angle is currently not updated and still represents
        # an upper-bound - consider re-computing a tighter upper bound in the future?

        return dataclasses.replace(
            self,
            resolution=resolution.astype(np.uint64),
            principal_point=principal_point,
            pixeldist_to_angle_poly=pixeldist_to_angle_poly,
            angle_to_pixeldist_poly=angle_to_pixeldist_poly,
            linear_cde=linear_cde,
            tangential_coeffs=tangential_coeffs,
        )


if sys.version_info <= (3, 9):
    # Older python versions have issues with type-hints for nested types in
    # combination with typing.get_type_hints() (used by, e.g., 'dataclasses_json')
    # - alias these globally as a workaround
    PolynomialType = FThetaCameraModelParameters.PolynomialType


@dataclass
class PinholeCameraModelParameters(CameraModelParameters):
    """Abstract base for pinhole-family camera model parameters

    A pinhole-family camera shares a principal point and focal length and a common
    (rescale/crop) ``transform()``. Concrete subclasses are the distortion-free
    :class:`IdealPinholeCameraModelParameters` and the distortion-capable
    :class:`OpenCVPinholeCameraModelParameters`. The two are *siblings* (an OpenCV
    pinhole is not an instance of an ideal pinhole).
    """

    principal_point: np.ndarray = util.numpy_array_field(
        np.float32
    )  #: U and v coordinate of the principal point, following the :ref:`image coordinate conventions <image_coordinate_conventions>` (float32, [2,])
    focal_length: np.ndarray = util.numpy_array_field(
        np.float32
    )  #: Focal lengths in u and v direction, resp., mapping (distorted) normalized camera coordinates to image coordinates relative to the principal point (float32, [2,])

    def paraxial_pinhole_geometry(self) -> ParaxialPinholeGeometry:
        """The model's own focal length and principal point, already in image coordinates"""
        return ParaxialPinholeGeometry(self.focal_length, self.principal_point, self.resolution)

    def __post_init__(self) -> None:
        # Sanity checks
        super().__post_init__()
        if self.principal_point.shape != (2,):
            raise ValueError(f"principal_point must have shape (2,), got shape {np.shape(self.principal_point)}")
        if self.principal_point.dtype != np.dtype("float32"):
            raise ValueError(f"principal_point must be of dtype float32, got {self.principal_point.dtype}")

        if self.focal_length.shape != (2,):
            raise ValueError(f"focal_length must have shape (2,), got shape {np.shape(self.focal_length)}")
        if self.focal_length.dtype != np.dtype("float32"):
            raise ValueError(f"focal_length must be of dtype float32, got {self.focal_length.dtype}")
        if not (self.focal_length[0] > 0.0 and self.focal_length[1] > 0.0):
            raise ValueError(f"focal_length must be positive, got {self.focal_length}")

    def transform(
        self,
        image_domain_scale: Union[float, Tuple[float, float]],
        image_domain_offset: Tuple[float, float] = (0.0, 0.0),
        new_resolution: Optional[Tuple[int, int]] = None,
    ) -> Self:
        """
        Applies a transformation to pinhole-family camera model parameters

        Args:
            image_domain_scale: an isotropic (if float) or anisotropic (if tuple of floats) scaling of the
                                full image domain to a scaled image domain (e.g., to account for up-/downsampling).
                                Resulting scaled image resolution needs to be integer if no explicit 'new_resolution' is provided.
            image_domain_offset: an offset of the _scaled_ image domain (e.g., to account for cropping).
            new_resolution: an optional new resolution to set (if None, the full scaled resolution is used).

        Returns:
            a transformed version of the pinhole-family camera model parameters
        """

        # Get scale factors for each image domain dimension
        image_domain_scale_factors: np.ndarray
        if isinstance(image_domain_scale, tuple):
            image_domain_scale_factors = np.array(image_domain_scale, dtype=np.float32)
        else:
            image_domain_scale_factors = np.array([image_domain_scale, image_domain_scale], dtype=np.float32)

        # Use new resolution if provided
        resolution: np.ndarray
        if new_resolution is not None:
            resolution = np.array(new_resolution, dtype=np.uint64)

        # Otherwise make sure the scaled resolution is integer
        else:
            resolution = self.resolution * image_domain_scale_factors
            if not all([r.is_integer() for r in resolution]):
                raise ValueError("Resolution must be integer after scaling")

        return dataclasses.replace(
            self,
            resolution=resolution.astype(np.uint64),
            principal_point=self.principal_point * image_domain_scale_factors
            - np.array(image_domain_offset, dtype=np.float32),
            focal_length=self.focal_length * image_domain_scale_factors,
        )


@register_camera_model_parameters
@dataclass
class IdealPinholeCameraModelParameters(PinholeCameraModelParameters):
    """Represents an ideal (distortion-free) pinhole camera

    An ideal pinhole maps normalized camera coordinates directly to image coordinates
    via ``focal_length`` and ``principal_point`` with no lens distortion. It is the most
    efficient camera model and the natural target for rectification.
    """

    @staticmethod
    def type() -> str:
        """Returns a string-identifier of the camera model"""
        return "ideal-pinhole"

    def fov(self) -> np.ndarray:
        """Per-axis full field-of-view angles ``[fov_x, fov_y]`` [rad] of this ideal pinhole

        The pinhole maps angle to pixel distance as ``r = f * tan(theta)``, so the full
        field of view to the farthest image border along each axis is
        ``2 * atan(half_extent / focal)``.
        """
        half_extent = IdealPinholeCameraModelParameters._max_corner_half_extent(self.resolution, self.principal_point)
        return IdealPinholeCameraModelParameters._fov_for_focal(half_extent, self.focal_length)

    @staticmethod
    def natural_fov(source: CameraModelParameters) -> np.ndarray:
        """Per-axis full field-of-view angles ``[fov_x, fov_y]`` [rad] of ``source``'s ideal pinhole

        This is the field of view of the (paraxial) ideal pinhole that
        :meth:`from_source` produces by default (``target_fov=None``). It is the natural
        value to scale when choosing a ``target_fov`` (e.g. ``0.8 * natural_fov(source)``
        to narrow, ``1.2 * ...`` to widen). May be ``>= pi`` for wide fisheye /
        omnidirectional cameras, in which case :meth:`from_source` requires an explicit
        feasible ``target_fov``.

        Args:
            source: the source camera model parameters to convert.

        Returns:
            per-axis full field-of-view angles [rad] (float, ``[2,]``).
        """
        geometry = source.paraxial_pinhole_geometry()
        half_extent = IdealPinholeCameraModelParameters._max_corner_half_extent(
            geometry.resolution, geometry.principal_point
        )
        return IdealPinholeCameraModelParameters._fov_for_focal(half_extent, geometry.focal_length)

    @staticmethod
    def from_source(
        source: CameraModelParameters,
        target_fov: Union[float, np.ndarray, None] = None,
    ) -> IdealPinholeCameraModelParameters:
        """Construct an ideal (distortion-free) pinhole approximating ``source``

        The source camera's paraxial pinhole geometry (focal length, principal point,
        resolution) is extracted and an ideal pinhole is assembled. The angular extent
        is controlled by ``target_fov`` (full field-of-view angles [rad]):

        * ``None``: use the source's natural per-axis field of view (:meth:`natural_fov`).
        * ``float``: an isotropic target full field of view, preserving the source
          focal-length aspect ratio (the most binding axis lands exactly at this value).
        * ``np.ndarray`` ``[2,]``: per-axis target full field of view ``[fov_x, fov_y]``;
          ``from_source(source, target_fov=natural_fov(source))`` reproduces the default.

        ``target_fov`` selects *which rays* the pinhole covers (the angular extent), not a
        magnification: because a pinhole maps angle to pixel distance as
        ``r = f * tan(theta)``, different values yield genuinely different views (the
        periphery stretches increasingly for wider fields of view; the optical axis stays
        fixed). Widening past the source's captured field of view is allowed and yields
        invalid (out-of-source) regions when rectifying.

        Args:
            source: the source camera model parameters to convert. Supported types are
                    F-Theta, OpenCV pinhole, OpenCV fisheye and ideal pinhole.
            target_fov: optional target full field-of-view angle(s) [rad] (see above).

        Returns:
            ideal pinhole camera model parameters approximating ``source``.

        Raises:
            TypeError: if ``source`` is of an unsupported camera model type.
            ValueError: if the resulting field of view cannot be represented by a pinhole
                        (any axis at or beyond 180 degrees), or ``target_fov`` is invalid.
        """
        geometry = source.paraxial_pinhole_geometry()
        paraxial_focal, principal_point, resolution = (
            geometry.focal_length,
            geometry.principal_point,
            geometry.resolution,
        )
        half_extent = IdealPinholeCameraModelParameters._max_corner_half_extent(resolution, principal_point)

        # Resolve target_fov to the per-axis focal length (all float32):
        # - None: the source's paraxial focal (preserves its exact aspect ratio).
        # - scalar: scale the paraxial focal by a single factor so the binding (widest)
        #   axis reaches the requested field of view, preserving the focal aspect ratio.
        # - array: a per-axis field of view, converted to a per-axis focal.
        if target_fov is None:
            focal_length = paraxial_focal
        elif isinstance(target_fov, (int, float)):
            IdealPinholeCameraModelParameters._assert_fov_in_range(np.full(2, float(target_fov), dtype=np.float32))
            focal_at_target = half_extent / np.float32(math.tan(float(target_fov) / 2.0))
            focal_length = paraxial_focal * np.float32((focal_at_target / paraxial_focal).max())
        else:
            fov = np.asarray(target_fov, dtype=np.float32)
            if fov.shape != (2,):
                raise ValueError(f"target_fov array must have shape (2,), got {fov.shape}")
            IdealPinholeCameraModelParameters._assert_fov_in_range(fov)
            focal_length = half_extent / np.tan(fov / 2.0)

        # A pinhole focal always yields a representable (< 180 deg) field of view, so the
        # only infeasible cases are the explicit target_fov ranges checked above.

        return IdealPinholeCameraModelParameters(
            resolution=resolution,
            shutter_type=source.shutter_type,
            principal_point=principal_point,
            focal_length=focal_length.astype(np.float32),
        )

    @staticmethod
    def _max_corner_half_extent(resolution: np.ndarray, principal_point: np.ndarray) -> np.ndarray:
        """Largest half-extent from the principal point to an image border per axis [px] ([2,])"""
        # resolution is integer (uint64); cast to the float principal-point dtype before subtracting
        return np.maximum(principal_point, resolution.astype(principal_point.dtype) - principal_point)

    @staticmethod
    def _fov_for_focal(half_extent: np.ndarray, focal: np.ndarray) -> np.ndarray:
        """Per-axis full field of view ``2 * atan(half_extent / focal)`` [rad] (float32, ``[2,]``)"""
        return (2.0 * np.arctan2(half_extent, focal)).astype(np.float32)

    @staticmethod
    def _assert_fov_in_range(fov: np.ndarray) -> None:
        """Assert all per-axis full field-of-view angles [rad] are in ``(0, pi)``"""
        if not np.all((0.0 < fov) & (fov < math.pi)):
            raise ValueError(
                "Field of view "
                f"({[round(math.degrees(float(f)), 1) for f in np.atleast_1d(fov)]} deg) "
                "cannot be represented by an ideal pinhole (each axis must be in (0, 180) deg)"
            )


@register_camera_model_parameters
@dataclass
class OpenCVPinholeCameraModelParameters(PinholeCameraModelParameters):
    """Represents Pinhole-specific (OpenCV-like) camera model parameters"""

    radial_coeffs: np.ndarray = util.numpy_array_field(
        np.float32
    )  #: Radial distortion coefficients ``[k1,k2,k3,k4,k5,k6]`` parameterizing the rational radial distortion factor :math:`\frac{1 + k_1r^2 + k_2r^4 + k_3r^6}{1 + k_4r^2 + k_5r^4 + k_6r^6}` for squared norms :math:`r^2` of normalized camera coordinates (float32, [6,])
    tangential_coeffs: np.ndarray = util.numpy_array_field(
        np.float32, default=np.zeros(2, dtype=np.float32)
    )  #: Tangential distortion coefficients ``[p1,p2]`` parameterizing the tangential distortion components :math:`\begin{bmatrix} 2p_1x'y' + p_2 \left(r^2 + 2{x'}^2 \right) \\ p_1 \left(r^2 + 2{y'}^2 \right) + 2p_2x'y' \end{bmatrix}` for normalized camera coordinates :math:`\begin{bmatrix} x' \\ y' \end{bmatrix}` (float32, [2,], defaults to zeros if absent; always serialized)
    thin_prism_coeffs: np.ndarray = util.numpy_array_field(
        np.float32, default=np.zeros(4, dtype=np.float32)
    )  #: Thins prism distortion coefficients ``[s1,s2,s3,s4]`` parameterizing the thin prism distortion components :math:`\begin{bmatrix} s_1r^2 + s_2r^4 \\ s_3r^2 + s_4r^4 \end{bmatrix}` for squared norms :math:`r^2` of normalized camera coordinates (float32, [4,], defaults to zeros if absent; always serialized)

    @staticmethod
    def type() -> str:
        """Returns a string-identifier of the camera model"""
        return "opencv-pinhole"

    @property
    def has_tangential_distortion(self) -> bool:
        """Whether any tangential distortion coefficient is non-zero"""
        return bool(np.any(self.tangential_coeffs != 0))

    @property
    def has_thin_prism_distortion(self) -> bool:
        """Whether any thin-prism distortion coefficient is non-zero"""
        return bool(np.any(self.thin_prism_coeffs != 0))

    def __post_init__(self) -> None:
        # Sanity checks (principal_point / focal_length are checked by the base)
        super().__post_init__()

        if self.radial_coeffs.shape != (6,):
            raise ValueError(f"radial_coeffs must have shape (6,), got shape {np.shape(self.radial_coeffs)}")
        if self.radial_coeffs.dtype != np.dtype("float32"):
            raise ValueError(f"radial_coeffs must be of dtype float32, got {self.radial_coeffs.dtype}")

        if self.tangential_coeffs.shape != (2,):
            raise ValueError(f"tangential_coeffs must have shape (2,), got shape {np.shape(self.tangential_coeffs)}")
        if self.tangential_coeffs.dtype != np.dtype("float32"):
            raise ValueError(f"tangential_coeffs must be of dtype float32, got {self.tangential_coeffs.dtype}")

        if self.thin_prism_coeffs.shape != (4,):
            raise ValueError(f"thin_prism_coeffs must have shape (4,), got shape {np.shape(self.thin_prism_coeffs)}")
        if self.thin_prism_coeffs.dtype != np.dtype("float32"):
            raise ValueError(f"thin_prism_coeffs must be of dtype float32, got {self.thin_prism_coeffs.dtype}")

    @property
    def is_distortion_free(self) -> bool:
        """Whether this OpenCV pinhole is free of any distortion

        ``True`` iff all radial, tangential and thin-prism coefficients are zero and no
        external distortion is attached. A distortion-free OpenCV pinhole is equivalent
        to an ideal pinhole (see :meth:`IdealPinholeCameraModelParameters.from_source`).
        """
        return (
            self.external_distortion_parameters is None
            and not np.any(self.radial_coeffs)
            and not self.has_tangential_distortion
            and not self.has_thin_prism_distortion
        )

    @staticmethod
    def compute_max_normalized_radius_squared(radial_coeffs: np.ndarray) -> float:
        """Computes the largest squared radius of normalized coordinates up to which the radial distortion is valid

        With ``s = r^2`` the squared radius of the normalized coordinates ``(x/z, y/z)`` and ``d(s) = N(s) / D(s)``
        the rational radial distortion factor (``N(s) = 1 + k1 s + k2 s^2 + k3 s^3``,
        ``D(s) = 1 + k4 s + k5 s^2 + k6 s^3``), the distorted radius ``r d(s)`` is a one-to-one function of the
        radius ``r`` up to its first extremum (beyond it, distinct rays project to the same image points). The bound
        is the smallest positive root of either the derivative of the distorted radius (whose sign is the one of the
        polynomial ``N D + 2 s (N' D - N D')``) or of ``D`` (a pole of the distortion factor), and ``math.inf`` if
        the distortion has neither.

        Only the radial distortion is taken into account (tangential and thin-prism distortions are not).

        Args:
            radial_coeffs: the radial distortion coefficients ``[k1, k2, k3, k4, k5, k6]``

        Returns:
            the exclusive bound on the squared radius of the normalized coordinates of valid camera rays
        """
        k = np.asarray(radial_coeffs, dtype=np.float64).reshape(6)

        numerator = np.array([1.0, k[0], k[1], k[2]])
        denominator = np.array([1.0, k[3], k[4], k[5]])
        derivative = np_polynomial.polyadd(
            np_polynomial.polymul(numerator, denominator),
            np_polynomial.polymulx(
                2.0
                * np_polynomial.polysub(
                    np_polynomial.polymul(np_polynomial.polyder(numerator), denominator),
                    np_polynomial.polymul(numerator, np_polynomial.polyder(denominator)),
                )
            ),
        )

        max_r2 = math.inf
        for polynomial in (derivative, denominator):
            polynomial = np.trim_zeros(polynomial, "b")
            if len(polynomial) < 2:
                continue  # constant (both are 1 at s = 0), no root
            for root in np_polynomial.polyroots(polynomial):
                # (multiple roots, e.g., where the derivative only touches zero, are computed as nearly real pairs)
                if root.real > 0.0 and abs(root.imag) <= 1e-6 * abs(root):
                    max_r2 = min(max_r2, float(root.real))
        return max_r2


@register_camera_model_parameters
@dataclass
class OpenCVFisheyeCameraModelParameters(CameraModelParameters):
    """Represents Fisheye-specific (OpenCV-like) camera model parameters"""

    principal_point: np.ndarray = util.numpy_array_field(
        np.float32
    )  #: U and v coordinate of the principal point, following the :ref:`image coordinate conventions <image_coordinate_conventions>` (float32, [2,])
    focal_length: np.ndarray = util.numpy_array_field(
        np.float32
    )  #: Focal lengths in u and v direction, resp., mapping (distorted) normalized camera coordinates to image coordinates relative to the principal point (float32, [2,])
    radial_coeffs: np.ndarray = util.numpy_array_field(
        np.float32
    )  #: Radial distortion coefficients `radial_coeffs` represent OpenCV-like ``[k1,k2,k3,k4]`` coefficients to parameterize the
    #  fisheye distortion polynomial as :math:`\theta(1 + k_1\theta^2 + k_2\theta^4 + k_3\theta^6 + k_4\theta^8)`
    #  for extrinsic camera ray angles :math:`\theta` with the principal direction (float32, [4,])
    max_angle: float = 0.0  #: Maximal extrinsic ray angle [rad] with the principal direction (float32)

    def paraxial_pinhole_geometry(self) -> ParaxialPinholeGeometry:
        """The model's own focal length and principal point, already in image coordinates"""
        return ParaxialPinholeGeometry(self.focal_length, self.principal_point, self.resolution)

    @staticmethod
    def type() -> str:
        """Returns a string-identifier of the camera model"""
        return "opencv-fisheye"

    def __post_init__(self) -> None:
        # Sanity checks
        super().__post_init__()
        if self.principal_point.shape != (2,):
            raise ValueError(f"principal_point must have shape (2,), got shape {np.shape(self.principal_point)}")
        if self.principal_point.dtype != np.dtype("float32"):
            raise ValueError(f"principal_point must be of dtype float32, got {self.principal_point.dtype}")

        if self.focal_length.shape != (2,):
            raise ValueError(f"focal_length must have shape (2,), got shape {np.shape(self.focal_length)}")
        if self.focal_length.dtype != np.dtype("float32"):
            raise ValueError(f"focal_length must be of dtype float32, got {self.focal_length.dtype}")
        if not (self.focal_length[0] > 0.0 and self.focal_length[1] > 0.0):
            raise ValueError(f"focal_length must be positive, got {self.focal_length}")

        if self.radial_coeffs.shape != (4,):
            raise ValueError(f"radial_coeffs must have shape (4,), got shape {np.shape(self.radial_coeffs)}")
        if self.radial_coeffs.dtype != np.dtype("float32"):
            raise ValueError(f"radial_coeffs must be of dtype float32, got {self.radial_coeffs.dtype}")

        if not self.max_angle > 0.0:
            raise ValueError(f"max_angle must be positive, got {self.max_angle}")

    def transform(
        self,
        image_domain_scale: Union[float, Tuple[float, float]],
        image_domain_offset: Tuple[float, float] = (0.0, 0.0),
        new_resolution: Optional[Tuple[int, int]] = None,
    ) -> Self:
        """
        Applies a transformation to OpenCV fisheye camera model parameter

        Args:
            image_domain_scale: an isotropic (if float) or anisotropic (if tuple of floats) scaling of the
                                full image domain to a scaled image domain (e.g., to account for up-/downsampling).
                                Resulting scaled image resolution needs to be integer if no explicit 'new_resolution' is provided.
            image_domain_offset: an offset of the _scaled_ image domain (e.g., to account for cropping).
            new_resolution: an optional new resolution to set (if None, the full scaled resolution is used).

        Returns:
            a transformed version of the OpenCV fisheye camera model parameters
        """

        # Get scale factors for each image domain dimension
        image_domain_scale_factors: np.ndarray
        if isinstance(image_domain_scale, tuple):
            image_domain_scale_factors = np.array(image_domain_scale, dtype=np.float32)
        else:
            image_domain_scale_factors = np.array([image_domain_scale, image_domain_scale], dtype=np.float32)

        # Use new resolution if provided
        resolution: np.ndarray
        if new_resolution is not None:
            resolution = np.array(new_resolution, dtype=np.uint64)

        # Otherwise make sure the scaled resolution is integer
        else:
            resolution = self.resolution * image_domain_scale_factors
            if not all([r.is_integer() for r in resolution]):
                raise ValueError("Resolution must be integer after scaling")

        return dataclasses.replace(
            self,
            resolution=resolution.astype(np.uint64),
            principal_point=self.principal_point * image_domain_scale_factors
            - np.array(image_domain_offset, dtype=np.float32),
            focal_length=self.focal_length * image_domain_scale_factors,
        )

    @staticmethod
    def compute_max_angle(
        resolution: np.ndarray,
        focal_length: np.ndarray,
        principal_point: np.ndarray,
        radial_coeffs: np.ndarray,
    ) -> float:
        """Estimate ``max_angle`` from the farthest image corner, respecting
        monotonicity of the forward polynomial.

        Finds the largest angle *theta* such that the OpenCV fisheye forward
        distortion model

        .. math::
            r(\\theta) = \\theta\\,(1 + k_1\\theta^2 + k_2\\theta^4 + k_3\\theta^6 + k_4\\theta^8)

        is monotonically increasing (i.e. :math:`r'(\\theta) > 0`) and
        :math:`r(\\theta)` does not exceed the normalised pixel distance of
        the farthest image corner.

        Parameters
        ----------
        resolution : np.ndarray
            Image resolution ``[width, height]`` (uint64 or int, ``[2,]``).
        focal_length : np.ndarray
            Focal lengths ``[fu, fv]`` (float32, ``[2,]``).
        principal_point : np.ndarray
            Principal point ``[cu, cv]`` (float32, ``[2,]``).
        radial_coeffs : np.ndarray
            Fisheye radial distortion coefficients ``[k1, k2, k3, k4]``
            (float32, ``[4,]``).

        Returns
        -------
        float
            Maximum angle in radians.
        """
        # Normalised distance from principal point to each image corner
        corners = np.array(
            [[0, 0], [resolution[0], 0], [0, resolution[1]], [resolution[0], resolution[1]]],
            dtype=np.float64,
        )
        normalised = (corners - principal_point) / focal_length
        max_r: float = float(np.max(np.linalg.norm(normalised, axis=1)))

        # Forward polynomial r(theta) = theta + k1*theta^3 + k2*theta^5 + k3*theta^7 + k4*theta^9
        # Coefficients in standard form: [0, 1, 0, k1, 0, k2, 0, k3, 0, k4]
        k = radial_coeffs
        fw_poly = np.array([0.0, 1.0, 0.0, k[0], 0.0, k[1], 0.0, k[2], 0.0, k[3]])

        return util.compute_max_angle_with_monotonicity(fw_poly, max_r)


# Represents the collection of all concrete camera model parameter type
ConcreteCameraModelParametersUnion = Union[
    FThetaCameraModelParameters,
    IdealPinholeCameraModelParameters,
    OpenCVPinholeCameraModelParameters,
    OpenCVFisheyeCameraModelParameters,
]


def encode_camera_model_parameters(camera_model_parameters: CameraModelParameters) -> Dict:
    """Encodes camera intrinsic model parameters to serializable model-typed dictionary"""

    encoded = {
        "camera_model_type": camera_model_parameters.type(),
        "camera_model_parameters": camera_model_parameters.to_dict(),
    }

    # The type also travels inside the serialized parameters (see EXTERNAL_DISTORTION_TYPE_KEY).
    # It is kept here as well so that readers predating the nested tag keep resolving the concrete
    # type; drop this once no such reader remains.
    if camera_model_parameters.external_distortion_parameters:
        encoded[EXTERNAL_DISTORTION_TYPE_KEY] = camera_model_parameters.external_distortion_parameters.type()

    return encoded


def decode_camera_model_parameters(encoded_parameters: Mapping) -> CameraModelParameters:
    """Decodes model-typed dictionary parameters specific to the camera's intrinsic model"""

    camera_model_type = encoded_parameters["camera_model_type"]

    # Copy as we might modify the dictionary in place
    camera_model_parameters = encoded_parameters["camera_model_parameters"].copy()

    # Older payloads carry the external distortion type beside the camera parameters rather than
    # inside them; move it into the nested object so the field's own decoder can dispatch on it.
    # Payloads written since then already carry it inside and need nothing here.
    external_distortion_type: Optional[str] = encoded_parameters.get(EXTERNAL_DISTORTION_TYPE_KEY)
    nested_distortion = camera_model_parameters.get("external_distortion_parameters")
    if external_distortion_type is not None and isinstance(nested_distortion, Mapping):
        if external_distortion_type not in _EXTERNAL_DISTORTION_PARAMETERS_BY_TYPE:
            raise ValueError(f"Unknown external distortion type: {external_distortion_type}")
        camera_model_parameters["external_distortion_parameters"] = {
            **nested_distortion,
            EXTERNAL_DISTORTION_TYPE_KEY: external_distortion_type,
        }

    # Resolve through the registry, so a model registered out of tree reads back like an in-tree
    # one. Identifiers retired by a rename are mapped first.
    resolved_type = _LEGACY_CAMERA_MODEL_TYPE_ALIASES.get(camera_model_type, camera_model_type)
    parameters_class = _CAMERA_MODEL_PARAMETERS_BY_TYPE.get(resolved_type)
    if parameters_class is None:
        raise ValueError(f"Unknown camera model type: {camera_model_type}")
    return parameters_class.from_dict(camera_model_parameters)


@dataclass()
class LidarModelParameters(dataclasses_json.DataClassJsonMixin, ABC):
    """Represents parameters common to all lidar models

    The JSON (de)serialization interface (:meth:`to_dict` / :meth:`from_dict`) is provided by
    :class:`dataclasses_json.DataClassJsonMixin` on this base, so that code operating on the
    abstract type can serialize parameters without narrowing to a concrete model first.
    """

    @abstractmethod
    def get_vertical_fov(self, dtype: "npt.DTypeLike" = np.float32) -> util.FOV:
        """The lidar's vertical field of view, in the requested dtype precision

        Every lidar has a vertical and a horizontal field of view, whatever its scanning design, so
        both are declared here rather than on the one concrete model that happens to implement them
        today. A model derives them from whatever it stores: elevations and azimuths for a
        structured spinning lidar, something else entirely for a flash or solid-state one.
        """

    @abstractmethod
    def get_horizontal_fov(self, dtype: "npt.DTypeLike" = np.float32) -> util.FOV:
        """The lidar's horizontal field of view, in the requested dtype precision

        See :meth:`get_vertical_fov`. A model that spins through a full revolution reports a span of
        ``2 * pi``.
        """

    @staticmethod
    @abstractmethod
    def type() -> str:
        """Returns a string-identifier of the lidar

        Concrete subclasses must provide their own stable identifier; it keys the serialized
        representation (see :func:`encode_lidar_model_parameters`) and the deserialization registry.
        """

    def __post_init__(self) -> None:
        # `ABC` alone does not prevent instantiation when a class declares no abstract method, and
        # `type()` is deliberately non-abstract here so that out-of-tree subclasses stay
        # instantiable. Guard the base explicitly: `dataclasses_json` constructs whatever type a
        # field is annotated with, so an abstract annotation would otherwise yield a silently
        # useless base instance instead of a concrete model's parameters. (TypeError, as for any abstract class:
        # this is a programming error, not an invalid value.)
        if type(self) is LidarModelParameters:
            raise TypeError("LidarModelParameters is abstract; instantiate a concrete lidar model's parameters")


LidarModelParametersT = TypeVar("LidarModelParametersT", bound="LidarModelParameters")


@dataclass()
class SpinningLidarModelParameters(LidarModelParameters):
    """Represents parameters common to all spinning lidar models"""

    spinning_frequency_hz: float  # spinning frequency / frames per second [Hz]

    spinning_direction: Literal[
        "cw", "ccw"
    ]  # direction of spinning, either clockwise (cw) or counter-clockwise (ccw) [around z axis]

    def __post_init__(self) -> None:
        # Sanity checks
        if not self.spinning_frequency_hz > 0.0:
            raise ValueError(f"spinning_frequency_hz must be positive, got {self.spinning_frequency_hz}")
        if self.spinning_direction not in ["cw", "ccw"]:
            raise ValueError(f"spinning_direction must be 'cw' or 'ccw', got {self.spinning_direction!r}")


@dataclass()
class StructuredSpinningLidarModelParameters(SpinningLidarModelParameters):
    """Represents parameters for a structured spinning lidar model.

    A structured lidar model consists of a fixed number of rows x columns point measurements per frame
    """

    n_rows: int  # number of rows
    n_columns: int  # number of columns

    def __post_init__(self) -> None:
        # Sanity checks
        if not self.n_rows > 0:
            raise ValueError(f"n_rows must be positive, got {self.n_rows}")
        if not self.n_columns > 0:
            raise ValueError(f"n_columns must be positive, got {self.n_columns}")


@register_lidar_model_parameters
@dataclass()
class RowOffsetStructuredSpinningLidarModelParameters(StructuredSpinningLidarModelParameters):
    """Represents parameters for a structured spinning lidar model that is using a per-row azimuth-offset (compatible with, e.g., Hesai P128 sensors)"""

    # elevation angles
    row_elevations_rad: np.ndarray = util.numpy_array_field(
        np.float32
    )  # elevation angle of each row, constant for each column [clockwise around y axis, relative to x axis] [(Nrows,) radians]

    # azimuth angles
    column_azimuths_rad: np.ndarray = util.numpy_array_field(
        np.float32
    )  # azimuth angle of each column, starting at first element of the spin [clockwise / counter-clockwise around z axis depending on sensors spin direction, relative to x axis] [(Ncolumns,) radians]
    row_azimuth_offsets_rad: np.ndarray = util.numpy_array_field(
        np.float32
    )  # azimuth angle offsets for each row (optional, can be zero if no row offsets) [around z axis, relative to x axis] [(Nrows,) radians]

    def __post_init__(self) -> None:
        # Sanity checks

        if self.row_elevations_rad.dtype != np.float32:
            raise ValueError(f"row_elevations_rad must be of dtype float32, got {self.row_elevations_rad.dtype}")
        if self.row_elevations_rad.shape != (self.n_rows,):
            raise ValueError(
                f"row_elevations_rad must have shape {(self.n_rows,)}, got shape {np.shape(self.row_elevations_rad)}"
            )
        if self.row_azimuth_offsets_rad.dtype != np.float32:
            raise ValueError(
                f"row_azimuth_offsets_rad must be of dtype float32, got {self.row_azimuth_offsets_rad.dtype}"
            )
        if self.row_azimuth_offsets_rad.shape != (self.n_rows,):
            raise ValueError(
                f"row_azimuth_offsets_rad must have shape {(self.n_rows,)}, got shape {np.shape(self.row_azimuth_offsets_rad)}"
            )
        if self.column_azimuths_rad.dtype != np.float32:
            raise ValueError(f"column_azimuths_rad must be of dtype float32, got {self.column_azimuths_rad.dtype}")
        if self.column_azimuths_rad.shape != (self.n_columns,):
            raise ValueError(
                f"column_azimuths_rad must have shape {(self.n_columns,)}, got shape {np.shape(self.column_azimuths_rad)}"
            )

        # Check elevation angles are sorted consistently
        relative_row_elevations_rad = util.relative_angle(self.row_elevations_rad[0], self.row_elevations_rad, "cw")
        if not np.all(np.diff(relative_row_elevations_rad.relative_angle_rad) > 0):
            raise ValueError("Row elevation angles must be sorted in descending order (cw)")
        if not np.all(~relative_row_elevations_rad.wrap_around_flag):
            raise ValueError("Row elevation angles must not wrap around the start element")

        # Check order of column azimuth angles is consistent with spinning direction
        relative_column_azimuths_rad = util.relative_angle(
            self.column_azimuths_rad[0], self.column_azimuths_rad, self.spinning_direction
        )
        if not np.all(np.diff(relative_column_azimuths_rad.relative_angle_rad) > 0):
            raise ValueError(
                "Column azimuth angles must be sorted in the spinning direction so the diff between relative angles of consecutive columns should always be positive"
            )
        if not np.all(~relative_column_azimuths_rad.wrap_around_flag):
            raise ValueError("Column azimuth angles (without offsets) must not wrap around the start element")

    @staticmethod
    def type() -> str:
        """Returns a string-identifier of the lidar model"""
        return "row-offset-spinning"

    def get_vertical_fov(self, dtype: "npt.DTypeLike" = np.float32) -> util.FOV:
        """Returns the vertical field-of-view of the lidar model (starting at first element) in the requested dtype precision"""

        start_rad = self.row_elevations_rad[0].astype(dtype).item()
        span_rad = util.relative_angle(
            start_rad, self.row_elevations_rad.astype(dtype)[-1], "cw"
        ).relative_angle_rad.item()

        return util.FOV(start_rad=start_rad, span_rad=span_rad, direction="cw")

    def get_horizontal_fov(self, dtype: "npt.DTypeLike" = np.float32) -> util.FOV:
        """Returns the horizontal field-of-view of the lidar model (starting at first element) in the requested dtype precision"""

        # Reconstruct first and last (wrapped) element azimuths once to obtain FoV bounds
        azimuths_rad = (
            self.column_azimuths_rad.astype(dtype)[None, [0, self.n_columns - 1]]
            + self.row_azimuth_offsets_rad.astype(dtype)[:, None]
        )

        # Determine extremum in first element
        if self.spinning_direction == "ccw":
            start_rad = azimuths_rad[:, 0].min().item()
        else:
            start_rad = azimuths_rad[:, 0].max().item()

        # Check if the azimuth angles of last element wrap around over the start element
        span = util.relative_angle(start_rad, azimuths_rad[:, -1], self.spinning_direction)
        if np.any(span.wrap_around_flag):
            span_rad = 2 * np.pi
        else:
            span_rad = span.relative_angle_rad.max().item()

        return util.FOV(start_rad=start_rad, span_rad=span_rad, direction=self.spinning_direction)


# Represents the collection of all concrete lidar model parameter type
ConcreteLidarModelParametersUnion = Union[RowOffsetStructuredSpinningLidarModelParameters]


def encode_lidar_model_parameters(lidar_model_parameters: LidarModelParameters) -> Dict:
    """Encodes lidar intrinsic model parameters to serializable model-typed dictionary"""

    encoded = {
        "lidar_model_type": lidar_model_parameters.type(),
        "lidar_model_parameters": lidar_model_parameters.to_dict(),
    }

    return encoded


def decode_lidar_model_parameters(encoded_parameters: Mapping) -> LidarModelParameters:
    """Decodes model-typed dictionary parameters specific to the lidars's intrinsic model"""

    lidar_model_type = encoded_parameters["lidar_model_type"]

    # Resolve through the registry, as the camera side does
    parameters_class = _LIDAR_MODEL_PARAMETERS_BY_TYPE.get(lidar_model_type)
    if parameters_class is None:
        raise ValueError(f"Unknown lidar model type: {lidar_model_type}")
    return parameters_class.from_dict(encoded_parameters["lidar_model_parameters"])


@dataclass
class BBox3(dataclasses_json.DataClassJsonMixin):
    """Parameters of a 3D bounding-box"""

    centroid: Tuple[
        float, float, float
    ]  #: Coordinates [meters] of the bounding-box's centroid in the frame of reference
    dim: Tuple[float, float, float]  #: Extents [meters] of the local bounding-box dimensions in its local frame
    rot: Tuple[
        float, float, float
    ]  #: 'XYZ' Euler rotation angles [radians] orienting the local bounding-box frame to the frame of reference

    def to_array(self) -> np.ndarray:
        """Convert to convenience single-array representation"""
        return np.array(self.centroid + self.dim + self.rot, dtype=np.float32)

    @classmethod
    def from_array(cls, array: np.ndarray) -> BBox3:
        """Convert from convenience single-array representation"""
        return BBox3(
            centroid=(float(array[0]), float(array[1]), float(array[2])),
            dim=(float(array[3]), float(array[4]), float(array[5])),
            rot=(float(array[6]), float(array[7]), float(array[8])),
        )

    def __post_init__(self) -> None:
        # Sanity checks
        if not isinstance(self.centroid, tuple):
            raise ValueError(f"centroid must be a tuple, got {type(self.centroid).__name__}")
        if not all(isinstance(i, float) for i in self.centroid):
            raise ValueError(f"centroid must contain float values only, got {self.centroid!r}")
        if not isinstance(self.dim, tuple):
            raise ValueError(f"dim must be a tuple, got {type(self.dim).__name__}")
        if not all(isinstance(i, float) for i in self.dim):
            raise ValueError(f"dim must contain float values only, got {self.dim!r}")
        if not isinstance(self.rot, tuple):
            raise ValueError(f"rot must be a tuple, got {type(self.rot).__name__}")
        if not all(isinstance(i, float) for i in self.rot):
            raise ValueError(f"rot must contain float values only, got {self.rot!r}")


# ---------------------------------------------------------------------------
#  Label type system
# ---------------------------------------------------------------------------


@unique
class LabelSource(IntEnum):
    """Enumerates different sources for labels (auto, manual, GT, synthetic etc.)"""

    AUTOLABEL = auto()  #: Label originates from an autolabeling pipeline
    EXTERNAL = auto()  #: Label originates from an unspecified external source, e.g., from third-party processes
    GT_SYNTHETIC = auto()  #: Label originates from a synthetic data simulation and is considered ground-truth
    GT_ANNOTATION = auto()  #: Label originates from manual annotation and is considered ground-truth
    UNKNOWN = -1  #: Unrecognised / fallback source (reader-only)

    @classmethod
    def resolve(cls, name: str) -> LabelSource:
        """Return the member matching *name*, or :py:attr:`UNKNOWN` if unrecognised."""
        try:
            return cls.__members__[name]
        except KeyError:
            return cls.UNKNOWN


@unique
class LabelCategory(IntEnum):
    """High-level category of a label types."""

    DEPTH = 0  #: Distance measures (z-axis, ray, relative)
    FLOW = 1  #: Motion displacement fields (optical, scene)
    SEGMENTATION = 2  #: Classification (semantic, instance, panoptic)
    MASK = 3  #: Binary / multi-level masks
    GEOMETRY = 4  #: Geometric vectors (normals, ray directions)
    MATERIAL = 5  #: Material / surface properties (albedo, roughness)
    FEATURE = 6  #: Feature embeddings (DINOv2, CLIP)
    OTHER = 7  #: Catch-all for uncategorised labels
    UNKNOWN = -1  #: Unrecognised / fallback category (reader-only)

    @classmethod
    def resolve(cls, name: str) -> LabelCategory:
        """Return the member matching *name*, or :py:attr:`UNKNOWN` if unrecognised."""
        try:
            return cls.__members__[name]
        except KeyError:
            return cls.UNKNOWN


@unique
class LabelUnit(IntEnum):
    """Physical unit associated with a label's numeric values."""

    METERS = 0  #: Meters (metric)
    PIXELS = 1  #: Pixel displacement
    UNITLESS = 2  #: Dimensionless quantity (e.g. class IDs, masks)
    UNKNOWN = -1  #: Unrecognised / fallback unit (reader-only)

    @classmethod
    def resolve(cls, name: str) -> LabelUnit:
        """Return the member matching *name*, or :py:attr:`UNKNOWN` if unrecognised."""
        try:
            return cls.__members__[name]
        except KeyError:
            return cls.UNKNOWN


@unique
class LabelEncoding(IntEnum):
    """Describes how the raw label data is stored on disk."""

    RAW = 0  #: Stored as a raw numeric array
    IMAGE_ENCODED = 1  #: Stored as an encoded image (e.g. PNG, JPEG)
    VIDEO_ENCODED = (
        2  #: Stored as the samples of a video, see :attr:`LabelSchema.video` (camera labels component version v2)
    )
    UNKNOWN = -1  #: Unrecognised / fallback encoding (reader-only)

    @classmethod
    def resolve(cls, name: str) -> LabelEncoding:
        """Return the member matching *name*, or :py:attr:`UNKNOWN` if unrecognised."""
        try:
            return cls.__members__[name]
        except KeyError:
            return cls.UNKNOWN


@dataclass(**({"slots": True, "frozen": True} if sys.version_info >= (3, 10) else {"frozen": True}))
class LabelType(dataclasses_json.DataClassJsonMixin):
    """Describes the semantic kind of a label: category + qualifier + unit.

    Well-known combinations are exposed as class-level constants (e.g. ``LabelType.DEPTH_Z_M``).
    Project-specific labels use custom qualifiers with no code changes required.
    """

    category: LabelCategory = util.enum_field(LabelCategory)  #: High-level label family
    qualifier: str = ""  #: Free-form variant identifier (e.g. "z", "optical_forward", "semantic")
    unit: Optional[LabelUnit] = dataclasses.field(
        default=None,
        metadata=dataclasses_json.config(
            encoder=lambda u: u.name if u is not None else None,
            decoder=lambda s: LabelUnit.resolve(s) if s is not None else None,
        ),
    )  #: Physical unit of the label values, if applicable

    def __post_init__(self) -> None:
        # Sanity checks
        if not isinstance(self.category, LabelCategory):
            raise ValueError(f"category must be a LabelCategory, got {type(self.category).__name__}")
        if not isinstance(self.qualifier, str):
            raise ValueError(f"qualifier must be a str, got {type(self.qualifier).__name__}")
        if not self.qualifier:
            raise ValueError("Qualifier should be a non-empty string to avoid confusion with default LabelType")
        if not (self.unit is None or isinstance(self.unit, LabelUnit)):
            raise ValueError(f"unit must be None or a LabelUnit, got {type(self.unit).__name__}")

    # Well-known constants (assigned after class definition)
    DEPTH_Z_M: ClassVar[LabelType]
    DEPTH_RAY_M: ClassVar[LabelType]
    DEPTH_RELATIVE: ClassVar[LabelType]
    FLOW_OPTICAL_FORWARD_PX: ClassVar[LabelType]
    FLOW_OPTICAL_BACKWARD_PX: ClassVar[LabelType]
    FLOW_SCENE_FORWARD_M: ClassVar[LabelType]
    FLOW_SCENE_BACKWARD_M: ClassVar[LabelType]
    SEGMENTATION_SEMANTIC: ClassVar[LabelType]
    SEGMENTATION_INSTANCE: ClassVar[LabelType]
    MASK_BACKGROUND: ClassVar[LabelType]
    MASK_DYNAMIC: ClassVar[LabelType]
    GEOMETRY_NORMAL_CAMERA: ClassVar[LabelType]
    GEOMETRY_NORMAL_WORLD: ClassVar[LabelType]
    GEOMETRY_RAY_DIRECTION: ClassVar[LabelType]


# Well-known LabelType constants (set after class definition)
LabelType.DEPTH_Z_M = LabelType(LabelCategory.DEPTH, "z", LabelUnit.METERS)
LabelType.DEPTH_RAY_M = LabelType(LabelCategory.DEPTH, "ray", LabelUnit.METERS)
LabelType.DEPTH_RELATIVE = LabelType(LabelCategory.DEPTH, "relative", LabelUnit.UNITLESS)
LabelType.FLOW_OPTICAL_FORWARD_PX = LabelType(LabelCategory.FLOW, "optical_forward", LabelUnit.PIXELS)
LabelType.FLOW_OPTICAL_BACKWARD_PX = LabelType(LabelCategory.FLOW, "optical_backward", LabelUnit.PIXELS)
LabelType.FLOW_SCENE_FORWARD_M = LabelType(LabelCategory.FLOW, "scene_forward", LabelUnit.METERS)
LabelType.FLOW_SCENE_BACKWARD_M = LabelType(LabelCategory.FLOW, "scene_backward", LabelUnit.METERS)
LabelType.SEGMENTATION_SEMANTIC = LabelType(LabelCategory.SEGMENTATION, "semantic", LabelUnit.UNITLESS)
LabelType.SEGMENTATION_INSTANCE = LabelType(LabelCategory.SEGMENTATION, "instance", LabelUnit.UNITLESS)
LabelType.MASK_BACKGROUND = LabelType(LabelCategory.MASK, "background", LabelUnit.UNITLESS)
LabelType.MASK_DYNAMIC = LabelType(LabelCategory.MASK, "dynamic", LabelUnit.UNITLESS)
LabelType.GEOMETRY_NORMAL_CAMERA = LabelType(LabelCategory.GEOMETRY, "normal_camera", LabelUnit.UNITLESS)
LabelType.GEOMETRY_NORMAL_WORLD = LabelType(LabelCategory.GEOMETRY, "normal_world", LabelUnit.UNITLESS)
LabelType.GEOMETRY_RAY_DIRECTION = LabelType(LabelCategory.GEOMETRY, "ray_direction", LabelUnit.UNITLESS)


@dataclass(**({"slots": True, "frozen": True} if sys.version_info >= (3, 10) else {"frozen": True}))
class QuantizationParams(dataclasses_json.DataClassJsonMixin):
    """Parameters for de-quantizing stored integer data back to physical values.

    The physical value is recovered as ``value = stored * scale + offset``.
    """

    quantized_dtype: np.dtype = util.dtype_field()  #: Numpy dtype of the quantized on-disk representation
    scale: float = 1.0  #: Multiplicative scale factor
    offset: float = 0.0  #: Additive offset
    intermediate_dtype: np.dtype = dataclasses.field(
        default=np.dtype("float64"),
        metadata=dataclasses_json.config(exclude=lambda _: True),
    )  #: Numpy dtype for intermediate arithmetic during (de-)quantization

    def __post_init__(self) -> None:
        if not np.issubdtype(self.quantized_dtype, np.integer):
            raise ValueError(f"quantized_dtype must be an integer type, got {self.quantized_dtype}")
        if not np.issubdtype(self.intermediate_dtype, np.floating):
            raise ValueError(f"intermediate_dtype must be a floating type, got {self.intermediate_dtype}")


@unique
class VideoLabelValueMappingKind(IntEnum):
    """How the values of labels stored as video (:attr:`LabelEncoding.VIDEO_ENCODED`) map to the integer samples (codes)
    of the video (see :class:`VideoLabelValueMapping`)"""

    LINEAR = 0  #: A constant step: ``t = (v - lo) / (hi - lo)`` (e.g., flow, normals, probabilities, disparity)
    LOG = 1  #: A constant relative step: ``t = ln(v / lo) / ln(hi / lo)``, ``lo > 0`` (e.g., depth)
    INVERSE = 2  #: A constant step of ``1 / v``: ``t = (1/lo - 1/v) / (1/lo - 1/hi)``, ``lo > 0``
    IDENTITY = 3  #: The code is the value (integer labels, e.g., class / instance ids; stored losslessly)
    UNKNOWN = -1  #: Unrecognised / fallback kind (reader-only)

    @classmethod
    def resolve(cls, name: str) -> VideoLabelValueMappingKind:
        """Return the member matching *name*, or :py:attr:`UNKNOWN` if unrecognised."""
        try:
            return cls.__members__[name]
        except KeyError:
            return cls.UNKNOWN


@dataclass(**({"slots": True, "frozen": True} if sys.version_info >= (3, 10) else {"frozen": True}))
class VideoLabelValueMapping(dataclasses_json.DataClassJsonMixin):
    """Maps the values of labels stored as video to integer codes in [0, 2^bits - 1], the samples of the video (all
    channels of a label share the mapping).

    The code of a value ``v`` is ``round(t * (2^bits - 1))`` with ``t`` its position in the range [lo, hi] (see
    :class:`VideoLabelValueMappingKind`). Decoded codes map back to the values of the codes (the quantization step of 12-bit
    LOG mappings of 0.25 to 256 m: 0.17 % of the value). Encoding raises for valid values outside the range (unless
    clipping them is asked for), so the range is required, e.g., ``VideoLabelValueMapping(VideoLabelValueMappingKind.LOG, 12,
    lo=0.25, hi=256.0)``; identity mappings range over ids (the same rule: ids outside [lo, hi] raise unless clipped,
    to lo / hi), by default all codes, [0, 2^bits - 1].
    """

    kind: VideoLabelValueMappingKind = dataclasses.field(
        default=cast(VideoLabelValueMappingKind, None),
        metadata=dataclasses_json.config(encoder=lambda e: e.name, decoder=VideoLabelValueMappingKind.resolve),
    )  #: The kind of the mapping
    bits: int = 12  #: The bit depth of the codes: the bit depth of the video (8, 10 or 12)
    #: The lower end of the range of values (constant per label instance; required except of identity mappings: 0 or
    #: more, default 0)
    lo: Optional[float] = None
    #: The upper end of the range of values (required except of identity mappings: the largest id, at most
    #: 2^bits - 1, the default)
    hi: Optional[float] = None

    def __post_init__(self) -> None:
        if not isinstance(self.kind, VideoLabelValueMappingKind):
            raise ValueError(f"kind must be a VideoLabelValueMappingKind, got {type(self.kind).__name__}")
        if self.kind == VideoLabelValueMappingKind.UNKNOWN:
            # Mappings of newer versions of NCore, as read
            return
        if self.bits not in (8, 10, 12):
            raise ValueError(f"Labels are stored as video samples of 8, 10 or 12 bits, got {self.bits} bits")
        if self.kind == VideoLabelValueMappingKind.IDENTITY:
            # (frozen: the defaults set once, as constructed)
            object.__setattr__(self, "lo", 0.0 if self.lo is None else self.lo)
            object.__setattr__(self, "hi", float((1 << self.bits) - 1) if self.hi is None else self.hi)
        if self.lo is None or self.hi is None:
            raise ValueError(
                f"{self.kind.name} mappings need the range of the values: lo and hi (e.g., VideoLabelValueMapping("
                f"VideoLabelValueMappingKind.{self.kind.name}, {self.bits}, lo=..., hi=...))"
            )
        if not (math.isfinite(self.lo) and math.isfinite(self.hi) and self.lo < self.hi):
            raise ValueError(f"The range of values must be finite with lo < hi, got [{self.lo}, {self.hi}]")
        if self.kind in (VideoLabelValueMappingKind.LOG, VideoLabelValueMappingKind.INVERSE) and not self.lo > 0:
            raise ValueError(f"{self.kind.name} mappings need a positive range, got lo = {self.lo}")
        if self.kind == VideoLabelValueMappingKind.IDENTITY and not (0 <= self.lo and self.hi <= (1 << self.bits) - 1):
            raise ValueError(
                f"IDENTITY mappings of {self.bits} bits map values in [0, {(1 << self.bits) - 1}], got [{self.lo}, "
                f"{self.hi}]"
            )


def _resolve_chroma_format(name: str) -> Optional[ChromaFormat]:
    """The chroma format of its stored name, None if unrecognised (of newer versions of NCore)"""
    return ChromaFormat.__members__.get(name)


@dataclass(**({"slots": True, "frozen": True} if sys.version_info >= (3, 10) else {"frozen": True}))
class VideoLabelEncoding(dataclasses_json.DataClassJsonMixin):
    """The storage of labels stored as video (:attr:`LabelEncoding.VIDEO_ENCODED`, see :attr:`LabelSchema.video`): their
    values mapped to the samples of a video (:attr:`mapping`, :attr:`chroma_format`), and invalid pixels as an exact
    validity mask beside it"""

    mapping: VideoLabelValueMapping  #: How the values map to the samples (codes) of the video
    #: The chroma format of the video (``VideoEncoding.ChromaFormat``, stored by name), how the channels of the labels
    #: are its planes: single-channel labels as the luma of 4:2:0 video with constant mid-grey chroma (``YUV420``, the
    #: default: decoded by GPUs) or of monochrome video (``MONO``); labels of 2 or 3 channels as the Y, U, V planes of
    #: 4:4:4 video (``YUV444``, unused planes mid-grey). None: a chroma format of a newer version of NCore, as read.
    chroma_format: Optional[ChromaFormat] = dataclasses.field(
        default=ChromaFormat.YUV420,
        metadata=dataclasses_json.config(
            encoder=lambda c: c.name if c is not None else None, decoder=_resolve_chroma_format
        ),
    )
    #: Whether the video is lossless (its decoded codes are the codes of the values; verified when encoded). Categorical
    #: labels (segmentation, masks) are lossless.
    lossless: bool = False
    #: Whether frames may have invalid pixels (stored as validity masks); False: all pixels of all frames are valid
    has_mask: bool = False
    #: The value of invalid pixels of reads (None: NaN of float labels, 0 of integer labels), e.g., 0.0 of depth
    #: labels using 0 for invalid depth
    fill_value: Optional[float] = None

    def __post_init__(self) -> None:
        if not isinstance(self.mapping, VideoLabelValueMapping):
            raise ValueError(f"mapping must be a VideoLabelValueMapping, got {type(self.mapping).__name__}")
        if self.chroma_format is not None and not isinstance(self.chroma_format, ChromaFormat):
            raise ValueError(
                f"chroma_format must be a VideoEncoding.ChromaFormat, got {type(self.chroma_format).__name__}"
            )
        if self.chroma_format is ChromaFormat.YUV422:
            raise ValueError("Labels are stored as mono, yuv420 or yuv444 video, not yuv422")

    @property
    def is_known(self) -> bool:
        """Whether the mapping and chroma format are known to this version of NCore (labels of newer versions may not
        be)"""
        return self.mapping.kind != VideoLabelValueMappingKind.UNKNOWN and self.chroma_format is not None


@dataclass(**({"slots": True, "frozen": True} if sys.version_info >= (3, 10) else {"frozen": True}))
class LabelSchema(dataclasses_json.DataClassJsonMixin):
    """Schema describing the dtype, shape, encoding and quantization of a single label layer."""

    dtype: np.dtype = util.dtype_field()  #: Numpy dtype of the label data (after decoding / de-quantization)
    shape_suffix: Tuple[int, ...] = dataclasses.field(
        default=(),
        metadata=dataclasses_json.config(encoder=list, decoder=tuple),
    )  #: Extra dimensions appended to (H, W)
    encoding: LabelEncoding = dataclasses.field(
        default=cast(LabelEncoding, None),
        metadata=dataclasses_json.config(encoder=lambda e: e.name, decoder=LabelEncoding.resolve),
    )  #: How the label data is stored on disk (``LabelEncoding.UNKNOWN``: an encoding of a newer NCore, not readable)
    encoded_format: Optional[str] = (
        None  #: Image format string (e.g. ``"png"``, ``"jpeg"``) when ``encoding == IMAGE_ENCODED``
    )
    quantization: Optional[QuantizationParams] = None  #: Optional quantization parameters
    #: The storage of labels stored as video (``encoding == VIDEO_ENCODED`` only; omitted from the serialized schema if
    #: None)
    video: Optional[VideoLabelEncoding] = dataclasses.field(
        default=None, metadata=dataclasses_json.config(exclude=lambda video: video is None)
    )

    def __post_init__(self) -> None:
        # Sanity checks
        if not isinstance(self.dtype, np.dtype):
            raise ValueError(f"dtype must be a numpy dtype, got {type(self.dtype).__name__}")
        if not (isinstance(self.shape_suffix, tuple) and all(isinstance(i, int) for i in self.shape_suffix)):
            raise ValueError(f"shape_suffix must be a tuple of ints, got {self.shape_suffix!r}")
        if not isinstance(self.encoding, LabelEncoding):
            raise ValueError(f"encoding must be a LabelEncoding, got {type(self.encoding).__name__}")
        if self.encoding == LabelEncoding.UNKNOWN:
            # Schemas of encodings of newer versions of NCore, as read: their fields may be used otherwise
            pass
        elif self.encoding == LabelEncoding.IMAGE_ENCODED:
            if self.encoded_format is None:
                raise ValueError("encoded_format must be provided when encoding is IMAGE_ENCODED")
        else:
            if self.encoded_format is not None:
                raise ValueError("encoded_format should only be provided when encoding is IMAGE_ENCODED")
        if self.quantization is not None:
            if not isinstance(self.quantization, QuantizationParams):
                raise ValueError(f"quantization must be a QuantizationParams, got {type(self.quantization).__name__}")
            if self.encoding not in (LabelEncoding.RAW, LabelEncoding.UNKNOWN):
                raise ValueError("Quantization is only supported for RAW encoding")
        if self.encoding == LabelEncoding.VIDEO_ENCODED:
            self._check_video()
        elif self.video is not None and self.encoding != LabelEncoding.UNKNOWN:
            raise ValueError("video should only be provided when encoding is VIDEO_ENCODED")

    @property
    def channels(self) -> int:
        """The number of channels of the label's values (the product of :attr:`shape_suffix`, 1 for scalar labels)"""
        return math.prod(self.shape_suffix)

    def _check_video(self) -> None:
        """Raises ValueError for schemas of labels stored as video that can't be stored (mappings and planes of newer
        versions of NCore, as read, are accepted)"""
        if not isinstance(self.video, VideoLabelEncoding):
            raise ValueError("video (a VideoLabelEncoding) must be provided when encoding is VIDEO_ENCODED")
        if not self.video.is_known:
            return
        if self.shape_suffix not in ((), (2,), (3,)):
            raise ValueError(
                f"Labels stored as video have 1 to 3 channels, shape_suffix (), (2,) or (3,), got {self.shape_suffix}"
            )
        chroma_format, channels = cast(ChromaFormat, self.video.chroma_format), self.channels
        if channels == 1 and chroma_format == ChromaFormat.YUV444:
            raise ValueError("Single-channel labels are stored as the luma of mono or yuv420 video, not yuv444")
        if channels > 1 and chroma_format != ChromaFormat.YUV444:
            raise ValueError(
                f"Labels of {channels} channels are stored as the planes of yuv444 video, not {chroma_format.value}"
            )
        identity = self.video.mapping.kind == VideoLabelValueMappingKind.IDENTITY
        if identity and not np.issubdtype(self.dtype, np.integer):
            raise ValueError(f"IDENTITY mappings map integer labels, got dtype {self.dtype}")
        if identity and not self.video.lossless:
            raise ValueError("Labels of IDENTITY mappings (ids) are stored losslessly (lossless=True)")
        if not identity and not np.issubdtype(self.dtype, np.floating):
            raise ValueError(f"{self.video.mapping.kind.name} mappings map float labels, got dtype {self.dtype}")


@dataclass
class CuboidTrackObservation(dataclasses_json.DataClassJsonMixin):
    """Individual cuboid track observation relative to a reference frame"""

    track_id: str  #: Unique identifier of the object's track this observation is associated with
    class_id: str  #: String-representation of the labeled class of the object

    timestamp_us: (
        int  #: The timestamp associated with the centroid of the observation (possibly an accurate in-frame time)
    )

    reference_frame_id: str  #: String-identifier of the reference frame (e.g., sensor name)
    reference_frame_timestamp_us: int  #: The timestamp of the reference frame

    bbox3: BBox3  #: Bounding-box coordinates of the object relative to the reference frame's coordinate system

    source: LabelSource = util.enum_field(LabelSource)  #: The source for the current label
    source_version: Optional[str] = (
        None  #: If provided, the unique version ID of the source for the current label (to distinguish between different versions of the same source)
    )

    def transform(
        self,
        target_frame_id: str,
        target_frame_timestamp_us: int,
        pose_graph: PoseGraphInterpolator,
        anchor_frame_id: str = "world",
    ) -> "Self":
        """Transform the observation's bounding box to a different reference frame.

        Args:
            target_frame_id: ID of the target reference frame
            target_frame_timestamp_us: Timestamp of the target reference frame
            pose_graph: PoseGraphInterpolator to perform the evaluation of transformations
            anchor_frame_id: ID of the common anchor frame for transformations (default: "world")

        Returns:
            A CuboidTrackObservation instance with the transformed bounding box and updated reference frame info
        """

        if (
            self.reference_frame_id == target_frame_id
            and self.reference_frame_timestamp_us == target_frame_timestamp_us
        ):
            # Skip transformation if already in correct target frame
            return self

        # Transform observation from reference frame at observation time to target frame at target time via world
        T_reference_world = pose_graph.evaluate_poses(
            self.reference_frame_id,
            anchor_frame_id,
            np.array(self.reference_frame_timestamp_us, dtype=np.uint64),
        )
        T_world_target = pose_graph.evaluate_poses(
            anchor_frame_id,
            target_frame_id,
            np.array(target_frame_timestamp_us, dtype=np.uint64),
        )

        T_reference_target = T_world_target @ T_reference_world

        return replace(
            self,
            bbox3=BBox3.from_array(transform_bbox(self.bbox3.to_array(), T_reference_target)),
            reference_frame_id=target_frame_id,
            reference_frame_timestamp_us=target_frame_timestamp_us,
        )

    def __post_init__(self) -> None:
        # Sanity checks
        if not isinstance(self.track_id, str):
            raise ValueError(f"track_id must be a str, got {type(self.track_id).__name__}")
        if not isinstance(self.class_id, str):
            raise ValueError(f"class_id must be a str, got {type(self.class_id).__name__}")
        if not isinstance(self.reference_frame_id, str):
            raise ValueError(f"reference_frame_id must be a str, got {type(self.reference_frame_id).__name__}")
        if not isinstance(self.reference_frame_timestamp_us, int):
            raise ValueError(
                f"reference_frame_timestamp_us must be an int, got {type(self.reference_frame_timestamp_us).__name__}"
            )
        if not isinstance(self.bbox3, BBox3):
            raise ValueError(f"bbox3 must be a BBox3, got {type(self.bbox3).__name__}")
        if not isinstance(self.timestamp_us, int):
            raise ValueError(f"timestamp_us must be an int, got {type(self.timestamp_us).__name__}")

        if not isinstance(self.source, LabelSource):
            self.source = LabelSource(self.source)
        if self.source not in LabelSource.__members__.values():
            raise ValueError(f"source must be a LabelSource, got {self.source!r}")

        if not isinstance(self.source_version, (type(None), str)):
            raise ValueError(f"source_version must be None or a str, got {type(self.source_version).__name__}")


@unique
class FrameTimepoint(IntEnum):
    """Enumerates special timepoints within a frame (values used to index into buffers)"""

    START = 0  #: Requested timepoint is referencing the start time of the frame
    END = 1  #: Requested timepoint is referencing the end time of the frame


@dataclass(**({"slots": True, "frozen": True} if sys.version_info >= (3, 10) else {"frozen": True}))
class PointCloud:
    """Immutable point cloud with lazy attribute loading and rigid-transform support.

    All points share a single reference frame and timestamp (the snapshot timestamp).
    Per-point timestamps, if available, are stored as a regular ``INVARIANT`` attribute.

    The :meth:`transform` method returns a new :class:`PointCloud` with an accumulated
    rigid transform stored in ``_T_raw_reference``.  The :attr:`xyz` property and
    covariant attributes apply this transform lazily on access.
    """

    # -- nested types -----------------------------------------------------------

    class AttributeTransformType(IntEnum):
        """How an attribute behaves under a rigid transformation."""

        INVARIANT = 0  #: Unchanged (rgb, intensity, confidence, label_id, timestamp_us)
        DIRECTION = 1  #: Rotate only: R @ v (normals, flow directions)
        POINT = 2  #: Full rigid: R @ p + t (secondary xyz positions)

    class CoordinateUnit(IntEnum):
        """Physical unit of the point coordinates."""

        UNITLESS = 0  #: Arbitrary / unknown scale (e.g. SfM reconstruction)
        METERS = 1  #: Metric (meters)

    @dataclass(**({"slots": True, "frozen": True} if sys.version_info >= (3, 10) else {"frozen": True}))
    class Attribute:
        """A lazily-loaded point-cloud attribute together with its transform semantics."""

        loader: Callable[[], "npt.NDArray"]
        transform_type: PointCloud.AttributeTransformType

    # -- fields ----------------------------------------------------------------

    _xyz: "npt.NDArray[np.floating]"
    reference_frame_id: str
    reference_frame_timestamp_us: int
    coordinate_unit: PointCloud.CoordinateUnit
    _attributes: Dict[str, PointCloud.Attribute]
    _T_raw_reference: "Optional[npt.NDArray[np.floating]]" = dataclasses.field(default=None)

    # -- properties ------------------------------------------------------------

    @property
    def points_count(self) -> int:
        """Number of points in the cloud."""
        return int(self._xyz.shape[0])

    @property
    def xyz(self) -> "npt.NDArray":
        """Points in the target reference frame (transform applied lazily)."""
        if self._T_raw_reference is None:
            return self._xyz
        return transform_point_cloud(self._xyz, self._T_raw_reference)

    @property
    def attribute_names(self) -> List[str]:
        """Names of all registered attributes."""
        return list(self._attributes.keys())

    # -- methods ---------------------------------------------------------------

    def has_attribute(self, name: str) -> bool:
        """Returns ``True`` if an attribute with the given *name* is registered."""
        return name in self._attributes

    def get_attribute(self, name: str) -> "npt.NDArray":
        """Load and return an attribute, applying the accumulated transform if applicable.

        Raises:
            KeyError: if *name* does not refer to a known attribute.
        """
        if name not in self._attributes:
            raise KeyError(f"Unknown attribute: {name}")

        attr = self._attributes[name]
        raw: "npt.NDArray" = attr.loader()

        if self._T_raw_reference is None or attr.transform_type == self.AttributeTransformType.INVARIANT:
            return raw

        if attr.transform_type == self.AttributeTransformType.DIRECTION:
            R = self._T_raw_reference[:3, :3]
            return (R @ raw.T).T

        # POINT
        return transform_point_cloud(raw, self._T_raw_reference)

    def get_attribute_transform_type(self, name: str) -> PointCloud.AttributeTransformType:
        """Return the :class:`AttributeTransformType` for *name*.

        Raises:
            KeyError: if *name* does not refer to a known attribute.
        """
        if name not in self._attributes:
            raise KeyError(f"Unknown attribute: {name}")
        return self._attributes[name].transform_type

    def transform(
        self,
        target_frame_id: str,
        target_frame_timestamp_us: int,
        pose_graph: PoseGraphInterpolator,
        anchor_frame_id: str = "world",
    ) -> "PointCloud":
        """Transform this point cloud to a different reference frame.

        Signature is aligned with :meth:`CuboidTrackObservation.transform`.

        The transform is **not** applied eagerly -- it is stored and applied lazily
        when :attr:`xyz` or :meth:`get_attribute` are accessed.

        Args:
            target_frame_id: ID of the target reference frame.
            target_frame_timestamp_us: Timestamp of the target reference frame.
            pose_graph: PoseGraphInterpolator to evaluate transformations.
            anchor_frame_id: ID of the common anchor frame (default: ``"world"``).

        Returns:
            A new PointCloud with updated reference frame and an accumulated lazy transform.
        """
        if (
            self.reference_frame_id == target_frame_id
            and self.reference_frame_timestamp_us == target_frame_timestamp_us
        ):
            return self

        # Compute transform from current reference frame to new target frame
        T_currentref_anchor = pose_graph.evaluate_poses(
            self.reference_frame_id,
            anchor_frame_id,
            np.array(self.reference_frame_timestamp_us, dtype=np.uint64),
        )
        T_anchor_target = pose_graph.evaluate_poses(
            anchor_frame_id,
            target_frame_id,
            np.array(target_frame_timestamp_us, dtype=np.uint64),
        )
        T_currentref_target = T_anchor_target @ T_currentref_anchor

        # Compose with existing accumulated transform: raw -> current_ref -> target
        if self._T_raw_reference is not None:
            T_raw_target = T_currentref_target @ self._T_raw_reference
        else:
            T_raw_target = T_currentref_target

        return PointCloud(
            _xyz=self._xyz,
            reference_frame_id=target_frame_id,
            reference_frame_timestamp_us=target_frame_timestamp_us,
            coordinate_unit=self.coordinate_unit,
            _attributes=self._attributes,
            _T_raw_reference=T_raw_target,
        )


class DLPackArray(Protocol):
    """An array exchangeable via the DLPack protocol (https://dmlc.github.io/dlpack/latest/python_spec.html), e.g., a
    numpy array or a torch tensor, consumed without copies, e.g., via ``torch.from_dlpack()``"""

    @property
    def shape(self) -> Tuple[int, ...]:
        """Returns the shape of the array"""
        ...

    def __dlpack__(self, *, stream: None = None) -> CapsuleType:
        """Exports the array as a DLPack capsule"""
        ...

    def __dlpack_device__(self) -> Tuple[int, int]:
        """Returns the DLPack device type (e.g., 1 for the CPU, 2 for CUDA) and the device index of the array"""
        ...


class LabelTypeDict(TypedDict):
    """Serialized form of :class:`LabelType`"""

    category: str
    qualifier: str
    unit: Optional[str]


class QuantizationParamsDict(TypedDict):
    """Serialized form of :class:`QuantizationParams`"""

    quantized_dtype: str
    scale: float
    offset: float


class VideoLabelValueMappingDict(TypedDict):
    """Serialized form of :class:`VideoLabelValueMapping`"""

    kind: str
    bits: int
    lo: float
    hi: float


class VideoLabelEncodingDict(TypedDict):
    """Serialized form of :class:`VideoLabelEncoding`"""

    mapping: VideoLabelValueMappingDict
    chroma_format: Optional[str]
    lossless: bool
    has_mask: bool
    fill_value: Optional[float]


class LabelSchemaDict(TypedDict):
    """Serialized form of :class:`LabelSchema` (``video``: of labels stored as video only, omitted otherwise)"""

    dtype: str
    shape_suffix: List[int]
    encoding: str
    encoded_format: Optional[str]
    quantization: Optional[QuantizationParamsDict]
    video: NotRequired[VideoLabelEncodingDict]


class CameraLabelDescriptorDict(TypedDict):
    """Serialized form of :class:`CameraLabelDescriptor` (e.g., as stored in camera label components)"""

    camera_id: str
    label_type: LabelTypeDict
    label_schema: LabelSchemaDict
    label_source: str


@dataclass(**({"slots": True, "frozen": True} if sys.version_info >= (3, 10) else {"frozen": True}))
class CameraLabelDescriptor(dataclasses_json.DataClassJsonMixin):
    """Compound descriptor bundling the identity and schema of one camera label instance.

    Passed directly to :class:`CameraLabelsComponent.Writer` to define what it stores.
    The :attr:`default_instance_name` property provides a recommended naming convention.
    """

    camera_id: str
    label_type: LabelType
    label_schema: LabelSchema
    label_source: LabelSource = util.enum_field(LabelSource)

    @property
    def default_instance_name(self) -> str:
        """Recommended instance name: ``category.qualifier@camera_id``."""
        cat = self.label_type.category.name.lower()
        return f"{cat}.{self.label_type.qualifier}@{self.camera_id}"

    #: Caches of decoded label types / schemas used by :meth:`from_dict`. All label components of a sequence
    #: typically share these, and only differ in their camera. ``max_size`` can be tuned (``None``: unbounded,
    #: ``0``: no caching).
    label_type_cache: ClassVar[util.DecodedValueCache[Json, LabelType]] = util.DecodedValueCache(LabelType.from_dict)
    label_schema_cache: ClassVar[util.DecodedValueCache[Json, LabelSchema]] = util.DecodedValueCache(
        LabelSchema.from_dict
    )

    @classmethod
    def from_dict(cls, kvs: Json, *, infer_missing: bool = False) -> CameraLabelDescriptor:
        """Decodes a descriptor like the generic dataclasses-json ``from_dict``, but reuses decoded label types and
        schemas via :attr:`label_type_cache` / :attr:`label_schema_cache`.

        The generic decoder resolves type hints on every call (~0.5 ms per descriptor). Sequences can have one
        descriptor per camera and label type (e.g., hundreds for per-frame cameras), which typically all share
        the same label type and schema, so decoding them dominated opening such sequences.
        """
        if infer_missing:
            # Inferring missing fields is handled by the generic decoder only (note: explicit base instead of a
            # zero-argument super(), which doesn't work in slotted dataclasses as these are re-created as a new class)
            return super(CameraLabelDescriptor, cls).from_dict(kvs, infer_missing=True)

        descriptor = cast(CameraLabelDescriptorDict, kvs)
        return cls(
            camera_id=descriptor["camera_id"],
            label_type=cls.label_type_cache(cast(Json, descriptor["label_type"])),
            label_schema=cls.label_schema_cache(cast(Json, descriptor["label_schema"])),
            label_source=LabelSource.__members__[descriptor["label_source"]],
        )

    def __post_init__(self) -> None:
        # Sanity checks
        if not (isinstance(self.camera_id, str) and len(self.camera_id) > 0):
            raise ValueError("camera_id should be a non-empty string")
        if not isinstance(self.label_type, LabelType):
            raise ValueError(f"label_type must be a LabelType, got {type(self.label_type).__name__}")
        if not isinstance(self.label_schema, LabelSchema):
            raise ValueError(f"label_schema must be a LabelSchema, got {type(self.label_schema).__name__}")
        if not isinstance(self.label_source, LabelSource):
            raise ValueError(f"label_source must be a LabelSource, got {type(self.label_source).__name__}")
        video = self.label_schema.video
        if (
            self.label_schema.encoding == LabelEncoding.VIDEO_ENCODED
            and video is not None
            and video.is_known
            and self.label_type.category in (LabelCategory.SEGMENTATION, LabelCategory.MASK)
            and not (video.mapping.kind == VideoLabelValueMappingKind.IDENTITY and video.lossless)
        ):
            raise ValueError(
                f"Categorical labels ({self.label_type.category.name}) are stored as video losslessly with the IDENTITY "
                "mapping (lossy video changes ids)"
            )
