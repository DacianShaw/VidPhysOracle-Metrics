"""Shared spatial-coordinate transforms for all physics evaluators.

The transform is defined once from the prediction video's native pixel space
to the GT image space, then reused for RGB, masks, depth, prompts, and points.
"""

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Sequence

import cv2
import numpy as np


SPATIAL_POLICIES = (
    "strict",
    "letterbox",
    "center_crop",
    "stretch_legacy",
)

SPATIAL_PREPROCESSING_PROTOCOL = "spatial_transform_v2"


@dataclass(frozen=True)
class SpatialTransform:
    source_width: int
    source_height: int
    target_width: int
    target_height: int
    requested_policy: str
    mode: str
    aspect_ratio_tolerance: float
    resized_width: int
    resized_height: int
    offset_x: int
    offset_y: int

    @property
    def source_aspect_ratio(self) -> float:
        return self.source_width / self.source_height

    @property
    def target_aspect_ratio(self) -> float:
        return self.target_width / self.target_height

    @property
    def aspect_ratio_relative_error(self) -> float:
        return abs(self.source_aspect_ratio / self.target_aspect_ratio - 1.0)

    @property
    def scale_x(self) -> float:
        return self.resized_width / self.source_width

    @property
    def scale_y(self) -> float:
        return self.resized_height / self.source_height

    @property
    def source_to_target_matrix(self) -> np.ndarray:
        # OpenCV resize maps pixel centers, so include the half-pixel offset in
        # the point-coordinate transform as well.
        tx = self.offset_x + 0.5 * self.scale_x - 0.5
        ty = self.offset_y + 0.5 * self.scale_y - 0.5
        return np.array(
            [
                [self.scale_x, 0.0, tx],
                [0.0, self.scale_y, ty],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    def _copy_geometry(self) -> Dict[str, int]:
        src_x0 = max(-self.offset_x, 0)
        src_y0 = max(-self.offset_y, 0)
        dst_x0 = max(self.offset_x, 0)
        dst_y0 = max(self.offset_y, 0)
        copy_width = min(
            self.resized_width - src_x0,
            self.target_width - dst_x0,
        )
        copy_height = min(
            self.resized_height - src_y0,
            self.target_height - dst_y0,
        )
        if copy_width <= 0 or copy_height <= 0:
            raise RuntimeError("Spatial transform has no overlapping target pixels")
        return {
            "src_x0": src_x0,
            "src_y0": src_y0,
            "dst_x0": dst_x0,
            "dst_y0": dst_y0,
            "copy_width": copy_width,
            "copy_height": copy_height,
        }

    def validate_source_shape(self, array: np.ndarray, name: str) -> None:
        if array.ndim < 2:
            raise ValueError(f"{name} must have at least two dimensions: {array.shape}")
        actual = tuple(int(value) for value in array.shape[:2])
        expected = (self.source_height, self.source_width)
        if actual != expected:
            raise ValueError(
                f"{name} has native shape {actual}, expected prediction-video "
                f"shape {expected}. All prediction artifacts must share the "
                "prediction video's native coordinate space."
            )

    def validate_target_shape(self, array: np.ndarray, name: str) -> None:
        if array.ndim < 2:
            raise ValueError(f"{name} must have at least two dimensions: {array.shape}")
        actual = tuple(int(value) for value in array.shape[:2])
        expected = (self.target_height, self.target_width)
        if actual != expected:
            raise ValueError(f"{name} has shape {actual}, expected GT shape {expected}")

    def apply_array(
        self,
        array: np.ndarray,
        *,
        interpolation: int,
        fill_value: Any = 0,
        name: str = "prediction array",
    ) -> np.ndarray:
        array = np.asarray(array)
        self.validate_source_shape(array, name)
        if (self.resized_height, self.resized_width) == array.shape[:2]:
            resized = array.copy()
        else:
            resized = cv2.resize(
                array,
                (self.resized_width, self.resized_height),
                interpolation=interpolation,
            )

        target_shape = (self.target_height, self.target_width, *array.shape[2:])
        target = np.full(target_shape, fill_value, dtype=array.dtype)
        geometry = self._copy_geometry()
        sx = geometry["src_x0"]
        sy = geometry["src_y0"]
        dx = geometry["dst_x0"]
        dy = geometry["dst_y0"]
        width = geometry["copy_width"]
        height = geometry["copy_height"]
        target[dy:dy + height, dx:dx + width] = resized[
            sy:sy + height,
            sx:sx + width,
        ]
        return target

    def apply_rgb(self, image_rgb: np.ndarray, name: str = "prediction RGB") -> np.ndarray:
        downsampling = (
            self.resized_width < self.source_width
            or self.resized_height < self.source_height
        )
        interpolation = cv2.INTER_AREA if downsampling else cv2.INTER_LINEAR
        return self.apply_array(
            image_rgb,
            interpolation=interpolation,
            fill_value=0,
            name=name,
        )

    def apply_mask(self, mask: np.ndarray, name: str = "prediction mask") -> np.ndarray:
        transformed = self.apply_array(
            np.asarray(mask).astype(np.uint8),
            # Legacy INTER_NEAREST samples floor(dst / scale), which disagrees
            # with the pixel-center mapping used for RGB and points. EXACT
            # selects the nearest source pixel center (including resize ties).
            interpolation=cv2.INTER_NEAREST_EXACT,
            fill_value=0,
            name=name,
        )
        return transformed.astype(bool)

    def apply_depth(self, depth: np.ndarray, name: str = "prediction depth") -> np.ndarray:
        array = np.asarray(depth, dtype=np.float32)
        return self.apply_array(
            array,
            interpolation=cv2.INTER_LINEAR,
            fill_value=np.nan,
            name=name,
        ).astype(np.float32)

    def apply_points(self, points_xy: np.ndarray) -> np.ndarray:
        points = np.asarray(points_xy)
        if points.shape[-1] != 2:
            raise ValueError(f"Points must end in x,y coordinates: {points.shape}")
        original_shape = points.shape
        flat = points.reshape(-1, 2).astype(np.float64)
        homogeneous = np.column_stack([flat, np.ones(len(flat), dtype=np.float64)])
        transformed = homogeneous @ self.source_to_target_matrix.T
        output_dtype = points.dtype if np.issubdtype(points.dtype, np.floating) else np.float64
        return transformed[:, :2].reshape(original_shape).astype(output_dtype)

    def apply_target_mask_to_source(
        self,
        target_mask: np.ndarray,
        name: str = "GT prompt mask",
    ) -> np.ndarray:
        """Map a GT-space prompt back to the prediction video's native space."""
        target = np.asarray(target_mask).astype(np.uint8)
        self.validate_target_shape(target, name)
        resized_canvas = np.zeros(
            (self.resized_height, self.resized_width),
            dtype=np.uint8,
        )
        geometry = self._copy_geometry()
        sx = geometry["src_x0"]
        sy = geometry["src_y0"]
        dx = geometry["dst_x0"]
        dy = geometry["dst_y0"]
        width = geometry["copy_width"]
        height = geometry["copy_height"]
        resized_canvas[sy:sy + height, sx:sx + width] = target[
            dy:dy + height,
            dx:dx + width,
        ]
        native = cv2.resize(
            resized_canvas,
            (self.source_width, self.source_height),
            interpolation=cv2.INTER_NEAREST_EXACT,
        )
        return native.astype(bool)

    def valid_target_mask(self) -> np.ndarray:
        source = np.ones((self.source_height, self.source_width), dtype=np.uint8)
        return self.apply_array(
            source,
            interpolation=cv2.INTER_NEAREST_EXACT,
            fill_value=0,
            name="spatial valid region",
        ).astype(bool)

    def to_dict(self) -> Dict[str, Any]:
        matrix = self.source_to_target_matrix
        valid_fraction = float(np.mean(self.valid_target_mask()))
        return {
            "format": "world_model_spatial_transform_v2",
            "coordinate_mapping": "prediction_video_pixels_to_gt_pixels",
            "requested_policy": self.requested_policy,
            "mode": self.mode,
            "aspect_ratio_tolerance": self.aspect_ratio_tolerance,
            "source_width": self.source_width,
            "source_height": self.source_height,
            "target_width": self.target_width,
            "target_height": self.target_height,
            "source_aspect_ratio": self.source_aspect_ratio,
            "target_aspect_ratio": self.target_aspect_ratio,
            "aspect_ratio_relative_error": self.aspect_ratio_relative_error,
            "resized_width": self.resized_width,
            "resized_height": self.resized_height,
            "scale_x": self.scale_x,
            "scale_y": self.scale_y,
            "offset_x": self.offset_x,
            "offset_y": self.offset_y,
            "padding": {
                "left": max(self.offset_x, 0),
                "top": max(self.offset_y, 0),
                "right": max(
                    self.target_width - self.offset_x - self.resized_width,
                    0,
                ),
                "bottom": max(
                    self.target_height - self.offset_y - self.resized_height,
                    0,
                ),
            },
            "crop": {
                "left": max(-self.offset_x, 0),
                "top": max(-self.offset_y, 0),
                "right": max(
                    self.resized_width + self.offset_x - self.target_width,
                    0,
                ),
                "bottom": max(
                    self.resized_height + self.offset_y - self.target_height,
                    0,
                ),
            },
            "source_to_target_matrix": matrix.tolist(),
            "valid_target_fraction": valid_fraction,
            "interpolation": {
                "rgb": "area_when_downsampling_else_linear",
                "mask": "nearest_exact_pixel_center",
                "inverse_prompt_mask": "nearest_exact_pixel_center",
                "depth": "linear_with_nan_outside_valid_region",
                "points": "analytic_pixel_center_affine",
            },
        }


def build_spatial_transform(
    source_width: int,
    source_height: int,
    target_width: int,
    target_height: int,
    *,
    policy: str = "strict",
    aspect_ratio_tolerance: float = 1e-3,
) -> SpatialTransform:
    dimensions = [source_width, source_height, target_width, target_height]
    if any(int(value) <= 0 for value in dimensions):
        raise ValueError(f"Spatial dimensions must be positive: {dimensions}")
    if policy not in SPATIAL_POLICIES:
        raise ValueError(
            f"Unknown spatial policy {policy!r}; expected one of {SPATIAL_POLICIES}"
        )
    if not np.isfinite(aspect_ratio_tolerance) or aspect_ratio_tolerance < 0:
        raise ValueError("aspect_ratio_tolerance must be finite and non-negative")

    source_width = int(source_width)
    source_height = int(source_height)
    target_width = int(target_width)
    target_height = int(target_height)
    source_aspect = source_width / source_height
    target_aspect = target_width / target_height
    aspect_error = abs(source_aspect / target_aspect - 1.0)

    if policy == "strict" and aspect_error > aspect_ratio_tolerance:
        raise ValueError(
            "Prediction and GT aspect ratios differ: "
            f"prediction={source_width}x{source_height} ({source_aspect:.8f}), "
            f"GT={target_width}x{target_height} ({target_aspect:.8f}), "
            f"relative_error={aspect_error:.8f}, "
            f"tolerance={aspect_ratio_tolerance:.8f}. Use --spatial_policy "
            "letterbox or center_crop only when that mapping is part of the "
            "evaluation protocol; use stretch_legacy only to reproduce old results."
        )

    if (source_width, source_height) == (target_width, target_height):
        mode = "exact"
        resized_width = source_width
        resized_height = source_height
        offset_x = 0
        offset_y = 0
    elif policy == "stretch_legacy":
        warnings.warn(
            "stretch_legacy independently scales width and height and can "
            "distort physical shape; use it only to reproduce historical scores.",
            RuntimeWarning,
            stacklevel=2,
        )
        mode = "stretch_legacy"
        resized_width = target_width
        resized_height = target_height
        offset_x = 0
        offset_y = 0
    elif policy in {"strict", "letterbox"}:
        mode = "uniform_scale" if policy == "strict" else "letterbox"
        scale = min(target_width / source_width, target_height / source_height)
        resized_width = min(target_width, max(1, int(round(source_width * scale))))
        resized_height = min(target_height, max(1, int(round(source_height * scale))))
        offset_x = (target_width - resized_width) // 2
        offset_y = (target_height - resized_height) // 2
    else:
        mode = "center_crop"
        scale = max(target_width / source_width, target_height / source_height)
        resized_width = max(target_width, int(round(source_width * scale)))
        resized_height = max(target_height, int(round(source_height * scale)))
        offset_x = -((resized_width - target_width) // 2)
        offset_y = -((resized_height - target_height) // 2)

    return SpatialTransform(
        source_width=source_width,
        source_height=source_height,
        target_width=target_width,
        target_height=target_height,
        requested_policy=policy,
        mode=mode,
        aspect_ratio_tolerance=float(aspect_ratio_tolerance),
        resized_width=resized_width,
        resized_height=resized_height,
        offset_x=offset_x,
        offset_y=offset_y,
    )


def transform_rgb_frames(
    src_paths: Sequence[Path],
    transform: SpatialTransform,
    output_dir: Path,
) -> list[Path]:
    from io_utils import ensure_dir, frame_name, read_rgb, write_rgb

    ensure_dir(output_dir)
    transformed_paths = []
    for idx, path in enumerate(src_paths):
        image_rgb = read_rgb(path)
        transformed = transform.apply_rgb(
            image_rgb,
            name=f"prediction RGB frame {idx}",
        )
        output_path = output_dir / frame_name(idx)
        write_rgb(output_path, transformed)
        transformed_paths.append(output_path)
    return transformed_paths


def write_spatial_transform_artifacts(
    transform: SpatialTransform,
    output_dir: Path,
) -> Dict[str, Any]:
    from io_utils import save_json, write_mask

    metadata = transform.to_dict()
    save_json(output_dir / "spatial_transform.json", metadata)
    write_mask(output_dir / "spatial_valid_region.png", transform.valid_target_mask())
    return metadata


def validate_spatial_transform_metadata(
    prepared_metadata: Dict[str, Any],
    current_transform: SpatialTransform,
    *,
    context: str,
) -> None:
    """Require a prepared artifact to use the same coordinate mapping."""
    current = current_transform.to_dict()
    dimension_keys = (
        "source_width",
        "source_height",
        "target_width",
        "target_height",
    )
    for key in dimension_keys:
        if int(prepared_metadata.get(key, -1)) != int(current[key]):
            raise ValueError(
                f"{context} spatial transform {key}={prepared_metadata.get(key)!r} "
                f"does not match evaluator {key}={current[key]!r}"
            )
    prepared_matrix = np.asarray(
        prepared_metadata.get("source_to_target_matrix"),
        dtype=np.float64,
    )
    current_matrix = np.asarray(current["source_to_target_matrix"], dtype=np.float64)
    if prepared_matrix.shape != (3, 3) or not np.allclose(
        prepared_matrix,
        current_matrix,
        rtol=0.0,
        atol=1e-9,
    ):
        raise ValueError(
            f"{context} was prepared with a different prediction-to-GT "
            "spatial mapping. Use the same --spatial_policy and aspect-ratio "
            "tolerance for preparation and evaluation."
        )


def add_spatial_transform_args(parser) -> None:
    parser.add_argument(
        "--spatial_policy",
        choices=SPATIAL_POLICIES,
        default="strict",
        help=(
            "Prediction-to-GT spatial mapping. strict rejects aspect-ratio "
            "mismatches; letterbox and center_crop are explicit diagnostic "
            "mappings; stretch_legacy reproduces the old anisotropic resize."
        ),
    )
    parser.add_argument(
        "--aspect_ratio_tolerance",
        type=float,
        default=1e-3,
        help=(
            "Maximum relative aspect-ratio error accepted by strict policy "
            "(default: 0.001)."
        ),
    )
