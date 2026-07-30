"""Instance-segmentation adapter and conservative mask candidate selection.

The module deliberately does not import :mod:`ultralytics` at import time.  This
keeps geometry/unit tests lightweight and makes configuration errors fail before
a potentially expensive model is loaded.

All application-specific thresholds are supplied through ``config``.  The
constructor accepts either the complete project configuration (containing a
``segmentation`` mapping) or the segmentation mapping itself.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import cv2
import numpy as np


class SegmentationConfigError(ValueError):
    """Raised when the segmentation configuration is incomplete or invalid."""


@dataclass(slots=True)
class SegmentationCandidate:
    """One post-processed YOLO mask and its selection diagnostics."""

    mask: np.ndarray
    confidence: float
    class_id: int
    bbox: tuple[int, int, int, int]
    score: float
    metrics: dict[str, float] = field(default_factory=dict)
    rejection_reasons: tuple[str, ...] = ()
    raw_index: int = -1
    class_name: str | None = None

    @property
    def accepted(self) -> bool:
        return not self.rejection_reasons

    def to_dict(self, *, include_mask: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "confidence": float(self.confidence),
            "class_id": int(self.class_id),
            "class_name": self.class_name,
            "bbox": [int(value) for value in self.bbox],
            "score": float(self.score),
            "metrics": {key: float(value) for key, value in self.metrics.items()},
            "rejection_reasons": list(self.rejection_reasons),
            "raw_index": int(self.raw_index),
        }
        if include_mask:
            payload["mask"] = self.mask.astype(np.uint8).tolist()
        return payload


@dataclass(slots=True)
class SegmentationResult:
    """Selected segmentation mask or a safe, explicit failure result."""

    success: bool
    mask: np.ndarray | None
    confidence: float
    class_id: int | None
    score: float
    candidate: SegmentationCandidate | None
    candidates: tuple[SegmentationCandidate, ...]
    reason: str | None
    image_shape: tuple[int, int]

    @classmethod
    def failure(
        cls,
        reason: str,
        image_shape: tuple[int, int],
        candidates: Iterable[SegmentationCandidate] = (),
    ) -> "SegmentationResult":
        return cls(
            success=False,
            mask=None,
            confidence=0.0,
            class_id=None,
            score=0.0,
            candidate=None,
            candidates=tuple(candidates),
            reason=reason,
            image_shape=image_shape,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": bool(self.success),
            "confidence": float(self.confidence),
            "class_id": self.class_id,
            "score": float(self.score),
            "reason": self.reason,
            "image_shape": [int(value) for value in self.image_shape],
            "selected_raw_index": None if self.candidate is None else self.candidate.raw_index,
            "candidates": [candidate.to_dict() for candidate in self.candidates],
        }


def _segmentation_config(config: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(config, Mapping):
        raise SegmentationConfigError("segmentation config must be a mapping")
    section = config.get("segmentation", config)
    if not isinstance(section, Mapping):
        raise SegmentationConfigError("config.segmentation must be a mapping")
    return dict(section)


def _mapping(config: Mapping[str, Any], key: str) -> dict[str, Any]:
    value = config.get(key, {})
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise SegmentationConfigError(f"segmentation.{key} must be a mapping")
    return dict(value)


def _number(
    config: Mapping[str, Any],
    key: str,
    default: float,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    value = config.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SegmentationConfigError(f"{key} must be numeric")
    value = float(value)
    if not math.isfinite(value):
        raise SegmentationConfigError(f"{key} must be finite")
    if minimum is not None and value < minimum:
        raise SegmentationConfigError(f"{key} must be >= {minimum}")
    if maximum is not None and value > maximum:
        raise SegmentationConfigError(f"{key} must be <= {maximum}")
    return value


def _integer(
    config: Mapping[str, Any], key: str, default: int, *, minimum: int = 0
) -> int:
    value = config.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise SegmentationConfigError(f"{key} must be an integer")
    if value < minimum:
        raise SegmentationConfigError(f"{key} must be >= {minimum}")
    return value


def _kernel(size: int, shape_name: str) -> np.ndarray | None:
    if size == 0:
        return None
    if size < 0 or size % 2 == 0:
        raise SegmentationConfigError("morphology kernel sizes must be zero or positive odd integers")
    shapes = {
        "ellipse": cv2.MORPH_ELLIPSE,
        "rect": cv2.MORPH_RECT,
        "cross": cv2.MORPH_CROSS,
    }
    if shape_name not in shapes:
        raise SegmentationConfigError("postprocess.kernel_shape must be ellipse, rect, or cross")
    return cv2.getStructuringElement(shapes[shape_name], (size, size))


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask)
    if contours:
        cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
    return filled


def _largest_component(mask: np.ndarray, minimum_area: int) -> np.ndarray:
    component_count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if component_count <= 1:
        return np.zeros_like(mask)
    component_areas = stats[1:, cv2.CC_STAT_AREA]
    largest_label = int(np.argmax(component_areas)) + 1
    if int(stats[largest_label, cv2.CC_STAT_AREA]) < minimum_area:
        return np.zeros_like(mask)
    return np.where(labels == largest_label, 255, 0).astype(np.uint8)


def postprocess_mask(
    mask: np.ndarray,
    image_shape: tuple[int, int],
    config: Mapping[str, Any],
) -> np.ndarray:
    """Resize, binarize and clean a probability/binary mask.

    Args:
        mask: Two-dimensional model mask, either probabilities or a binary mask.
        image_shape: Target ``(height, width)``.
        config: Complete project config, segmentation config, or just the
            post-processing mapping.

    Returns:
        A boolean array with exactly ``image_shape``.
    """

    array = np.asarray(mask)
    if array.ndim == 3 and array.shape[0] == 1:
        array = array[0]
    if array.ndim != 2:
        raise ValueError(f"mask must be two-dimensional, got shape {array.shape}")
    target_height, target_width = image_shape
    if target_height <= 0 or target_width <= 0:
        raise ValueError("image_shape dimensions must be positive")

    section = _segmentation_config(config)
    # Allow direct use with the postprocess subsection in unit/data tools.
    direct_post_keys = {
        "open_kernel",
        "close_kernel",
        "kernel_shape",
        "iterations",
        "fill_holes",
        "keep_largest_component",
        "min_component_area_pixels",
        "resize_interpolation",
    }
    if "postprocess" not in section and any(key in section for key in direct_post_keys):
        post = dict(section)
        mask_threshold = _number(post, "mask_threshold", 0.5, minimum=0.0, maximum=1.0)
    else:
        post = _mapping(section, "postprocess")
        mask_threshold = _number(section, "mask_threshold", 0.5, minimum=0.0, maximum=1.0)

    interpolation_name = str(post.get("resize_interpolation", "linear")).lower()
    interpolation_modes = {
        "nearest": cv2.INTER_NEAREST,
        "linear": cv2.INTER_LINEAR,
        "cubic": cv2.INTER_CUBIC,
    }
    if interpolation_name not in interpolation_modes:
        raise SegmentationConfigError(
            "postprocess.resize_interpolation must be nearest, linear, or cubic"
        )
    resized = cv2.resize(
        array.astype(np.float32),
        (target_width, target_height),
        interpolation=interpolation_modes[interpolation_name],
    )
    binary = np.where(resized >= mask_threshold, 255, 0).astype(np.uint8)

    kernel_shape = str(post.get("kernel_shape", "ellipse")).lower()
    if "iterations" not in post and "morphology_iterations" in post:
        post["iterations"] = post["morphology_iterations"]
    iterations = _integer(post, "iterations", 1, minimum=1)
    open_kernel = _kernel(_integer(post, "open_kernel", 0), kernel_shape)
    close_kernel = _kernel(_integer(post, "close_kernel", 0), kernel_shape)
    if open_kernel is not None:
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, open_kernel, iterations=iterations)
    if close_kernel is not None:
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, close_kernel, iterations=iterations)
    if bool(post.get("fill_holes", False)):
        binary = _fill_holes(binary)
    if bool(post.get("keep_largest_component", True)):
        minimum_area = _integer(post, "min_component_area_pixels", 1, minimum=0)
        binary = _largest_component(binary, minimum_area)
    return binary.astype(bool)


def _polygon_mask(
    points: Sequence[Sequence[float]], image_shape: tuple[int, int]
) -> np.ndarray:
    height, width = image_shape
    vertices = np.asarray(points, dtype=np.float64)
    if vertices.ndim != 2 or vertices.shape[0] < 3 or vertices.shape[1] != 2:
        raise SegmentationConfigError("ROI/exclusion polygons need at least three [x, y] points")
    if not np.isfinite(vertices).all():
        raise SegmentationConfigError("ROI/exclusion polygon coordinates must be finite")
    # Coordinates in [0, 1] are normalized; larger coordinates are pixels.
    if np.min(vertices) >= 0.0 and np.max(vertices) <= 1.0:
        vertices[:, 0] *= max(width - 1, 1)
        vertices[:, 1] *= max(height - 1, 1)
    vertices[:, 0] = np.clip(vertices[:, 0], 0, max(width - 1, 0))
    vertices[:, 1] = np.clip(vertices[:, 1], 0, max(height - 1, 0))
    result = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(result, [np.rint(vertices).astype(np.int32)], 1)
    return result.astype(bool)


def _regions_mask(regions: Any, image_shape: tuple[int, int]) -> np.ndarray:
    result = np.zeros(image_shape, dtype=bool)
    if regions is None:
        return result
    if not isinstance(regions, Sequence) or isinstance(regions, (str, bytes)):
        raise SegmentationConfigError("exclude_regions must be a sequence")
    for region in regions:
        if isinstance(region, Mapping):
            points = region.get("polygon")
            if points is None and "box" in region:
                box = region["box"]
                if not isinstance(box, Sequence) or len(box) != 4:
                    raise SegmentationConfigError("exclusion box must be [x1, y1, x2, y2]")
                x1, y1, x2, y2 = box
                points = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
        else:
            points = region
        result |= _polygon_mask(points, image_shape)
    return result


def candidate_metrics(
    mask: np.ndarray,
    image_shape: tuple[int, int],
    config: Mapping[str, Any],
) -> tuple[dict[str, float], tuple[int, int, int, int]]:
    """Calculate geometry/ROI metrics used for conservative candidate selection."""

    binary = np.asarray(mask, dtype=bool)
    if binary.shape != image_shape:
        raise ValueError(f"mask shape {binary.shape} does not match image shape {image_shape}")
    height, width = image_shape
    image_area = float(height * width)
    area = int(np.count_nonzero(binary))
    if area == 0:
        metrics = {
            "area_pixels": 0.0,
            "area_ratio": 0.0,
            "bbox_area_ratio": 0.0,
            "rectangularity": 0.0,
            "solidity": 0.0,
            "aspect_ratio": 0.0,
            "border_touch_ratio": 0.0,
            "bbox_edge_margin_px": 0.0,
            "roi_overlap": 0.0,
            "excluded_overlap": 0.0,
            "center_x": 0.0,
            "center_y": 0.0,
            "center_distance": 1.0,
        }
        return metrics, (0, 0, 0, 0)

    contours, _ = cv2.findContours(binary.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour = max(contours, key=cv2.contourArea)
    x, y, box_width, box_height = cv2.boundingRect(contour)
    min_rect = cv2.minAreaRect(contour)
    rect_width, rect_height = min_rect[1]
    contour_area = float(cv2.contourArea(contour))
    min_rect_area = float(rect_width * rect_height)
    hull_area = float(cv2.contourArea(cv2.convexHull(contour)))
    moments = cv2.moments(binary.astype(np.uint8), binaryImage=True)
    center_x_pixels = moments["m10"] / moments["m00"]
    center_y_pixels = moments["m01"] / moments["m00"]
    center_x = center_x_pixels / max(width - 1, 1)
    center_y = center_y_pixels / max(height - 1, 1)

    section = _segmentation_config(config)
    filters = _mapping(section, "filters") if "filters" in section else dict(section)
    scoring = _mapping(section, "scoring") if "scoring" in section else {}
    expected_center_value = filters.get(
        "expected_center",
        [scoring.get("center_x", 0.5), scoring.get("center_y", 0.5)],
    )
    if not isinstance(expected_center_value, Sequence) or len(expected_center_value) != 2:
        raise SegmentationConfigError("filters.expected_center must be [x, y]")
    expected_x, expected_y = (float(expected_center_value[0]), float(expected_center_value[1]))
    if not all(math.isfinite(value) for value in (expected_x, expected_y)):
        raise SegmentationConfigError("filters.expected_center values must be finite")
    center_distance = math.hypot(center_x - expected_x, center_y - expected_y)

    border_margin = _integer(filters, "border_margin_pixels", 0, minimum=0)
    # A zero margin means the literal outermost image boundary.  Positive
    # values widen that boundary band and are fully controlled by config.
    band_thickness = max(border_margin, 1)
    border_band = np.zeros_like(binary)
    margin_y = min(band_thickness, height)
    margin_x = min(band_thickness, width)
    border_band[:margin_y, :] = True
    border_band[-margin_y:, :] = True
    border_band[:, :margin_x] = True
    border_band[:, -margin_x:] = True
    border_touch = float(np.count_nonzero(binary & border_band)) / area

    roi_points = filters.get("roi_polygon")
    if roi_points is None:
        roi_overlap = 1.0
    else:
        roi = _polygon_mask(roi_points, image_shape)
        roi_overlap = float(np.count_nonzero(binary & roi)) / area
    excluded = _regions_mask(filters.get("exclude_regions"), image_shape)
    excluded_overlap = float(np.count_nonzero(binary & excluded)) / area

    short_side = min(rect_width, rect_height)
    long_side = max(rect_width, rect_height)
    aspect_ratio = long_side / short_side if short_side > 0 else float("inf")
    metrics = {
        "area_pixels": float(area),
        "area_ratio": float(area / image_area),
        "bbox_area_ratio": float((box_width * box_height) / image_area),
        "rectangularity": float(contour_area / min_rect_area) if min_rect_area > 0 else 0.0,
        "solidity": float(contour_area / hull_area) if hull_area > 0 else 0.0,
        "aspect_ratio": float(aspect_ratio),
        "border_touch_ratio": float(border_touch),
        # Distance from the candidate's bounding box to the nearest image
        # border. A clipped (partially visible) load area sits flush against
        # an edge, so a positive minimum margin enforces full-bed visibility.
        "bbox_edge_margin_px": float(
            min(x, y, width - (x + box_width), height - (y + box_height))
        ),
        "roi_overlap": float(roi_overlap),
        "excluded_overlap": float(excluded_overlap),
        "center_x": float(center_x),
        "center_y": float(center_y),
        "center_distance": float(center_distance),
    }
    return metrics, (int(x), int(y), int(x + box_width), int(y + box_height))


def _filter_reasons(
    metrics: Mapping[str, float], confidence: float, filters: Mapping[str, Any]
) -> tuple[str, ...]:
    low_confidence_key = "low_confidence_center_threshold"
    max_center_distance_key = "low_confidence_max_center_distance"
    has_low_confidence_threshold = low_confidence_key in filters
    has_max_center_distance = max_center_distance_key in filters
    if has_low_confidence_threshold != has_max_center_distance:
        raise SegmentationConfigError(
            "filters.low_confidence_center_threshold and "
            "filters.low_confidence_max_center_distance must be configured together"
        )

    checks = (
        ("confidence", confidence, ("min_confidence",), "minimum"),
        ("area_pixels", metrics["area_pixels"], ("min_area_pixels",), "minimum"),
        ("area_ratio", metrics["area_ratio"], ("min_area_ratio", "min_mask_area_ratio"), "minimum"),
        ("area_ratio", metrics["area_ratio"], ("max_area_ratio", "max_mask_area_ratio"), "maximum"),
        ("bbox_area_ratio", metrics["bbox_area_ratio"], ("min_bbox_area_ratio",), "minimum"),
        ("rectangularity", metrics["rectangularity"], ("min_rectangularity",), "minimum"),
        ("solidity", metrics["solidity"], ("min_solidity",), "minimum"),
        ("aspect_ratio", metrics["aspect_ratio"], ("min_aspect_ratio",), "minimum"),
        ("aspect_ratio", metrics["aspect_ratio"], ("max_aspect_ratio",), "maximum"),
        ("border_touch_ratio", metrics["border_touch_ratio"], ("max_border_touch_ratio",), "maximum"),
        ("bbox_edge_margin_px", metrics["bbox_edge_margin_px"], ("min_bbox_edge_margin_px",), "minimum"),
        ("roi_overlap", metrics["roi_overlap"], ("min_roi_overlap",), "minimum"),
        ("excluded_overlap", metrics["excluded_overlap"], ("max_excluded_overlap",), "maximum"),
        ("center_distance", metrics["center_distance"], ("max_center_distance",), "maximum"),
    )
    reasons: list[str] = ["mask_empty"] if metrics["area_pixels"] <= 0.0 else []
    for metric_name, value, config_keys, direction in checks:
        config_key = next((key for key in config_keys if key in filters), None)
        if config_key is None:
            continue
        threshold = _number(filters, config_key, 0.0)
        failed = value < threshold if direction == "minimum" else value > threshold
        if failed:
            operator = ">=" if direction == "minimum" else "<="
            reasons.append(f"{metric_name}={value:.6f} must be {operator} {threshold:.6f}")

    if has_low_confidence_threshold:
        low_confidence_threshold = _number(
            filters,
            low_confidence_key,
            0.0,
            minimum=0.0,
            maximum=1.0,
        )
        low_confidence_max_center_distance = _number(
            filters,
            max_center_distance_key,
            0.0,
            minimum=0.0,
        )
        center_distance = metrics["center_distance"]
        if (
            confidence < low_confidence_threshold
            and center_distance > low_confidence_max_center_distance
        ):
            reasons.append(
                f"low-confidence candidate is too far from expected center: "
                f"confidence={confidence:.6f} < {low_confidence_threshold:.6f} and "
                f"center_distance={center_distance:.6f} > "
                f"{low_confidence_max_center_distance:.6f}"
            )
    return tuple(reasons)


def _candidate_score(
    metrics: Mapping[str, float], confidence: float, scoring: Mapping[str, Any]
) -> float:
    target_area = _number(scoring, "target_area_ratio", metrics["area_ratio"], minimum=0.0)
    area_sigma = _number(scoring, "area_sigma", scoring.get("sigma", 1.0), minimum=0.0)
    if area_sigma == 0.0:
        area_score = 1.0 if math.isclose(metrics["area_ratio"], target_area) else 0.0
    else:
        area_score = math.exp(-0.5 * ((metrics["area_ratio"] - target_area) / area_sigma) ** 2)
    center_scale = _number(
        scoring,
        "center_distance_scale",
        scoring.get("center_sigma", scoring.get("sigma", 1.0)),
        minimum=0.0,
    )
    if center_scale == 0.0:
        center_score = 1.0 if metrics["center_distance"] == 0.0 else 0.0
    else:
        center_score = math.exp(-0.5 * (metrics["center_distance"] / center_scale) ** 2)
    finite_aspect = metrics["aspect_ratio"] if math.isfinite(metrics["aspect_ratio"]) else 0.0
    aspect_target = _number(scoring, "target_aspect_ratio", finite_aspect, minimum=0.0)
    aspect_scale = _number(scoring, "aspect_ratio_scale", 1.0, minimum=0.0)
    if aspect_scale == 0.0:
        aspect_score = 1.0 if math.isclose(metrics["aspect_ratio"], aspect_target) else 0.0
    else:
        aspect_score = (
            math.exp(-abs(metrics["aspect_ratio"] - aspect_target) / aspect_scale)
            if math.isfinite(metrics["aspect_ratio"])
            else 0.0
        )

    values = {
        "confidence": min(max(confidence, 0.0), 1.0),
        "area": area_score,
        "rectangularity": min(max(metrics["rectangularity"], 0.0), 1.0),
        "solidity": min(max(metrics["solidity"], 0.0), 1.0),
        "roi": min(max(metrics["roi_overlap"], 0.0), 1.0),
        "center": center_score,
        "border": 1.0 - min(max(metrics["border_touch_ratio"], 0.0), 1.0),
        "excluded": 1.0 - min(max(metrics["excluded_overlap"], 0.0), 1.0),
        "aspect": aspect_score,
    }
    configured_weights = scoring.get("weights", {})
    if not isinstance(configured_weights, Mapping):
        raise SegmentationConfigError("scoring.weights must be a mapping")
    weight_aliases = {
        "confidence": ("confidence_weight",),
        "area": ("area_weight",),
        "rectangularity": ("rectangularity_weight", "quadrilateralness_weight"),
        "solidity": ("solidity_weight",),
        "roi": ("roi_weight",),
        "center": ("center_weight", "centrality_weight"),
        "border": ("border_weight",),
        "excluded": ("excluded_weight",),
        "aspect": ("aspect_weight",),
    }
    weights: dict[str, float] = {}
    for name in values:
        explicit_key = next((key for key in weight_aliases[name] if key in scoring), None)
        if explicit_key is not None:
            weight = _number(scoring, explicit_key, 0.0)
        elif name in configured_weights:
            weight = _number(configured_weights, name, 0.0)
        else:
            weight = 1.0 if name == "confidence" else 0.0
        if weight < 0.0:
            raise SegmentationConfigError(f"scoring.{name}_weight cannot be negative")
        weights[name] = weight
    total_weight = sum(weights.values())
    if total_weight <= 0.0:
        raise SegmentationConfigError("at least one scoring weight must be positive")
    return float(sum(values[name] * weights[name] for name in values) / total_weight)


def candidate_score(
    metrics: Mapping[str, float],
    confidence: float,
    config: Mapping[str, Any],
) -> float:
    """Score precomputed candidate metrics with the configured model profile."""

    section = _segmentation_config(config)
    scoring = _mapping(section, "scoring") if "scoring" in section else {}
    return _candidate_score(metrics, float(confidence), scoring)


def evaluate_candidate(
    mask: np.ndarray,
    confidence: float,
    class_id: int,
    image_shape: tuple[int, int],
    config: Mapping[str, Any],
    *,
    raw_index: int = -1,
    class_name: str | None = None,
) -> SegmentationCandidate:
    """Build metrics, filter reasons and score for a processed mask."""

    section = _segmentation_config(config)
    filters = _mapping(section, "filters")
    scoring = _mapping(section, "scoring")
    metrics, bbox = candidate_metrics(mask, image_shape, section)
    confidence_value = float(confidence)
    reasons = _filter_reasons(metrics, confidence_value, filters)
    score = _candidate_score(metrics, confidence_value, scoring)
    return SegmentationCandidate(
        mask=np.asarray(mask, dtype=bool),
        confidence=confidence_value,
        class_id=int(class_id),
        bbox=bbox,
        score=score,
        metrics=metrics,
        rejection_reasons=reasons,
        raw_index=raw_index,
        class_name=class_name,
    )


def select_best_candidate(
    candidates: Iterable[SegmentationCandidate],
) -> SegmentationCandidate | None:
    """Return the highest-scoring accepted candidate, with stable tie-breaking."""

    accepted = (candidate for candidate in candidates if candidate.accepted)
    return max(
        accepted,
        key=lambda candidate: (candidate.score, candidate.confidence, -candidate.raw_index),
        default=None,
    )


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def _class_name(names: Any, class_id: int) -> str | None:
    if isinstance(names, Mapping):
        name = names.get(class_id, names.get(str(class_id)))
        return None if name is None else str(name)
    if isinstance(names, Sequence) and not isinstance(names, (str, bytes)):
        if 0 <= class_id < len(names):
            return str(names[class_id])
    return None


class YOLOSegmenter:
    """Lazy Ultralytics YOLOv8-seg inference adapter.

    ``model`` is an optional test/dependency-injection hook.  In production the
    model is loaded from ``model_path`` (or ``weights``) on first prediction.
    """

    def __init__(self, config: Mapping[str, Any], *, model: Any | None = None) -> None:
        self.config = _segmentation_config(config)
        self._model = model
        model_path = self.config.get("model_path", self.config.get("weights"))
        self.model_path = None if model_path is None else Path(str(model_path)).expanduser()

        class_ids = self.config.get("class_ids", self.config.get("classes"))
        if class_ids is None:
            self.class_ids: tuple[int, ...] | None = None
        else:
            if not isinstance(class_ids, Sequence) or isinstance(class_ids, (str, bytes)):
                raise SegmentationConfigError("segmentation.class_ids must be a list of integers")
            if any(isinstance(value, bool) or not isinstance(value, int) for value in class_ids):
                raise SegmentationConfigError("segmentation.class_ids must contain integers")
            self.class_ids = tuple(int(value) for value in class_ids)

    @property
    def model(self) -> Any:
        return self._ensure_model()

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model
        if self.model_path is None:
            raise SegmentationConfigError("segmentation.model_path is required")
        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise RuntimeError(
                "Ultralytics is required for inference. Install project requirements first."
            ) from exc
        self._model = YOLO(str(self.model_path))
        return self._model

    def _predict_kwargs(self, *, imgsz: int | None = None) -> dict[str, Any]:
        aliases = {
            "conf": ("conf_threshold", "conf"),
            "iou": ("nms_iou_threshold", "iou"),
            "imgsz": ("imgsz", "image_size"),
            "max_det": ("max_detections", "max_det"),
            "retina_masks": ("retina_masks",),
            "agnostic_nms": ("agnostic_nms",),
            "verbose": ("verbose",),
        }
        kwargs: dict[str, Any] = {}
        for ultralytics_key, config_keys in aliases.items():
            for config_key in config_keys:
                if config_key in self.config:
                    kwargs[ultralytics_key] = self.config[config_key]
                    break
        if self.class_ids is not None:
            kwargs["classes"] = list(self.class_ids)
        if imgsz is not None:
            if isinstance(imgsz, bool) or not isinstance(imgsz, int) or imgsz <= 0:
                raise SegmentationConfigError("inference imgsz override must be a positive integer")
            kwargs["imgsz"] = imgsz
        device = self.config.get("device")
        if device is not None and str(device).lower() != "auto":
            kwargs["device"] = device
        kwargs.setdefault("verbose", False)
        return kwargs

    def predict(
        self,
        image: np.ndarray,
        *,
        imgsz: int | None = None,
    ) -> SegmentationResult:
        """Segment one image, optionally overriding inference size for this call.

        The override does not mutate the configured/model-native primary size.
        It is used by the mask-completion pipeline to obtain a conservative
        960 px seed and a checkpoint-native 640 px proposal from one loaded
        model instance.
        """

        image_array = np.asarray(image)
        if image_array.ndim not in (2, 3):
            raise ValueError("image must be HxW or HxWxC")
        image_shape = (int(image_array.shape[0]), int(image_array.shape[1]))
        raw_results = self._ensure_model().predict(
            source=image_array,
            **self._predict_kwargs(imgsz=imgsz),
        )
        if raw_results is None:
            return SegmentationResult.failure("model_returned_no_results", image_shape)
        results = list(raw_results)
        if not results:
            return SegmentationResult.failure("model_returned_no_results", image_shape)
        result = results[0]
        masks_object = getattr(result, "masks", None)
        boxes_object = getattr(result, "boxes", None)
        if masks_object is None or boxes_object is None:
            return SegmentationResult.failure("no_instance_masks", image_shape)
        raw_masks = _to_numpy(getattr(masks_object, "data", masks_object))
        if raw_masks.ndim == 2:
            raw_masks = raw_masks[None, ...]
        if raw_masks.ndim != 3 or raw_masks.shape[0] == 0:
            return SegmentationResult.failure("no_instance_masks", image_shape)

        confidences = _to_numpy(getattr(boxes_object, "conf", [])).reshape(-1)
        classes = _to_numpy(getattr(boxes_object, "cls", [])).reshape(-1)
        candidate_count = min(raw_masks.shape[0], confidences.size, classes.size)
        if candidate_count == 0:
            return SegmentationResult.failure("incomplete_model_instances", image_shape)
        names = getattr(result, "names", getattr(self._model, "names", None))
        candidates: list[SegmentationCandidate] = []
        for index in range(candidate_count):
            class_id = int(classes[index])
            if self.class_ids is not None and class_id not in self.class_ids:
                continue
            processed = postprocess_mask(raw_masks[index], image_shape, self.config)
            candidates.append(
                evaluate_candidate(
                    processed,
                    float(confidences[index]),
                    class_id,
                    image_shape,
                    self.config,
                    raw_index=index,
                    class_name=_class_name(names, class_id),
                )
            )
        if not candidates:
            return SegmentationResult.failure("no_allowed_class_candidates", image_shape)
        selected = select_best_candidate(candidates)
        if selected is None:
            return SegmentationResult.failure("all_candidates_rejected", image_shape, candidates)
        return SegmentationResult(
            success=True,
            mask=selected.mask.copy(),
            confidence=selected.confidence,
            class_id=selected.class_id,
            score=selected.score,
            candidate=selected,
            candidates=tuple(candidates),
            reason=None,
            image_shape=image_shape,
        )

    def segment(self, image: np.ndarray) -> SegmentationResult:
        """Alias used by pipeline integrations."""

        return self.predict(image)

    def predict_at_size(self, image: np.ndarray, imgsz: int) -> SegmentationResult:
        """Explicit multi-scale API that leaves ``self.config`` unchanged."""

        return self.predict(image, imgsz=imgsz)

    def __call__(self, image: np.ndarray) -> SegmentationResult:
        return self.predict(image)


# Short compatibility name for callers that do not care about the backend.
Segmenter = YOLOSegmenter


__all__ = [
    "Segmenter",
    "SegmentationCandidate",
    "SegmentationConfigError",
    "SegmentationResult",
    "YOLOSegmenter",
    "candidate_metrics",
    "evaluate_candidate",
    "postprocess_mask",
    "select_best_candidate",
]
