"""Hard validation gates for damper tarp quadrilaterals.

No polygon returned by :func:`select_valid_quadrilateral` is renderable unless
all configured constraints pass.  Failed candidates remain available only as
debug/report data.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

from .geometry import (
    GeometryConfigError,
    GeometryError,
    QuadrilateralCandidate,
    generate_quadrilateral_candidates,
    normalize_binary_mask,
    rasterize_quadrilateral,
)


class ValidationConfigError(GeometryConfigError):
    """Raised when hard validation limits are missing or invalid."""


@dataclass(frozen=True)
class ValidationLimits:
    """Configured hard constraints.

    ``max_center_offset`` is interpreted using
    ``center_offset_normalization``.  For ``pixels`` it is a pixel distance;
    for the other modes it is a dimensionless ratio.
    """

    min_iou: float
    max_outside: float
    max_center_offset: float
    center_offset_normalization: str
    min_overlay_area_ratio: float
    max_overlay_area_ratio: float
    reject_on_failure: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "min_iou": self.min_iou,
            "max_outside": self.max_outside,
            "max_center_offset": self.max_center_offset,
            "center_offset_normalization": self.center_offset_normalization,
            "min_overlay_area_ratio": self.min_overlay_area_ratio,
            "max_overlay_area_ratio": self.max_overlay_area_ratio,
            "reject_on_failure": self.reject_on_failure,
        }


@dataclass(frozen=True)
class OverlayMetrics:
    """Overlap and alignment measurements for a proposed overlay."""

    iou: float
    outside_ratio: float
    overlay_area_ratio: float
    center_offset: float
    center_offset_px: float
    center_offset_normalization: str
    intersection_area_px: int
    union_area_px: int
    outside_area_px: int
    overlay_area_px: int
    mask_area_px: int
    overlay_center: tuple[float, float]
    mask_center: tuple[float, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "iou": self.iou,
            "outside_ratio": self.outside_ratio,
            "overlay_area_ratio": self.overlay_area_ratio,
            "center_offset": self.center_offset,
            "center_offset_px": self.center_offset_px,
            "center_offset_normalization": self.center_offset_normalization,
            "intersection_area_px": self.intersection_area_px,
            "union_area_px": self.union_area_px,
            "outside_area_px": self.outside_area_px,
            "overlay_area_px": self.overlay_area_px,
            "mask_area_px": self.mask_area_px,
            "overlay_center": list(self.overlay_center),
            "mask_center": list(self.mask_center),
        }


@dataclass(frozen=True)
class ValidationResult:
    """Result of applying every configured hard constraint."""

    accepted: bool
    metrics: OverlayMetrics
    limits: ValidationLimits
    failures: tuple[str, ...]

    @property
    def passed_check_count(self) -> int:
        return 5 - len(self.failures)

    def to_dict(self) -> dict[str, Any]:
        return {
            "accepted": self.accepted,
            "metrics": self.metrics.to_dict(),
            "limits": self.limits.to_dict(),
            "failures": list(self.failures),
        }


@dataclass(frozen=True)
class CandidateEvaluation:
    """One geometry candidate paired with its validation result."""

    candidate: QuadrilateralCandidate
    validation: ValidationResult

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate": self.candidate.to_dict(),
            "validation": self.validation.to_dict(),
        }


@dataclass(frozen=True)
class QuadrilateralSelectionResult:
    """Safe quadrilateral selection result.

    On failure, ``candidate`` is intentionally always ``None`` so downstream
    rendering cannot accidentally use a rejected polygon. ``best_attempt`` and
    ``attempts`` are debug-only records.
    """

    accepted: bool
    candidate: QuadrilateralCandidate | None
    validation: ValidationResult | None
    attempts: tuple[CandidateEvaluation, ...]
    best_attempt: CandidateEvaluation | None
    failure: str | None

    @property
    def points(self) -> np.ndarray | None:
        """Return renderable points only for an accepted result."""

        if not self.accepted or self.candidate is None:
            return None
        return self.candidate.points

    @property
    def polygon(self) -> np.ndarray | None:
        """Pipeline-friendly alias for accepted quadrilateral points."""

        return self.points

    @property
    def metrics(self) -> OverlayMetrics | None:
        """Metrics for the accepted or best failed attempt."""

        return None if self.validation is None else self.validation.metrics

    @property
    def reason(self) -> str | None:
        """Pipeline-friendly alias for the top-level failure code."""

        return self.failure

    def to_dict(self) -> dict[str, Any]:
        return {
            "accepted": self.accepted,
            "candidate": None if self.candidate is None else self.candidate.to_dict(),
            "validation": (
                None if self.validation is None else self.validation.to_dict()
            ),
            "attempts": [attempt.to_dict() for attempt in self.attempts],
            "best_attempt": (
                None if self.best_attempt is None else self.best_attempt.to_dict()
            ),
            "failure": self.failure,
        }


def _config_section(config: Mapping[str, Any], section: str) -> Mapping[str, Any]:
    if not isinstance(config, Mapping):
        raise ValidationConfigError("configuration must be a mapping")
    nested = config.get(section)
    if nested is None:
        return config
    if not isinstance(nested, Mapping):
        raise ValidationConfigError(f"configuration section '{section}' must be a mapping")
    return nested


def _required_finite_number(section: Mapping[str, Any], key: str) -> float:
    if key not in section:
        raise ValidationConfigError(f"missing required validation value '{key}'")
    value = section[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationConfigError(f"validation value '{key}' must be numeric")
    number = float(value)
    if not np.isfinite(number):
        raise ValidationConfigError(f"validation value '{key}' must be finite")
    return number


def _read_aliased_number(
    section: Mapping[str, Any], primary: str, alias: str
) -> float:
    has_primary = primary in section
    has_alias = alias in section
    if not has_primary and not has_alias:
        raise ValidationConfigError(
            f"missing required validation value '{primary}'"
        )
    if has_primary and has_alias:
        primary_value = _required_finite_number(section, primary)
        alias_value = _required_finite_number(section, alias)
        if primary_value != alias_value:
            raise ValidationConfigError(
                f"'{primary}' and its alias '{alias}' have conflicting values"
            )
        return primary_value
    return _required_finite_number(section, primary if has_primary else alias)


def parse_validation_limits(config: Mapping[str, Any]) -> ValidationLimits:
    """Parse and validate a full config or direct validation section."""

    section = _config_section(config, "validation")
    min_iou = _required_finite_number(section, "min_iou")
    max_outside = _read_aliased_number(
        section, "max_outside", "max_outside_ratio"
    )
    max_center_offset = _read_aliased_number(
        section, "max_center_offset", "max_center_offset_ratio"
    )
    min_overlay_area_ratio = _required_finite_number(
        section, "min_overlay_area_ratio"
    )
    max_overlay_area_ratio = _required_finite_number(
        section, "max_overlay_area_ratio"
    )
    reject_on_failure = section.get("reject_on_failure")
    if not isinstance(reject_on_failure, bool):
        raise ValidationConfigError("reject_on_failure must be boolean")
    if not reject_on_failure:
        raise ValidationConfigError(
            "reject_on_failure must be true because unsafe overlays may never be rendered"
        )
    normalization = section.get("center_offset_normalization")
    supported = {
        "pixels",
        "mask_bbox_diagonal",
        "mask_diagonal",
        "image_diagonal",
    }
    if normalization not in supported:
        raise ValidationConfigError(
            "center_offset_normalization must be one of: pixels, "
            "mask_bbox_diagonal, mask_diagonal, image_diagonal"
        )
    if not 0 <= min_iou <= 1:
        raise ValidationConfigError("min_iou must be within [0, 1]")
    if not 0 <= max_outside <= 1:
        raise ValidationConfigError("max_outside must be within [0, 1]")
    if max_center_offset < 0:
        raise ValidationConfigError("max_center_offset must not be negative")
    if not 0 <= min_overlay_area_ratio <= 1:
        raise ValidationConfigError("min_overlay_area_ratio must be within [0, 1]")
    if not 0 <= max_overlay_area_ratio <= 1:
        raise ValidationConfigError("max_overlay_area_ratio must be within [0, 1]")
    if min_overlay_area_ratio > max_overlay_area_ratio:
        raise ValidationConfigError(
            "min_overlay_area_ratio must not exceed max_overlay_area_ratio"
        )
    return ValidationLimits(
        min_iou=min_iou,
        max_outside=max_outside,
        max_center_offset=max_center_offset,
        center_offset_normalization=normalization,
        min_overlay_area_ratio=min_overlay_area_ratio,
        max_overlay_area_ratio=max_overlay_area_ratio,
        reject_on_failure=reject_on_failure,
    )


def _normalize_overlay_mask(overlay_mask: np.ndarray, expected_shape: tuple[int, int]) -> np.ndarray:
    array = np.asarray(overlay_mask)
    if array.ndim == 3 and array.shape[2] == 1:
        array = array[..., 0]
    if array.ndim != 2:
        raise GeometryError(f"overlay mask must be 2-D, got shape {array.shape}")
    if array.shape != expected_shape:
        raise GeometryError(
            f"overlay mask shape {array.shape} does not match segmentation mask "
            f"shape {expected_shape}"
        )
    if not np.issubdtype(array.dtype, np.bool_) and not np.issubdtype(
        array.dtype, np.number
    ):
        raise GeometryError("overlay mask must have a numeric or boolean dtype")
    if np.issubdtype(array.dtype, np.floating) and not np.isfinite(array).all():
        raise GeometryError("overlay mask contains NaN or infinite values")
    binary = np.ascontiguousarray(array > 0, dtype=np.uint8)
    if not np.any(binary):
        raise GeometryError("overlay mask has no foreground pixels")
    return binary


def _mask_center(binary: np.ndarray) -> tuple[float, float]:
    moments = cv2.moments(binary, binaryImage=True)
    if moments["m00"] <= 0:
        raise GeometryError("cannot calculate the center of an empty mask")
    return (
        float(moments["m10"] / moments["m00"]),
        float(moments["m01"] / moments["m00"]),
    )


def _center_normalizer(binary: np.ndarray, mode: str) -> float:
    height, width = binary.shape
    if mode == "pixels":
        return 1.0
    if mode == "image_diagonal":
        return float(np.hypot(width, height))
    foreground = cv2.findNonZero(binary)
    if foreground is None:
        raise GeometryError("cannot normalize center offset for an empty mask")
    _, _, box_width, box_height = cv2.boundingRect(foreground)
    return float(np.hypot(box_width, box_height))


def calculate_overlay_metrics(
    segmentation_mask: np.ndarray,
    overlay_mask: np.ndarray,
    config: Mapping[str, Any],
) -> OverlayMetrics:
    """Calculate IoU, outside-area ratio, and normalized center offset."""

    limits = parse_validation_limits(config)
    target = normalize_binary_mask(segmentation_mask).astype(bool)
    overlay = _normalize_overlay_mask(overlay_mask, target.shape).astype(bool)

    intersection = int(np.count_nonzero(target & overlay))
    union = int(np.count_nonzero(target | overlay))
    outside = int(np.count_nonzero(overlay & ~target))
    overlay_area = int(np.count_nonzero(overlay))
    target_area = int(np.count_nonzero(target))

    iou = float(intersection / union)
    outside_ratio = float(outside / overlay_area)
    overlay_area_ratio = float(overlay_area / target.size)
    target_center = _mask_center(target.astype(np.uint8))
    overlay_center = _mask_center(overlay.astype(np.uint8))
    center_offset_px = float(
        np.hypot(
            overlay_center[0] - target_center[0],
            overlay_center[1] - target_center[1],
        )
    )
    normalizer = _center_normalizer(
        target.astype(np.uint8), limits.center_offset_normalization
    )
    if normalizer <= 0:
        raise GeometryError("center offset normalization distance must be positive")
    center_offset = float(center_offset_px / normalizer)

    return OverlayMetrics(
        iou=iou,
        outside_ratio=outside_ratio,
        overlay_area_ratio=overlay_area_ratio,
        center_offset=center_offset,
        center_offset_px=center_offset_px,
        center_offset_normalization=limits.center_offset_normalization,
        intersection_area_px=intersection,
        union_area_px=union,
        outside_area_px=outside,
        overlay_area_px=overlay_area,
        mask_area_px=target_area,
        overlay_center=overlay_center,
        mask_center=target_center,
    )


def validate_overlay_mask(
    segmentation_mask: np.ndarray,
    overlay_mask: np.ndarray,
    config: Mapping[str, Any],
) -> ValidationResult:
    """Apply all hard constraints to a rasterized overlay mask."""

    limits = parse_validation_limits(config)
    metrics = calculate_overlay_metrics(segmentation_mask, overlay_mask, config)
    failures: list[str] = []
    if metrics.iou < limits.min_iou:
        failures.append("iou_below_min")
    if metrics.outside_ratio > limits.max_outside:
        failures.append("outside_above_max")
    if metrics.center_offset > limits.max_center_offset:
        failures.append("center_offset_above_max")
    if metrics.overlay_area_ratio < limits.min_overlay_area_ratio:
        failures.append("overlay_area_below_min")
    if metrics.overlay_area_ratio > limits.max_overlay_area_ratio:
        failures.append("overlay_area_above_max")
    return ValidationResult(
        accepted=not failures,
        metrics=metrics,
        limits=limits,
        failures=tuple(failures),
    )


def validate_quadrilateral(
    segmentation_mask: np.ndarray,
    points: np.ndarray | Sequence[Sequence[float]],
    config: Mapping[str, Any],
) -> ValidationResult:
    """Rasterize a quadrilateral and apply all hard constraints."""

    target = normalize_binary_mask(segmentation_mask)
    overlay = rasterize_quadrilateral(points, target.shape)
    return validate_overlay_mask(target, overlay, config)


def _evaluation_rank(evaluation: CandidateEvaluation) -> tuple[float, float, float, float]:
    validation = evaluation.validation
    metrics = validation.metrics
    return (
        float(validation.passed_check_count),
        metrics.iou,
        -metrics.outside_ratio,
        -metrics.center_offset,
    )


def select_valid_quadrilateral(
    segmentation_mask: np.ndarray,
    geometry_config: Mapping[str, Any],
    validation_config: Mapping[str, Any] | None = None,
) -> QuadrilateralSelectionResult:
    """Generate, retry, measure, and hard-gate quadrilateral candidates.

    When ``validation_config`` is omitted, ``geometry_config`` is treated as a
    full configuration containing both sections.  All candidates are evaluated
    so the accepted candidate with the highest IoU is selected.  If no
    candidate passes, ``candidate`` and ``points`` are ``None``; the closest
    failed attempt is retained only under ``best_attempt`` and ``validation``.
    """

    effective_validation_config = (
        geometry_config if validation_config is None else validation_config
    )
    # Parse before geometry work so a missing hard limit can never bypass the
    # validation gate.
    parse_validation_limits(effective_validation_config)
    target = normalize_binary_mask(segmentation_mask)
    candidates = generate_quadrilateral_candidates(target, geometry_config)
    evaluations: list[CandidateEvaluation] = []
    for candidate in candidates:
        validation = validate_quadrilateral(
            target, candidate.points, effective_validation_config
        )
        evaluations.append(
            CandidateEvaluation(candidate=candidate, validation=validation)
        )

    if not evaluations:
        return QuadrilateralSelectionResult(
            accepted=False,
            candidate=None,
            validation=None,
            attempts=(),
            best_attempt=None,
            failure="no_quadrilateral_candidate",
        )

    accepted = [item for item in evaluations if item.validation.accepted]
    if accepted:
        best = max(accepted, key=_evaluation_rank)
        return QuadrilateralSelectionResult(
            accepted=True,
            candidate=best.candidate,
            validation=best.validation,
            attempts=tuple(evaluations),
            best_attempt=best,
            failure=None,
        )

    best_failed = max(evaluations, key=_evaluation_rank)
    return QuadrilateralSelectionResult(
        accepted=False,
        candidate=None,
        validation=best_failed.validation,
        attempts=tuple(evaluations),
        best_attempt=best_failed,
        failure="hard_constraints_failed",
    )


# Explicit alias used by some pipeline code.
extract_and_validate_quadrilateral = select_valid_quadrilateral
