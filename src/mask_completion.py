"""Multi-scale completion for dump-bed segmentation masks.

The trained model is native to 640 px inference.  That scale usually recovers
the complete bed, while a 960 px pass gives more conservative long-side
boundaries.  This module combines both observations without allowing the
coarser proposal to grow freely into the cab or background:

``convex_hull(seed_960 | (proposal_640 & pca_corridor)) & pca_corridor``

Every geometric threshold is supplied by ``config.yaml``.  The returned mask
is the only mask that validation and rendering should consume.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import cv2
import numpy as np


class MaskCompletionError(ValueError):
    """Raised for malformed masks or completion configuration."""


@dataclass(frozen=True)
class CompletionMetrics:
    """Quantitative audit record for one completion attempt."""

    seed_area_px: int
    proposal_area_px: int
    clipped_proposal_area_px: int
    proposal_outside_corridor_area_px: int
    corridor_area_px: int
    union_area_px: int
    hull_area_px: int
    completed_area_px: int
    added_area_px: int
    removed_seed_area_px: int
    completed_outside_corridor_area_px: int
    seed_recall_by_proposal: float
    clipped_proposal_to_seed_ratio: float
    area_growth_ratio: float
    left_extension_px: float
    right_extension_px: float
    left_extension_ratio: float
    right_extension_ratio: float
    long_span_px: float
    median_width_px: float
    close_kernel_px: int
    corridor_polygon: np.ndarray

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed_area_px": self.seed_area_px,
            "proposal_area_px": self.proposal_area_px,
            "clipped_proposal_area_px": self.clipped_proposal_area_px,
            "proposal_outside_corridor_area_px": self.proposal_outside_corridor_area_px,
            "corridor_area_px": self.corridor_area_px,
            "union_area_px": self.union_area_px,
            "hull_area_px": self.hull_area_px,
            "completed_area_px": self.completed_area_px,
            "added_area_px": self.added_area_px,
            "removed_seed_area_px": self.removed_seed_area_px,
            "completed_outside_corridor_area_px": self.completed_outside_corridor_area_px,
            "seed_recall_by_proposal": self.seed_recall_by_proposal,
            "clipped_proposal_to_seed_ratio": self.clipped_proposal_to_seed_ratio,
            "area_growth_ratio": self.area_growth_ratio,
            "left_extension_px": self.left_extension_px,
            "right_extension_px": self.right_extension_px,
            "left_extension_ratio": self.left_extension_ratio,
            "right_extension_ratio": self.right_extension_ratio,
            "long_span_px": self.long_span_px,
            "median_width_px": self.median_width_px,
            "close_kernel_px": self.close_kernel_px,
            "corridor_polygon": self.corridor_polygon.astype(float).tolist(),
        }


@dataclass(frozen=True)
class MaskCompletionResult:
    """Completed mask plus a serializable decision record."""

    mask: np.ndarray
    enabled: bool
    applied: bool
    reason: str
    significant_ends: tuple[str, ...]
    metrics: CompletionMetrics

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "applied": self.applied,
            "reason": self.reason,
            "significant_ends": list(self.significant_ends),
            "output_area_px": int(np.count_nonzero(self.mask)),
            "metrics": self.metrics.to_dict(),
        }


@dataclass(frozen=True)
class _CorridorGeometry:
    center: np.ndarray
    long_axis: np.ndarray
    short_axis: np.ndarray
    u_min: float
    u_max: float
    long_span: float
    lower_line: tuple[float, float]
    upper_line: tuple[float, float]
    median_width: float
    polygon: np.ndarray


def _section(config: Mapping[str, Any]) -> Mapping[str, Any]:
    if not isinstance(config, Mapping):
        raise MaskCompletionError("mask completion configuration must be a mapping")
    section = config.get("mask_completion", config)
    if not isinstance(section, Mapping):
        raise MaskCompletionError("config.mask_completion must be a mapping")
    return section


def _boolean(section: Mapping[str, Any], key: str) -> bool:
    value = section.get(key)
    if not isinstance(value, bool):
        raise MaskCompletionError(f"mask_completion.{key} must be boolean")
    return value


def _number(
    section: Mapping[str, Any],
    key: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
    integer: bool = False,
) -> float:
    value = section.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MaskCompletionError(f"mask_completion.{key} must be numeric")
    number = float(value)
    if not np.isfinite(number):
        raise MaskCompletionError(f"mask_completion.{key} must be finite")
    if minimum is not None and number < minimum:
        raise MaskCompletionError(
            f"mask_completion.{key} must be >= {minimum}"
        )
    if maximum is not None and number > maximum:
        raise MaskCompletionError(
            f"mask_completion.{key} must be <= {maximum}"
        )
    if integer and int(number) != number:
        raise MaskCompletionError(f"mask_completion.{key} must be an integer")
    return number


def _binary_mask(mask: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(mask)
    if array.ndim == 3 and array.shape[2] == 1:
        array = array[..., 0]
    if array.ndim != 2:
        raise MaskCompletionError(f"{name} must be a 2-D mask")
    if array.size == 0:
        raise MaskCompletionError(f"{name} must not be empty")
    if not np.issubdtype(array.dtype, np.bool_) and not np.issubdtype(
        array.dtype, np.number
    ):
        raise MaskCompletionError(f"{name} must be numeric or boolean")
    if np.issubdtype(array.dtype, np.floating) and not np.isfinite(array).all():
        raise MaskCompletionError(f"{name} contains NaN or infinite values")
    binary = np.ascontiguousarray(array > 0, dtype=np.uint8)
    if not np.any(binary):
        raise MaskCompletionError(f"{name} has no foreground pixels")
    return binary


def _largest_component(mask: np.ndarray) -> np.ndarray:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        np.ascontiguousarray(mask > 0, dtype=np.uint8), connectivity=8
    )
    if count <= 1:
        return np.ascontiguousarray(mask > 0, dtype=np.uint8)
    label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return np.ascontiguousarray(labels == label, dtype=np.uint8)


def _robust_line(
    x: np.ndarray,
    y: np.ndarray,
    *,
    iterations: int,
    sigma: float,
    minimum_scale: float,
) -> tuple[float, float]:
    if x.size < 2 or y.size != x.size:
        raise MaskCompletionError("not enough boundary samples to fit a corridor")
    keep = np.ones(x.size, dtype=bool)
    slope = 0.0
    intercept = float(np.mean(y))
    for _ in range(iterations):
        if int(np.count_nonzero(keep)) < 2:
            raise MaskCompletionError("robust boundary fitting rejected all samples")
        slope, intercept = np.polyfit(x[keep], y[keep], 1)
        residual = y - (slope * x + intercept)
        scale = max(
            minimum_scale,
            1.4826 * float(np.median(np.abs(residual[keep]))),
        )
        keep = np.abs(residual) <= sigma * scale
    return float(slope), float(intercept)


def _point_from_uv(geometry: _CorridorGeometry, u: float, v: float) -> np.ndarray:
    return (
        geometry.center
        + float(u) * geometry.long_axis
        + float(v) * geometry.short_axis
    )


def _fit_corridor(seed: np.ndarray, section: Mapping[str, Any]) -> _CorridorGeometry:
    rows, columns = np.nonzero(seed > 0)
    points = np.column_stack((columns, rows)).astype(np.float64)
    center = points.mean(axis=0)
    covariance = np.cov((points - center).T)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    long_axis = eigenvectors[:, int(np.argmax(eigenvalues))].astype(np.float64)
    if long_axis[0] < 0:
        long_axis *= -1.0
    short_axis = np.asarray([-long_axis[1], long_axis[0]], dtype=np.float64)
    relative = points - center
    u = relative @ long_axis
    v = relative @ short_axis

    axis_percentile = _number(
        section, "axis_percentile", minimum=0.0, maximum=25.0
    )
    u_min, u_max = np.percentile(u, [axis_percentile, 100.0 - axis_percentile])
    long_span = float(u_max - u_min)
    if long_span <= 0:
        raise MaskCompletionError("seed mask has a degenerate long axis")

    inner_margin = _number(
        section, "edge_fit_inner_margin_ratio", minimum=0.0, maximum=0.45
    )
    bin_count = int(_number(section, "edge_fit_bin_count", minimum=4, integer=True))
    edge_percentile = _number(
        section, "edge_fit_percentile", minimum=0.0, maximum=25.0
    )
    min_points = int(
        _number(section, "edge_fit_min_points_per_bin", minimum=2, integer=True)
    )
    centers = np.linspace(
        u_min + inner_margin * long_span,
        u_max - inner_margin * long_span,
        bin_count,
    )
    half_width = long_span / float(bin_count)
    sample_u: list[float] = []
    lower_v: list[float] = []
    upper_v: list[float] = []
    for bin_center in centers:
        selected = np.abs(u - bin_center) <= half_width
        if int(np.count_nonzero(selected)) < min_points:
            continue
        sample_u.append(float(bin_center))
        lower_v.append(float(np.percentile(v[selected], edge_percentile)))
        upper_v.append(float(np.percentile(v[selected], 100.0 - edge_percentile)))

    fit_iterations = int(
        _number(section, "robust_fit_iterations", minimum=1, integer=True)
    )
    fit_sigma = _number(section, "robust_fit_sigma", minimum=0.1)
    fit_min_scale = _number(section, "robust_fit_min_scale_px", minimum=0.0)
    samples = np.asarray(sample_u, dtype=np.float64)
    lower_line = _robust_line(
        samples,
        np.asarray(lower_v, dtype=np.float64),
        iterations=fit_iterations,
        sigma=fit_sigma,
        minimum_scale=fit_min_scale,
    )
    upper_line = _robust_line(
        samples,
        np.asarray(upper_v, dtype=np.float64),
        iterations=fit_iterations,
        sigma=fit_sigma,
        minimum_scale=fit_min_scale,
    )
    widths = (
        upper_line[0] * samples
        + upper_line[1]
        - lower_line[0] * samples
        - lower_line[1]
    )
    median_width = float(np.median(widths))
    if median_width <= 0:
        raise MaskCompletionError("fitted corridor has a non-positive width")

    extension = _number(
        section, "max_end_extension_ratio", minimum=0.0, maximum=1.0
    )
    side_margin = _number(
        section, "side_margin_ratio", minimum=0.0, maximum=0.25
    ) * median_width
    extended_min = float(u_min - extension * long_span)
    extended_max = float(u_max + extension * long_span)

    def lower(boundary_u: float) -> float:
        return lower_line[0] * boundary_u + lower_line[1] - side_margin

    def upper(boundary_u: float) -> float:
        return upper_line[0] * boundary_u + upper_line[1] + side_margin

    geometry = _CorridorGeometry(
        center=center,
        long_axis=long_axis,
        short_axis=short_axis,
        u_min=float(u_min),
        u_max=float(u_max),
        long_span=long_span,
        lower_line=lower_line,
        upper_line=upper_line,
        median_width=median_width,
        polygon=np.empty((4, 2), dtype=np.float32),
    )
    polygon = np.asarray(
        [
            _point_from_uv(geometry, extended_min, lower(extended_min)),
            _point_from_uv(geometry, extended_max, lower(extended_max)),
            _point_from_uv(geometry, extended_max, upper(extended_max)),
            _point_from_uv(geometry, extended_min, upper(extended_min)),
        ],
        dtype=np.float32,
    )
    return _CorridorGeometry(
        center=geometry.center,
        long_axis=geometry.long_axis,
        short_axis=geometry.short_axis,
        u_min=geometry.u_min,
        u_max=geometry.u_max,
        long_span=geometry.long_span,
        lower_line=geometry.lower_line,
        upper_line=geometry.upper_line,
        median_width=geometry.median_width,
        polygon=polygon,
    )


def _rasterize_polygon(shape: Sequence[int], polygon: np.ndarray) -> np.ndarray:
    height, width = int(shape[0]), int(shape[1])
    output = np.zeros((height, width), dtype=np.uint8)
    cv2.fillConvexPoly(
        output,
        np.rint(polygon).astype(np.int32),
        color=1,
        lineType=cv2.LINE_8,
    )
    if not np.any(output):
        raise MaskCompletionError("completion corridor does not overlap the image")
    return output


def _projection_limits(
    mask: np.ndarray,
    geometry: _CorridorGeometry,
    percentile: float,
) -> tuple[float, float]:
    rows, columns = np.nonzero(mask > 0)
    if columns.size == 0:
        raise MaskCompletionError("cannot project an empty mask")
    points = np.column_stack((columns, rows)).astype(np.float64)
    projected = (points - geometry.center) @ geometry.long_axis
    low, high = np.percentile(projected, [percentile, 100.0 - percentile])
    return float(low), float(high)


def _close_kernel(section: Mapping[str, Any], median_width: float) -> int:
    ratio = _number(section, "close_kernel_ratio", minimum=0.0, maximum=0.25)
    minimum = int(
        _number(section, "close_kernel_min_px", minimum=1, integer=True)
    )
    maximum = int(
        _number(section, "close_kernel_max_px", minimum=1, integer=True)
    )
    if minimum > maximum:
        raise MaskCompletionError(
            "mask_completion.close_kernel_min_px must not exceed close_kernel_max_px"
        )
    if minimum % 2 == 0 or maximum % 2 == 0:
        raise MaskCompletionError("completion close kernel bounds must be odd")
    candidate = int(round(median_width * ratio))
    candidate = max(minimum, min(maximum, candidate))
    if candidate % 2 == 0:
        candidate = candidate + 1 if candidate < maximum else candidate - 1
    return candidate


def _metrics(
    *,
    seed: np.ndarray,
    proposal: np.ndarray,
    clipped_proposal: np.ndarray,
    corridor: np.ndarray,
    union: np.ndarray,
    hull: np.ndarray,
    completed: np.ndarray,
    geometry: _CorridorGeometry,
    close_kernel: int,
    proposal_percentile: float,
) -> CompletionMetrics:
    seed_area = int(np.count_nonzero(seed))
    proposal_area = int(np.count_nonzero(proposal))
    clipped_area = int(np.count_nonzero(clipped_proposal))
    completed_area = int(np.count_nonzero(completed))
    intersection = int(np.count_nonzero((seed > 0) & (clipped_proposal > 0)))
    proposal_low, proposal_high = _projection_limits(
        clipped_proposal, geometry, proposal_percentile
    )
    left_extension = max(0.0, geometry.u_min - proposal_low)
    right_extension = max(0.0, proposal_high - geometry.u_max)
    return CompletionMetrics(
        seed_area_px=seed_area,
        proposal_area_px=proposal_area,
        clipped_proposal_area_px=clipped_area,
        proposal_outside_corridor_area_px=int(
            np.count_nonzero((proposal > 0) & (corridor == 0))
        ),
        corridor_area_px=int(np.count_nonzero(corridor)),
        union_area_px=int(np.count_nonzero(union)),
        hull_area_px=int(np.count_nonzero(hull)),
        completed_area_px=completed_area,
        added_area_px=int(np.count_nonzero((completed > 0) & (seed == 0))),
        removed_seed_area_px=int(np.count_nonzero((seed > 0) & (completed == 0))),
        completed_outside_corridor_area_px=int(
            np.count_nonzero((completed > 0) & (corridor == 0))
        ),
        seed_recall_by_proposal=float(intersection / seed_area),
        clipped_proposal_to_seed_ratio=float(clipped_area / seed_area),
        area_growth_ratio=float((completed_area - seed_area) / seed_area),
        left_extension_px=left_extension,
        right_extension_px=right_extension,
        left_extension_ratio=float(left_extension / geometry.long_span),
        right_extension_ratio=float(right_extension / geometry.long_span),
        long_span_px=geometry.long_span,
        median_width_px=geometry.median_width,
        close_kernel_px=close_kernel,
        corridor_polygon=geometry.polygon.copy(),
    )


def complete_multiscale_mask(
    seed_mask: np.ndarray,
    proposal_mask: np.ndarray,
    config: Mapping[str, Any],
) -> MaskCompletionResult:
    """Complete flatly truncated bed ends using two segmentation scales.

    ``seed_mask`` is the conservative 960 px result and ``proposal_mask`` is
    the model-native 640 px result.  The function is deterministic and does
    not inspect image colour, which prevents dark road, shadows, or nearby
    vehicles from independently growing the mask.
    """

    section = _section(config)
    enabled = _boolean(section, "enabled")
    seed = _largest_component(_binary_mask(seed_mask, "seed_mask"))
    proposal = _largest_component(_binary_mask(proposal_mask, "proposal_mask"))
    if seed.shape != proposal.shape:
        raise MaskCompletionError(
            f"seed/proposal mask shapes differ: {seed.shape} vs {proposal.shape}"
        )

    geometry = _fit_corridor(seed, section)
    corridor = _rasterize_polygon(seed.shape, geometry.polygon)
    clipped_proposal = np.ascontiguousarray(
        (proposal > 0) & (corridor > 0), dtype=np.uint8
    )
    if not np.any(clipped_proposal):
        raise MaskCompletionError("proposal mask does not overlap the fitted corridor")

    union = _largest_component((seed | clipped_proposal).astype(np.uint8))
    contour_list, _ = cv2.findContours(
        union, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    if not contour_list:
        raise MaskCompletionError("mask union has no external contour")
    hull_contour = cv2.convexHull(max(contour_list, key=cv2.contourArea))
    hull = np.zeros_like(seed)
    cv2.fillConvexPoly(hull, hull_contour, color=1, lineType=cv2.LINE_8)
    hull &= corridor

    close_kernel = _close_kernel(section, geometry.median_width)
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (close_kernel, close_kernel)
    )
    completed = cv2.morphologyEx(hull, cv2.MORPH_CLOSE, kernel)
    completed &= corridor
    completed = _largest_component(completed)

    proposal_percentile = _number(
        section, "proposal_end_percentile", minimum=0.0, maximum=25.0
    )
    metrics = _metrics(
        seed=seed,
        proposal=proposal,
        clipped_proposal=clipped_proposal,
        corridor=corridor,
        union=union,
        hull=hull,
        completed=completed,
        geometry=geometry,
        close_kernel=close_kernel,
        proposal_percentile=proposal_percentile,
    )
    minimum_recall = _number(
        section, "min_seed_recall_by_proposal", minimum=0.0, maximum=1.0
    )
    maximum_proposal_ratio = _number(
        section, "max_clipped_proposal_to_seed_ratio", minimum=1.0
    )
    significant_ratio = _number(
        section, "min_significant_extension_ratio", minimum=0.0, maximum=1.0
    )
    significant: list[str] = []
    if metrics.left_extension_ratio >= significant_ratio:
        significant.append("left")
    if metrics.right_extension_ratio >= significant_ratio:
        significant.append("right")

    reason = "completed"
    applied = True
    output = completed
    if not enabled:
        reason = "disabled"
        applied = False
        output = seed
    elif metrics.seed_recall_by_proposal < minimum_recall:
        reason = "proposal_seed_recall_below_min"
        applied = False
        output = seed
    elif metrics.clipped_proposal_to_seed_ratio > maximum_proposal_ratio:
        reason = "proposal_area_above_max"
        applied = False
        output = seed
    elif not significant:
        reason = "no_significant_end_extension"
        applied = False
        output = seed

    return MaskCompletionResult(
        mask=np.ascontiguousarray(output > 0, dtype=np.bool_),
        enabled=enabled,
        applied=applied,
        reason=reason,
        significant_ends=tuple(significant),
        metrics=metrics,
    )


__all__ = [
    "CompletionMetrics",
    "MaskCompletionError",
    "MaskCompletionResult",
    "complete_multiscale_mask",
]
