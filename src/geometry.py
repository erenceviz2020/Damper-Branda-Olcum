"""Geometry helpers for converting segmentation masks into quadrilaterals.

The module deliberately does not decide whether a quadrilateral is safe to
render.  It generates candidates in the exact order configured by the caller;
``src.validate`` applies the hard acceptance constraints.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import cv2
import numpy as np


class GeometryError(ValueError):
    """Base exception for invalid masks, configuration, or geometry."""


class GeometryConfigError(GeometryError):
    """Raised when the geometry configuration is incomplete or invalid."""


class QuadrilateralNotFoundError(GeometryError):
    """Raised when no configured extraction attempt yields a quadrilateral."""


@dataclass(frozen=True)
class QuadrilateralCandidate:
    """A four-corner candidate produced by one configured extraction attempt.

    Points are always ordered ``top-left, top-right, bottom-right,
    bottom-left`` and stored as ``float32`` image coordinates.
    """

    points: np.ndarray
    strategy: str
    attempt_index: int
    parameters: Mapping[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""

        return {
            "points": self.points.astype(float).tolist(),
            "strategy": self.strategy,
            "attempt_index": self.attempt_index,
            "parameters": dict(self.parameters),
        }


def _config_section(config: Mapping[str, Any], section: str) -> Mapping[str, Any]:
    if not isinstance(config, Mapping):
        raise GeometryConfigError("configuration must be a mapping")
    nested = config.get(section)
    if nested is None:
        return config
    if not isinstance(nested, Mapping):
        raise GeometryConfigError(f"configuration section '{section}' must be a mapping")
    return nested


def normalize_binary_mask(mask: np.ndarray) -> np.ndarray:
    """Normalize a 2-D binary-like mask to contiguous ``uint8`` values 0/1.

    Any positive numeric value is foreground.  An empty foreground is rejected
    because a quadrilateral cannot be derived from it.
    """

    array = np.asarray(mask)
    if array.ndim == 3 and array.shape[2] == 1:
        array = array[..., 0]
    if array.ndim != 2:
        raise GeometryError(f"mask must be 2-D, got shape {array.shape}")
    if array.size == 0:
        raise GeometryError("mask must not be empty")
    if not np.issubdtype(array.dtype, np.bool_) and not np.issubdtype(
        array.dtype, np.number
    ):
        raise GeometryError(f"mask must have a numeric or boolean dtype, got {array.dtype}")
    if np.issubdtype(array.dtype, np.floating) and not np.isfinite(array).all():
        raise GeometryError("mask contains NaN or infinite values")

    binary = np.ascontiguousarray(array > 0, dtype=np.uint8)
    if not np.any(binary):
        raise GeometryError("mask has no foreground pixels")
    return binary


def _signed_polygon_area(points: np.ndarray) -> float:
    x = points[:, 0]
    y = points[:, 1]
    return float((np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2.0)


def order_quadrilateral(points: np.ndarray | Sequence[Sequence[float]]) -> np.ndarray:
    """Validate and order four convex points for perspective operations.

    The returned order is top-left, top-right, bottom-right, bottom-left.  The
    function rejects duplicate, collinear, and concave inputs rather than
    silently producing an invalid perspective transform.
    """

    array = np.asarray(points, dtype=np.float32)
    if array.shape != (4, 2):
        raise GeometryError(f"quadrilateral points must have shape (4, 2), got {array.shape}")
    if not np.isfinite(array).all():
        raise GeometryError("quadrilateral contains NaN or infinite coordinates")
    if np.unique(array, axis=0).shape[0] != 4:
        raise GeometryError("quadrilateral points must be unique")

    center = array.mean(axis=0)
    angles = np.arctan2(array[:, 1] - center[1], array[:, 0] - center[0])
    ordered = array[np.argsort(angles)]
    ordered = np.roll(ordered, -int(np.argmin(ordered.sum(axis=1))), axis=0)

    # Image coordinates have a downward-positive y axis. TL->TR->BR->BL has a
    # positive signed area in that coordinate system.
    if _signed_polygon_area(ordered) < 0:
        ordered = ordered[[0, 3, 2, 1]]

    cross_products: list[float] = []
    for index in range(4):
        edge_a = ordered[(index + 1) % 4] - ordered[index]
        edge_b = ordered[(index + 2) % 4] - ordered[(index + 1) % 4]
        cross_products.append(
            float(edge_a[0] * edge_b[1] - edge_a[1] * edge_b[0])
        )
    crosses = np.asarray(cross_products)
    if not (np.all(crosses > 0) or np.all(crosses < 0)):
        raise GeometryError("quadrilateral must be strictly convex")
    if _signed_polygon_area(ordered) == 0:
        raise GeometryError("quadrilateral area must be positive")

    return np.ascontiguousarray(ordered, dtype=np.float32)


def rasterize_quadrilateral(
    points: np.ndarray | Sequence[Sequence[float]],
    image_shape: Sequence[int],
) -> np.ndarray:
    """Rasterize a quadrilateral as a 0/1 ``uint8`` mask."""

    if len(image_shape) < 2:
        raise GeometryError("image_shape must contain height and width")
    height, width = int(image_shape[0]), int(image_shape[1])
    if height <= 0 or width <= 0:
        raise GeometryError("image_shape height and width must be positive")

    ordered = order_quadrilateral(points)
    integer_points = np.rint(ordered).astype(np.int32)
    output = np.zeros((height, width), dtype=np.uint8)
    cv2.fillConvexPoly(output, integer_points, color=1, lineType=cv2.LINE_8)
    if not np.any(output):
        raise GeometryError("quadrilateral does not rasterize to any image pixels")
    return output


# A concise alias for callers that work exclusively with masks.
quadrilateral_to_mask = rasterize_quadrilateral


def expand_quadrilateral(
    points: np.ndarray | Sequence[Sequence[float]],
    *,
    scale: float = 1.0,
    padding_px: float = 0.0,
) -> np.ndarray:
    """Grow a quadrilateral outward around its centroid.

    ``scale`` multiplies each corner's distance from the centroid and
    ``padding_px`` then pushes every corner a fixed extra distance along the
    same direction.  This produces the "safety margin" tarp polygon: the same
    perspective shape, slightly larger, with straight edges preserved.
    """

    if not np.isfinite(scale) or scale <= 0:
        raise GeometryError("expansion scale must be a positive finite number")
    if not np.isfinite(padding_px) or padding_px < 0:
        raise GeometryError("expansion padding_px must not be negative")

    ordered = order_quadrilateral(points)
    center = ordered.mean(axis=0)
    offsets = ordered - center
    lengths = np.linalg.norm(offsets, axis=1, keepdims=True)
    if np.any(lengths <= 0):
        raise GeometryError("quadrilateral corners must not coincide with the centroid")
    directions = offsets / lengths
    expanded = center + offsets * float(scale) + directions * float(padding_px)
    return order_quadrilateral(expanded)


def quadrilateral_mask_coverage(
    points: np.ndarray | Sequence[Sequence[float]],
    mask: np.ndarray,
) -> float:
    """Return the fraction of mask foreground covered by the quadrilateral."""

    binary = normalize_binary_mask(mask)
    overlay = rasterize_quadrilateral(points, binary.shape)
    mask_area = int(np.count_nonzero(binary))
    covered = int(np.count_nonzero((binary > 0) & (overlay > 0)))
    return float(covered / mask_area)


def mask_enclosing_quadrilateral(
    mask: np.ndarray,
    padding_px: float = 0.0,
) -> np.ndarray:
    """Return a padded rotated rectangle enclosing every foreground pixel.

    ``cv2.minAreaRect`` operates on pixel centres, so both dimensions grow by
    one pixel to account for the half-pixel extent on either side before the
    configured padding is added.  Guaranteed to cover the entire mask, which
    makes it the corrective fallback when a fitted quadrilateral misses part
    of the detected load area.
    """

    binary = normalize_binary_mask(mask)
    rows, columns = np.nonzero(binary > 0)
    coordinates = np.column_stack((columns, rows)).astype(np.float32)
    (center_x, center_y), (rect_width, rect_height), angle = cv2.minAreaRect(coordinates)
    extent_padding = float(padding_px) + 0.5
    padded_size = (
        max(float(rect_width), 1.0) + 2.0 * extent_padding,
        max(float(rect_height), 1.0) + 2.0 * extent_padding,
    )
    box = cv2.boxPoints(((center_x, center_y), padded_size, angle))
    return order_quadrilateral(box.astype(np.float32))


def _line_intersection(
    a1: np.ndarray, a2: np.ndarray, b1: np.ndarray, b2: np.ndarray
) -> np.ndarray | None:
    """Intersect infinite lines (a1,a2) and (b1,b2); None when near-parallel."""

    direction_a = a2 - a1
    direction_b = b2 - b1
    cross = float(direction_a[0] * direction_b[1] - direction_a[1] * direction_b[0])
    if abs(cross) < 1e-9:
        return None
    offset = b1 - a1
    t = float(offset[0] * direction_b[1] - offset[1] * direction_b[0]) / cross
    return a1 + direction_a * t


def minimal_enclosing_quadrilateral(mask: np.ndarray) -> np.ndarray:
    """Fit a tight convex quadrilateral that contains every foreground pixel.

    Unlike ``cv2.minAreaRect`` this is not restricted to a rectangle, so a
    perspective-distorted (trapezoidal) load area is enclosed without large
    corner overshoot.  Classic greedy reduction: repeatedly delete the hull
    edge whose removal (extending its two neighbours to their intersection)
    adds the least area, until four edges remain.

    Raises :class:`GeometryError` when the hull cannot be reduced to a valid
    convex quadrilateral; callers should then fall back to
    :func:`mask_enclosing_quadrilateral`.
    """

    binary = normalize_binary_mask(mask)
    points = cv2.findNonZero(binary)
    if points is None:
        raise GeometryError("mask has no foreground pixels")
    hull = cv2.convexHull(points.reshape(-1, 2).astype(np.float32)).reshape(-1, 2)
    if hull.shape[0] < 3:
        raise GeometryError("mask hull is degenerate")

    vertices = [vertex.astype(np.float64) for vertex in hull]
    if len(vertices) == 3:
        raise GeometryError("triangular hull cannot form an enclosing quadrilateral")

    while len(vertices) > 4:
        count = len(vertices)
        best_index: int | None = None
        best_point: np.ndarray | None = None
        best_added_area = np.inf
        for index in range(count):
            # Remove edge (v[index], v[index+1]) by extending the previous and
            # next edges to their intersection point.
            previous_start = vertices[(index - 1) % count]
            previous_end = vertices[index]
            next_start = vertices[(index + 1) % count]
            next_end = vertices[(index + 2) % count]
            intersection = _line_intersection(
                previous_start, previous_end, next_end, next_start
            )
            if intersection is None:
                continue
            # The intersection must lie beyond both edge endpoints, otherwise
            # replacing the edge would cut into the hull.
            direction_previous = previous_end - previous_start
            direction_next = next_start - next_end
            along_previous = float(
                np.dot(intersection - previous_end, direction_previous)
            )
            along_next = float(np.dot(intersection - next_start, direction_next))
            if along_previous < 0 or along_next < 0:
                continue
            added_area = 0.5 * abs(
                float(
                    np.cross(previous_end - intersection, next_start - intersection)
                )
            )
            if added_area < best_added_area:
                best_added_area = added_area
                best_index = index
                best_point = intersection
        if best_index is None or best_point is None:
            raise GeometryError("hull could not be reduced to a quadrilateral")
        removed_first = best_index
        removed_second = (best_index + 1) % len(vertices)
        replacement = [best_point]
        remaining = [
            vertex
            for position, vertex in enumerate(vertices)
            if position not in (removed_first, removed_second)
        ]
        # Preserve winding order: insert the new corner where the edge was.
        insert_at = removed_first if removed_second > removed_first else 0
        vertices = remaining[:insert_at] + replacement + remaining[insert_at:]

    return order_quadrilateral(np.asarray(vertices, dtype=np.float32))


def _fit_support_line(
    points: np.ndarray,
    center: np.ndarray,
    axis: np.ndarray,
    normal: np.ndarray,
    *,
    outward_sign: float,
    band_fraction: float = 0.22,
    inner_fraction: float = 0.80,
    min_points: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    """Fit one boundary line: points near the extreme along ``normal``.

    Returns ``(anchor, direction, chain, quality)``.  ``chain`` holds the
    boundary points the line was actually fitted to, so callers can place the
    line relative to that wall instead of the whole contour.  End-cap points
    (the outer part
    of the ``axis`` range) are excluded so a sloping load tip cannot drag the
    line away from the physical edge.  ``quality`` reports the robust residual
    ``sigma_px`` and the ``inlier_fraction`` kept by the trimmed refits so
    callers can reject chains that are not actually straight.
    """

    projections_normal = (points - center) @ normal
    projections_axis = (points - center) @ axis
    extreme = projections_normal.max() if outward_sign > 0 else projections_normal.min()
    span = float(projections_normal.max() - projections_normal.min())
    if span <= 0:
        raise GeometryError("mask is degenerate along its short axis")
    band = band_fraction * span
    axis_span = float(projections_axis.max() - projections_axis.min())
    axis_center = float((projections_axis.max() + projections_axis.min()) / 2.0)
    axis_limit = 0.5 * inner_fraction * axis_span
    if outward_sign > 0:
        in_band = projections_normal >= extreme - band
    else:
        in_band = projections_normal <= extreme + band
    in_inner = np.abs(projections_axis - axis_center) <= axis_limit
    chain = points[in_band & in_inner]
    if chain.shape[0] < min_points:
        chain = points[in_band]
    if chain.shape[0] < min_points:
        raise GeometryError("not enough boundary points to fit a wall line")
    initial_count = int(chain.shape[0])

    def fit(sample: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        fitted = np.asarray(
            cv2.fitLine(sample.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01)
        ).ravel()
        line_direction = np.asarray(fitted[:2], dtype=np.float64)
        line_anchor = np.asarray(fitted[2:4], dtype=np.float64)
        norm = float(np.linalg.norm(line_direction))
        if norm <= 0:
            raise GeometryError("wall line fit produced a zero direction")
        return line_anchor, line_direction / norm

    # Trimmed refits lock onto the dominant straight segment so a load heap
    # sloping through the band cannot tilt the fitted line.
    anchor, direction = fit(chain)
    for _ in range(3):
        perpendicular = np.asarray([-direction[1], direction[0]])
        distances = np.abs((chain - anchor) @ perpendicular)
        sigma = float(np.median(distances)) * 1.4826
        threshold = max(1.5, 2.5 * sigma)
        keep = distances <= threshold
        if int(keep.sum()) < min_points or bool(keep.all()):
            break
        chain = chain[keep]
        anchor, direction = fit(chain)

    perpendicular = np.asarray([-direction[1], direction[0]])
    residuals = np.abs((chain - anchor) @ perpendicular)
    quality = {
        "sigma_px": float(np.median(residuals)) * 1.4826,
        "inlier_fraction": float(chain.shape[0] / max(initial_count, 1)),
    }
    if float(direction @ axis) < 0:
        direction = -direction
    return anchor, direction, chain, quality


def _push_line_outward(
    anchor: np.ndarray,
    direction: np.ndarray,
    outward: np.ndarray,
    points: np.ndarray,
    padding_px: float,
    quantile: float = 1.0,
) -> np.ndarray:
    """Place the line along ``outward`` relative to ``points``.

    ``quantile`` = 1.0 keeps the historic enclosing behaviour: the line is
    pushed out until every point is inside.  A single bulge in the boundary
    therefore displaces the whole straight edge, which makes the tarp
    circumscribe the bed instead of resting on it.  A lower quantile places
    the line on the wall itself (0.5 = median, i.e. as many boundary points
    outside as inside), which is what "the tarp edge sits on the bed rim"
    means geometrically.
    """

    distances = (points - anchor) @ outward
    if quantile >= 1.0:
        # Historic behaviour, including the clamp that never pulls a line in.
        shift = max(float(distances.max()), 0.0)
    else:
        shift = float(np.quantile(distances, float(quantile)))
    return anchor + outward * (shift + float(padding_px))


def _end_cap_chains(
    points: np.ndarray,
    center: np.ndarray,
    axis: np.ndarray,
    *,
    band_fraction: float = 0.10,
    min_points: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Boundary points belonging to the front and back end walls.

    The end cuts are perpendicular to ``axis``, so they must be placed against
    the points of their own end wall only; measuring a quantile over the whole
    contour would sample the length of the bed instead of its end.
    """

    projections = (points - center) @ axis
    span = float(projections.max() - projections.min())
    if span <= 0:
        raise GeometryError("mask is degenerate along its long axis")
    band = band_fraction * span

    def chain(outer_limit: float, *, front: bool) -> np.ndarray:
        selected = points[
            projections >= outer_limit if front else projections <= outer_limit
        ]
        return selected if selected.shape[0] >= min_points else points

    return (
        chain(float(projections.max()) - band, front=True),
        chain(float(projections.min()) + band, front=False),
    )


def wall_fit_quadrilateral(
    mask: np.ndarray,
    padding_px: float = 0.0,
    edge_quantile: float = 1.0,
    fit_ends: bool = False,
) -> np.ndarray:
    """Fit the tarp the way a physical one lies: sides on the walls, flat ends.

    The two long edges are robust lines fitted to the mask boundary chains
    along the load's long axis (following the real perspective of the side
    walls).  By default the two ends are straight cuts perpendicular to that
    axis: a sloping load surface or a slanted heap edge can therefore never
    produce a diagonal tarp end — the result is a regular four-sided shape
    aligned with the damper body in every frame.

    ``edge_quantile`` decides where each of the four straight lines sits
    relative to the boundary points of its own wall: 1.0 pushes it outward
    until every mask pixel is enclosed (a tarp that circumscribes the bed),
    lower values rest the line on the wall itself.  Each line is placed
    against its own chain, so a bulge at one corner can no longer displace a
    whole edge.  The safety padding is added on top either way.

    ``fit_ends`` fits the two end lines to their own boundary chains instead
    of cutting them perpendicular to the long axis, so the tarp follows an
    end wall that perspective renders slanted.  The result is still a
    four-sided, straight-edged shape.
    """

    binary = normalize_binary_mask(mask)
    contours, _ = cv2.findContours(
        binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    if not contours:
        raise GeometryError("mask has no contour")
    contour = max(contours, key=cv2.contourArea)
    points = contour.reshape(-1, 2).astype(np.float64)
    if points.shape[0] < 24:
        raise GeometryError("contour too small for wall fitting")

    center = points.mean(axis=0)
    # The long axis comes from the minimum-area rectangle, whose sides rest on
    # the physical walls by construction.  PCA is deliberately avoided here:
    # for a near-square load area its principal axis drifts toward the
    # diagonal, which would rotate the fitted "walls" and the whole tarp.
    box = cv2.boxPoints(cv2.minAreaRect(points.astype(np.float32))).astype(np.float64)
    first_edge = box[1] - box[0]
    second_edge = box[2] - box[1]
    axis = (
        first_edge
        if float(np.linalg.norm(first_edge)) >= float(np.linalg.norm(second_edge))
        else second_edge
    )
    axis_norm = float(np.linalg.norm(axis))
    if axis_norm <= 0:
        raise GeometryError("mask bounding rectangle is degenerate")
    axis = axis / axis_norm
    normal = np.asarray([-axis[1], axis[0]], dtype=np.float64)

    quantile = float(edge_quantile)
    if not 0.0 < quantile <= 1.0:
        raise GeometryConfigError("edge_quantile must be within (0, 1]")

    def push_along_own_perpendicular(
        anchor: np.ndarray, direction: np.ndarray, chain: np.ndarray
    ) -> np.ndarray:
        # Push along the line's own perpendicular; using a global axis would
        # mix in along-line displacement for slanted lines and inflate the
        # enclosure shift.  The reference points are this wall's own chain:
        # against the full contour a quantile would be meaningless, since the
        # opposite wall sits far on the inward side.
        outward = np.asarray([-direction[1], direction[0]], dtype=np.float64)
        if float((anchor - center) @ outward) < 0:
            outward = -outward
        reference = chain if quantile < 1.0 else points
        return _push_line_outward(
            anchor, direction, outward, reference, padding_px, quantile
        )

    top_anchor, top_direction, top_chain, _ = _fit_support_line(
        points, center, axis, normal, outward_sign=+1.0
    )
    bottom_anchor, bottom_direction, bottom_chain, _ = _fit_support_line(
        points, center, axis, normal, outward_sign=-1.0
    )
    top_anchor = push_along_own_perpendicular(top_anchor, top_direction, top_chain)
    bottom_anchor = push_along_own_perpendicular(
        bottom_anchor, bottom_direction, bottom_chain
    )

    if fit_ends:
        # The end walls are fitted exactly like the side walls, only with the
        # roles of the two axes swapped: the band is taken along the long axis
        # (so it selects one end) and the inner trim runs across the short one
        # (so the side-wall corners cannot drag the line).  A perspective view
        # renders the physical end wall slanted, and only a fitted line can
        # follow it.
        front_anchor, front_direction, front_chain, _ = _fit_support_line(
            points, center, normal, axis, outward_sign=+1.0,
            band_fraction=0.08, inner_fraction=0.70,
        )
        back_anchor, back_direction, back_chain, _ = _fit_support_line(
            points, center, normal, axis, outward_sign=-1.0,
            band_fraction=0.08, inner_fraction=0.70,
        )
        front_anchor = push_along_own_perpendicular(
            front_anchor, front_direction, front_chain
        )
        back_anchor = push_along_own_perpendicular(
            back_anchor, back_direction, back_chain
        )
    else:
        # End cuts perpendicular to the long axis, through the extreme points.
        # A straight-but-slanted heap edge can then never produce a diagonal
        # tarp end, at the cost of not following a slanted physical end wall.
        front_direction = back_direction = normal
        front_chain, back_chain = _end_cap_chains(points, center, axis)
        front_anchor = _push_line_outward(
            center,
            front_direction,
            axis,
            front_chain if quantile < 1.0 else points,
            padding_px,
            quantile,
        )
        back_anchor = _push_line_outward(
            center,
            back_direction,
            -axis,
            back_chain if quantile < 1.0 else points,
            padding_px,
            quantile,
        )

    corners = []
    for side_anchor, side_direction in (
        (top_anchor, top_direction),
        (bottom_anchor, bottom_direction),
    ):
        for end_anchor, end_direction in (
            (front_anchor, front_direction),
            (back_anchor, back_direction),
        ):
            corner = _line_intersection(
                side_anchor,
                side_anchor + side_direction,
                end_anchor,
                end_anchor + end_direction,
            )
            if corner is None:
                raise GeometryError("wall and end lines are parallel")
            corners.append(corner)
    return order_quadrilateral(np.asarray(corners, dtype=np.float32))


def generate_tarp_polygon(
    mask: np.ndarray,
    base_quadrilateral: np.ndarray | Sequence[Sequence[float]] | None,
    *,
    expand_scale: float = 1.0,
    padding_px: float = 0.0,
    min_mask_coverage: float = 0.995,
    rect_snap_tolerance: float = 0.15,
    edge_quantile: float = 1.0,
    fit_ends: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Build the final straight-edged tarp polygon for a detected load area.

    Every output is a *regular* four-sided shape aligned with the damper
    body — the product requirement for the simulation:

    1. :func:`wall_fit_quadrilateral` — sides fitted to the physical walls,
       ends cut perpendicular to the long axis; used when it covers at least
       ``min_mask_coverage`` of the mask and stays within 110 % of the
       rotated-rectangle area (a larger result means the fit went astray);
    2. otherwise the padded mask-enclosing rotated rectangle, which is
       regular and encloses the mask by construction.

    ``base_quadrilateral``, ``expand_scale`` and ``rect_snap_tolerance`` are
    accepted for interface compatibility with earlier hull-based strategies.

    Returns the polygon and a diagnostics dictionary for reporting.
    """

    if not 0.0 <= float(min_mask_coverage) <= 1.0:
        raise GeometryConfigError("min_mask_coverage must be within [0, 1]")
    if not np.isfinite(rect_snap_tolerance) or rect_snap_tolerance < 0:
        raise GeometryConfigError("rect_snap_tolerance must not be negative")

    diagnostics: dict[str, Any] = {
        "strategy": None,
        "expand_scale": float(expand_scale),
        "padding_px": float(padding_px),
        "rect_snap_tolerance": float(rect_snap_tolerance),
        "edge_quantile": float(edge_quantile),
        "fit_ends": bool(fit_ends),
        "base_coverage": None,
        "final_coverage": None,
        "fallback_reason": None,
    }

    candidate: np.ndarray | None = None
    reference_rectangle = mask_enclosing_quadrilateral(mask, padding_px)
    rectangle_area = abs(
        float(cv2.contourArea(reference_rectangle.astype(np.float32)))
    )
    try:
        fitted = wall_fit_quadrilateral(mask, padding_px, edge_quantile, fit_ends)
        coverage = quadrilateral_mask_coverage(fitted, mask)
        fitted_area = abs(float(cv2.contourArea(fitted.astype(np.float32))))
        # A healthy wall fit never grows meaningfully past the rotated
        # rectangle: its sides rest on the walls and its ends on the extreme
        # points.  A larger result means the axis/lines went astray (sheared
        # tarp), so the safer strategies below take over.
        area_excess = fitted_area / rectangle_area if rectangle_area > 0 else np.inf
        diagnostics["wall_fit_rect_area_ratio"] = float(area_excess)
        if coverage < float(min_mask_coverage):
            diagnostics["wall_fit_skipped"] = (
                f"coverage {coverage:.4f} below {float(min_mask_coverage):.4f}"
            )
        elif area_excess > 1.10:
            diagnostics["wall_fit_skipped"] = (
                f"degenerate: area {area_excess:.3f}x the enclosing rectangle"
            )
        else:
            diagnostics["strategy"] = "wall_fit_quadrilateral"
            candidate = fitted
    except GeometryError as exc:
        diagnostics["wall_fit_skipped"] = str(exc)

    # The only fallback is the rotated rectangle: like the wall fit it is a
    # regular four-sided shape aligned with the damper body, which is the
    # product requirement for every frame.  Hull-hugging fallbacks were
    # removed because an irregular load outline produced skewed tarps.
    if candidate is None:
        diagnostics["strategy"] = "mask_enclosing_rectangle"
        diagnostics["final_coverage"] = quadrilateral_mask_coverage(
            reference_rectangle, mask
        )
        return reference_rectangle, diagnostics

    diagnostics["final_coverage"] = quadrilateral_mask_coverage(candidate, mask)
    return candidate, diagnostics


def _require_number(
    mapping: Mapping[str, Any],
    key: str,
    *,
    positive: bool = False,
    nonnegative: bool = False,
) -> float:
    if key not in mapping:
        raise GeometryConfigError(f"missing required configuration value '{key}'")
    value = mapping[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise GeometryConfigError(f"configuration value '{key}' must be numeric")
    value = float(value)
    if not np.isfinite(value):
        raise GeometryConfigError(f"configuration value '{key}' must be finite")
    if positive and value <= 0:
        raise GeometryConfigError(f"configuration value '{key}' must be greater than zero")
    if nonnegative and value < 0:
        raise GeometryConfigError(f"configuration value '{key}' must not be negative")
    return value


def _apply_preprocess(binary: np.ndarray, attempt: Mapping[str, Any]) -> np.ndarray:
    result = binary.copy()
    for key, operation in (("erode_px", cv2.erode), ("dilate_px", cv2.dilate)):
        radius_value = _require_number(attempt, key, nonnegative=True)
        radius = int(radius_value)
        if radius != radius_value:
            raise GeometryConfigError(f"attempt '{key}' must be a non-negative integer")
        if radius:
            diameter = radius * 2 + 1
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (diameter, diameter)
            )
            result = operation(result, kernel, iterations=1)

    steps = attempt.get("preprocess")
    if steps is None:
        return result
    if not isinstance(steps, Sequence) or isinstance(steps, (str, bytes)):
        raise GeometryConfigError("attempt 'preprocess' must be a list of operations")

    operations = {
        "erode": cv2.MORPH_ERODE,
        "dilate": cv2.MORPH_DILATE,
        "open": cv2.MORPH_OPEN,
        "close": cv2.MORPH_CLOSE,
    }
    for step in steps:
        if not isinstance(step, Mapping):
            raise GeometryConfigError("each preprocess operation must be a mapping")
        operation = step.get("operation")
        if operation not in operations:
            raise GeometryConfigError(
                "preprocess operation must be one of: erode, dilate, open, close"
            )
        kernel_size_value = _require_number(step, "kernel_size", positive=True)
        iterations_value = _require_number(step, "iterations", positive=True)
        kernel_size = int(kernel_size_value)
        iterations = int(iterations_value)
        if kernel_size != kernel_size_value or kernel_size % 2 == 0:
            raise GeometryConfigError("preprocess kernel_size must be a positive odd integer")
        if iterations != iterations_value:
            raise GeometryConfigError("preprocess iterations must be a positive integer")
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)
        )
        result = cv2.morphologyEx(
            result,
            operations[operation],
            kernel,
            iterations=iterations,
        )
    return np.ascontiguousarray(result > 0, dtype=np.uint8)


def _largest_external_contour(binary: np.ndarray) -> np.ndarray | None:
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    return max(contours, key=cv2.contourArea)


def _approximate_contour(
    contour: np.ndarray, attempt: Mapping[str, Any], *, use_hull: bool
) -> np.ndarray | None:
    source = cv2.convexHull(contour) if use_hull else contour
    epsilon_ratio = _require_number(attempt, "epsilon_ratio", positive=True)
    perimeter = float(cv2.arcLength(source, closed=True))
    if perimeter <= 0:
        return None
    approximation = cv2.approxPolyDP(
        source,
        epsilon_ratio * perimeter,
        closed=True,
    ).reshape(-1, 2)
    if approximation.shape != (4, 2):
        return None
    return approximation.astype(np.float32)


def _extreme_contour_points(contour: np.ndarray) -> np.ndarray | None:
    points = contour.reshape(-1, 2).astype(np.float32)
    if points.shape[0] < 4:
        return None
    sums = points[:, 0] + points[:, 1]
    differences = points[:, 0] - points[:, 1]
    selected = np.asarray(
        [
            points[np.argmin(sums)],
            points[np.argmax(differences)],
            points[np.argmax(sums)],
            points[np.argmin(differences)],
        ],
        dtype=np.float32,
    )
    if np.unique(selected, axis=0).shape[0] != 4:
        return None
    return selected


def _candidate_points(
    contour: np.ndarray, strategy: str, attempt: Mapping[str, Any]
) -> np.ndarray | None:
    if strategy == "contour_approx":
        return _approximate_contour(contour, attempt, use_hull=False)
    if strategy == "hull_approx":
        return _approximate_contour(contour, attempt, use_hull=True)
    if strategy == "min_area_rect":
        rectangle = cv2.minAreaRect(contour)
        return cv2.boxPoints(rectangle).astype(np.float32)
    if strategy == "extreme_points":
        return _extreme_contour_points(contour)
    raise GeometryConfigError(
        "unknown strategy; expected contour_approx, hull_approx, "
        "min_area_rect, or extreme_points"
    )


def _transform_candidate(
    points: np.ndarray,
    attempt: Mapping[str, Any],
    image_shape: Sequence[int],
) -> np.ndarray:
    transformed = points.astype(np.float32)
    if "scale" in attempt:
        scale = _require_number(attempt, "scale", positive=True)
        center = transformed.mean(axis=0)
        transformed = center + (transformed - center) * scale
    if "clip_to_image" in attempt:
        clip = attempt["clip_to_image"]
        if not isinstance(clip, bool):
            raise GeometryConfigError("attempt 'clip_to_image' must be boolean")
        if clip:
            height, width = int(image_shape[0]), int(image_shape[1])
            transformed[:, 0] = np.clip(transformed[:, 0], 0, width - 1)
            transformed[:, 1] = np.clip(transformed[:, 1], 0, height - 1)
    return order_quadrilateral(transformed)


def generate_quadrilateral_candidates(
    mask: np.ndarray,
    config: Mapping[str, Any],
) -> list[QuadrilateralCandidate]:
    """Generate quadrilateral candidates using an ordered retry configuration.

    ``config`` may be the geometry section itself or a full mapping containing
    ``geometry``.  It must contain a non-empty ``attempts`` list.  Supported
    strategies are ``contour_approx``, ``hull_approx``, ``min_area_rect``, and
    ``extreme_points``.  Approximation attempts require ``epsilon_ratio``.

    Each attempt may optionally define a ``preprocess`` list, ``scale``, and
    ``clip_to_image``.  No extraction threshold is supplied by this module.
    """

    section = _config_section(config, "geometry")
    min_contour_area = _require_number(
        section, "min_contour_area_px", nonnegative=True
    )
    min_polygon_area = _require_number(
        section, "min_polygon_area_px", nonnegative=True
    )
    attempts = section.get("attempts")
    if not isinstance(attempts, Sequence) or isinstance(attempts, (str, bytes)):
        raise GeometryConfigError("geometry 'attempts' must be a list")
    if not attempts:
        raise GeometryConfigError("geometry 'attempts' must not be empty")

    binary = normalize_binary_mask(mask)
    candidates: list[QuadrilateralCandidate] = []
    for attempt_index, attempt in enumerate(attempts):
        if not isinstance(attempt, Mapping):
            raise GeometryConfigError("each geometry attempt must be a mapping")
        strategy = attempt.get("strategy")
        if not isinstance(strategy, str) or not strategy:
            raise GeometryConfigError("each geometry attempt requires a strategy")

        prepared = _apply_preprocess(binary, attempt)
        if not np.any(prepared):
            continue
        contour = _largest_external_contour(prepared)
        if contour is None or cv2.contourArea(contour) < min_contour_area:
            continue
        points = _candidate_points(contour, strategy, attempt)
        if points is None:
            continue
        try:
            ordered = _transform_candidate(points, attempt, binary.shape)
            if abs(float(cv2.contourArea(ordered))) < min_polygon_area:
                continue
            # This also catches sub-pixel/degenerate candidates after rounding.
            rasterize_quadrilateral(ordered, binary.shape)
        except GeometryError:
            continue
        candidates.append(
            QuadrilateralCandidate(
                points=ordered,
                strategy=strategy,
                attempt_index=attempt_index,
                parameters=dict(attempt),
            )
        )
    return candidates


def extract_quadrilateral(
    mask: np.ndarray,
    config: Mapping[str, Any],
) -> QuadrilateralCandidate:
    """Return the first configured candidate, or raise if none can be formed.

    Rendering code should normally call
    :func:`src.validate.select_valid_quadrilateral` instead, because extraction
    alone does not enforce IoU, outside-area, or center-offset constraints.
    """

    candidates = generate_quadrilateral_candidates(mask, config)
    if not candidates:
        raise QuadrilateralNotFoundError(
            "none of the configured geometry attempts produced a quadrilateral"
        )
    return candidates[0]


# Backward-friendly explicit name for code that treats the attempt list as a
# retry mechanism.
extract_quadrilateral_candidates = generate_quadrilateral_candidates
