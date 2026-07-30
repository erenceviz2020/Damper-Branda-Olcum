"""Perspective-correct tarp rendering with two coverage modes.

``coverage_mode: mask`` (legacy) hard-clips the visible tarp to the
segmentation mask so no rendered pixel can leave the detected load area.
``coverage_mode: quad`` (simulation) renders the tarp as one straight-edged
quadrilateral that fully encloses the detected load area plus a configured
safety margin, so an imperfect model mask can no longer produce ragged tarp
borders or an under-covered damper.  Off-image polygon regions are clipped at
the image bounds by rasterization in both modes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

from .geometry import (
    generate_tarp_polygon,
    mask_enclosing_quadrilateral,
    normalize_binary_mask,
    order_quadrilateral,
    rasterize_quadrilateral,
)


class OverlayError(ValueError):
    """Raised when an image, mask, quadrilateral, or render config is invalid."""


@dataclass(frozen=True)
class OverlayResult:
    """Rendered image and diagnostic layers used by the pipeline."""

    image: np.ndarray
    alpha_map: np.ndarray
    polygon_mask: np.ndarray
    effective_mask: np.ndarray
    warped_texture: np.ndarray
    tarp_polygon: np.ndarray | None = None
    coverage_mode: str = "mask"
    tarp_diagnostics: dict[str, Any] = field(default_factory=dict)


def _section(config: Mapping[str, Any]) -> Mapping[str, Any]:
    if not isinstance(config, Mapping):
        raise OverlayError("render configuration must be a mapping")
    for key in ("render", "overlay"):
        nested = config.get(key)
        if nested is not None:
            if not isinstance(nested, Mapping):
                raise OverlayError(f"configuration section '{key}' must be a mapping")
            return nested
    return config


def _number(
    mapping: Mapping[str, Any],
    key: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
    integer: bool = False,
) -> float | int:
    if key not in mapping:
        raise OverlayError(f"missing required render value '{key}'")
    value = mapping[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise OverlayError(f"render value '{key}' must be numeric")
    numeric = float(value)
    if not np.isfinite(numeric):
        raise OverlayError(f"render value '{key}' must be finite")
    if minimum is not None and numeric < minimum:
        raise OverlayError(f"render value '{key}' must be >= {minimum}")
    if maximum is not None and numeric > maximum:
        raise OverlayError(f"render value '{key}' must be <= {maximum}")
    if integer:
        converted = int(numeric)
        if float(converted) != numeric:
            raise OverlayError(f"render value '{key}' must be an integer")
        return converted
    return numeric


def _optional_boolean(
    mapping: Mapping[str, Any],
    key: str,
    *,
    default: bool,
) -> bool:
    """Read an optional boolean without accepting truthy strings/integers."""

    value = mapping.get(key, default)
    if not isinstance(value, bool):
        raise OverlayError(f"render value '{key}' must be boolean")
    return value


def _color(mapping: Mapping[str, Any], key: str) -> np.ndarray:
    value = mapping.get(key)
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or len(value) != 3:
        raise OverlayError(f"render value '{key}' must be a three-channel BGR sequence")
    channels = np.asarray(value, dtype=np.float32)
    if not np.isfinite(channels).all() or np.any(channels < 0) or np.any(channels > 255):
        raise OverlayError(f"render value '{key}' channels must be between 0 and 255")
    return channels


def _validate_image_and_mask(image: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    source = np.asarray(image)
    if source.ndim != 3 or source.shape[2] != 3:
        raise OverlayError(f"image must have shape (height, width, 3), got {source.shape}")
    if source.dtype != np.uint8:
        raise OverlayError(f"image must be uint8 BGR data, got {source.dtype}")
    binary = normalize_binary_mask(mask)
    if binary.shape != source.shape[:2]:
        raise OverlayError(
            f"mask shape {binary.shape} does not match image shape {source.shape[:2]}"
        )
    return np.ascontiguousarray(source), binary


def _make_texture(section: Mapping[str, Any]) -> np.ndarray:
    width = int(_number(section, "texture_width", minimum=2, integer=True))
    height = int(_number(section, "texture_height", minimum=2, integer=True))
    base_color = _color(section, "color_bgr")

    weave_spacing = float(_number(section, "weave_spacing", minimum=np.finfo(float).eps))
    weave_strength = float(_number(section, "weave_strength", minimum=0))
    random_seed = int(_number(section, "random_seed", minimum=0, integer=True))
    wrinkle_count = int(_number(section, "wrinkle_count", minimum=0, integer=True))
    wrinkle_amplitude = float(_number(section, "wrinkle_amplitude", minimum=0))
    wrinkle_sigma = float(_number(section, "wrinkle_sigma", minimum=np.finfo(float).eps))

    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    full_turn = float(2.0 * np.pi)
    multiplier = (
        1.0
        + weave_strength * np.sin(full_turn * xx / weave_spacing)
        + weave_strength * np.sin(full_turn * yy / weave_spacing)
        + (weave_strength / np.sqrt(2.0))
        * np.sin(full_turn * (xx + yy) / (weave_spacing * np.sqrt(2.0)))
    )

    rng = np.random.default_rng(random_seed)
    wrinkle_field = np.zeros((height, width), dtype=np.float32)
    for _ in range(wrinkle_count):
        center_x = rng.uniform(0, width)
        center_y = rng.uniform(0, height)
        angle = rng.uniform(0, np.pi)
        phase = rng.uniform(0, full_turn)
        cosine = np.cos(angle)
        sine = np.sin(angle)
        normal_distance = (xx - center_x) * cosine + (yy - center_y) * sine
        tangent_distance = -(xx - center_x) * sine + (yy - center_y) * cosine
        envelope = np.exp(-(normal_distance**2) / (2.0 * wrinkle_sigma**2))
        wrinkle_field += envelope * np.sin(full_turn * tangent_distance / weave_spacing + phase)

    if wrinkle_count:
        multiplier += wrinkle_amplitude * wrinkle_field / float(wrinkle_count)

    texture = base_color.reshape(1, 1, 3) * multiplier[..., None]
    return np.clip(texture, 0, 255).astype(np.uint8)


def _warp_texture(
    texture: np.ndarray,
    quadrilateral: np.ndarray,
    image_shape: Sequence[int],
) -> tuple[np.ndarray, np.ndarray]:
    height, width = int(image_shape[0]), int(image_shape[1])
    texture_height, texture_width = texture.shape[:2]
    source_points = np.asarray(
        [
            [0, 0],
            [texture_width - 1, 0],
            [texture_width - 1, texture_height - 1],
            [0, texture_height - 1],
        ],
        dtype=np.float32,
    )
    transform = cv2.getPerspectiveTransform(source_points, quadrilateral.astype(np.float32))
    warped = cv2.warpPerspective(
        texture,
        transform,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    source_alpha = np.full((texture_height, texture_width), 255, dtype=np.uint8)
    warped_alpha = cv2.warpPerspective(
        source_alpha,
        transform,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return warped, warped_alpha.astype(np.float32) / 255.0


def _mask_enclosing_quadrilateral(
    binary_mask: np.ndarray,
    padding_px: float,
) -> np.ndarray:
    """Padded rotated rectangle around the mask (see geometry helper)."""

    if not np.any(binary_mask > 0):
        raise OverlayError("segmentation mask has no foreground pixels")
    return mask_enclosing_quadrilateral(binary_mask, padding_px)


def _protected_mask(
    image_shape: Sequence[int],
    section: Mapping[str, Any],
) -> np.ndarray:
    height, width = int(image_shape[0]), int(image_shape[1])
    protected = np.zeros((height, width), dtype=bool)
    regions = section.get("protect_rois")
    if not isinstance(regions, Sequence) or isinstance(regions, (str, bytes)):
        raise OverlayError("render 'protect_rois' must be a list")

    for region in regions:
        if not isinstance(region, Mapping):
            raise OverlayError("each protected region must be a mapping")
        coordinates = [region.get(key) for key in ("x1", "y1", "x2", "y2")]
        if any(value is None for value in coordinates):
            raise OverlayError("protected region requires x1, y1, x2, and y2")
        values = np.asarray(coordinates, dtype=np.float64)
        if not np.isfinite(values).all():
            raise OverlayError("protected region coordinates must be finite")
        normalized = region.get("normalized")
        if not isinstance(normalized, bool):
            raise OverlayError("protected region 'normalized' must be boolean")
        if normalized:
            if np.any(values < 0) or np.any(values > 1):
                raise OverlayError("normalized protected coordinates must be between 0 and 1")
            values = values * np.asarray([width, height, width, height], dtype=np.float64)
        x1, y1, x2, y2 = values
        if x2 <= x1 or y2 <= y1:
            raise OverlayError("protected region must have positive width and height")
        left = int(np.clip(np.floor(x1), 0, width))
        top = int(np.clip(np.floor(y1), 0, height))
        right = int(np.clip(np.ceil(x2), 0, width))
        bottom = int(np.clip(np.ceil(y2), 0, height))
        protected[top:bottom, left:right] = True
    return protected


def _apply_outline(
    image: np.ndarray,
    source: np.ndarray,
    points: np.ndarray,
    effective_mask: np.ndarray | None,
    protected: np.ndarray,
    section: Mapping[str, Any],
) -> np.ndarray:
    """Draw the polygon border.  ``effective_mask=None`` skips mask clipping."""

    width = int(_number(section, "outline_width_px", minimum=0, integer=True))
    color = _color(section, "outline_color_bgr")
    if width == 0:
        return image

    line_mask = np.zeros(protected.shape, dtype=np.uint8)
    cv2.polylines(
        line_mask,
        [np.rint(points).astype(np.int32)],
        isClosed=True,
        color=255,
        thickness=width,
        lineType=cv2.LINE_AA,
    )
    safe_line = (line_mask > 0) & ~protected
    if effective_mask is not None:
        safe_line &= effective_mask
    line_alpha = line_mask.astype(np.float32) / 255.0
    line_alpha *= float(_number(section, "alpha", minimum=0, maximum=1))
    line_alpha = np.where(safe_line, line_alpha, 0.0)[..., None]
    outlined = image.astype(np.float32) * (1.0 - line_alpha) + color * line_alpha
    output = np.clip(outlined, 0, 255).astype(np.uint8)
    output[protected] = source[protected]
    return output


def _coverage_mode(section: Mapping[str, Any]) -> str:
    mode = section.get("coverage_mode", "mask")
    if mode not in ("mask", "quad"):
        raise OverlayError("render 'coverage_mode' must be 'mask' or 'quad'")
    return str(mode)


def _quad_mode_overlay(
    source: np.ndarray,
    binary_mask: np.ndarray,
    requested_points: np.ndarray,
    section: Mapping[str, Any],
) -> OverlayResult:
    """Straight-edged simulation tarp: full coverage plus a safety margin."""

    expand_scale = float(
        _number(section, "quad_expand_scale", minimum=1.0)
        if "quad_expand_scale" in section
        else 1.0
    )
    padding_px = float(
        _number(section, "quad_padding_px", minimum=0)
        if "quad_padding_px" in section
        else 0.0
    )
    min_quad_coverage = float(
        _number(section, "min_quad_mask_coverage", minimum=0, maximum=1)
        if "min_quad_mask_coverage" in section
        else 0.995
    )
    rect_snap_tolerance = float(
        _number(section, "quad_rect_snap_tolerance", minimum=0)
        if "quad_rect_snap_tolerance" in section
        else 0.15
    )
    # Where each straight edge sits on its wall: 1.0 encloses every mask pixel
    # (the tarp circumscribes the bed), lower rests the edge on the rim.
    edge_quantile = float(
        _number(section, "quad_edge_quantile", minimum=0.05, maximum=1.0)
        if "quad_edge_quantile" in section
        else 1.0
    )
    # Follow a perspective-slanted end wall instead of cutting the ends
    # perpendicular to the bed's long axis.
    fit_ends = _optional_boolean(section, "quad_fit_ends", default=False)
    points, diagnostics = generate_tarp_polygon(
        binary_mask,
        requested_points,
        expand_scale=expand_scale,
        padding_px=padding_px,
        min_mask_coverage=min_quad_coverage,
        rect_snap_tolerance=rect_snap_tolerance,
        edge_quantile=edge_quantile,
        fit_ends=fit_ends,
    )

    # Optional inset: pull the straight quad toward its centroid so all four
    # straight edges (the ends included) sit just inside the bed.  This keeps
    # the corners crisp and straight instead of following the pixel mask after
    # clipping, at the cost of a hair-thin rim gap.
    shrink_scale = float(
        _number(section, "quad_shrink_scale", minimum=0.5, maximum=1.0)
        if "quad_shrink_scale" in section
        else 1.0
    )
    if shrink_scale < 1.0:
        centroid = points.mean(axis=0, keepdims=True)
        points = (centroid + (points - centroid) * shrink_scale).astype(np.float32)

    polygon_mask = rasterize_quadrilateral(points, source.shape[:2])
    # Optional: clip the straight quad to the segmentation mask so its ends
    # cannot spill past the physical bed (fisheye views make the enclosing
    # end-cut overshoot).  Long sides stay straight where the quad is the
    # binding edge; only the overshoot is trimmed to the bed.
    clip_to_mask = _optional_boolean(section, "quad_clip_to_mask", default=False)
    if clip_to_mask:
        effective_mask = (polygon_mask > 0) & (binary_mask > 0)
    else:
        effective_mask = polygon_mask > 0

    texture = _make_texture(section)
    warped_texture, _ = _warp_texture(texture, points, source.shape[:2])
    # A degenerate warp cannot leave holes: paint missing texture pixels with
    # the base colour so every polygon pixel is covered.
    missing_texture = effective_mask & ~np.any(warped_texture > 0, axis=2)
    if np.any(missing_texture):
        warped_texture[missing_texture] = np.rint(_color(section, "color_bgr")).astype(
            np.uint8
        )

    opacity = float(_number(section, "alpha", minimum=0, maximum=1))
    # Anti-aliased straight edges: rasterize the polygon once with LINE_AA and
    # use it directly as the alpha profile.
    aa_polygon = np.zeros(source.shape[:2], dtype=np.uint8)
    cv2.fillConvexPoly(
        aa_polygon,
        np.rint(points).astype(np.int32),
        color=255,
        lineType=cv2.LINE_AA,
    )
    alpha_map = aa_polygon.astype(np.float32) / 255.0 * opacity
    if clip_to_mask:
        # HARD CLIP to the bed: no tarp pixel survives outside the mask.
        alpha_map = np.where(effective_mask, alpha_map, 0.0).astype(np.float32)

    # A physical tarp would cover camera-overlay regions too, and punching the
    # timestamp/watermark ROIs out of the polygon leaves ugly notches in the
    # straight edges.  Simulation mode therefore covers them by default; the
    # legacy evidence-preserving behaviour stays available via config.
    apply_protect_rois = _optional_boolean(
        section, "quad_protect_rois", default=False
    )
    if apply_protect_rois:
        protected = _protected_mask(source.shape[:2], section)
    else:
        protected = np.zeros(source.shape[:2], dtype=bool)
    alpha_map[protected] = 0.0
    blend = alpha_map[..., None]
    rendered = source.astype(np.float32) * (1.0 - blend) + warped_texture * blend
    output = np.clip(rendered, 0, 255).astype(np.uint8)
    output[protected] = source[protected]
    output = _apply_outline(
        output,
        source,
        points,
        effective_mask if clip_to_mask else None,
        protected,
        section,
    )

    return OverlayResult(
        image=np.ascontiguousarray(output),
        alpha_map=np.ascontiguousarray(alpha_map),
        polygon_mask=np.ascontiguousarray(polygon_mask),
        effective_mask=np.ascontiguousarray(effective_mask.astype(np.uint8)),
        warped_texture=np.ascontiguousarray(warped_texture.astype(np.uint8)),
        tarp_polygon=np.ascontiguousarray(points, dtype=np.float32),
        coverage_mode="quad",
        tarp_diagnostics=diagnostics,
    )


def apply_tarp_overlay(
    image: np.ndarray,
    segmentation_mask: np.ndarray,
    quadrilateral: np.ndarray | Sequence[Sequence[float]],
    config: Mapping[str, Any],
) -> OverlayResult:
    """Render a textured tarp inside the accepted segmentation mask.

    Parameters use OpenCV conventions: ``image`` is uint8 BGR and coordinates
    are ``(x, y)``.  ``config`` may be the render section itself or a full
    project config containing either ``render`` or ``overlay``.

    ``coverage_mode: quad`` renders one straight-edged safety-margin polygon
    covering the whole detected area.  In the legacy ``mask`` mode the
    validated quadrilateral bounds the render and the visible tarp is hard
    clipped to the segmentation mask; full-coverage mode additionally warps
    through a mask-enclosing quadrilateral.
    """

    source, binary_mask = _validate_image_and_mask(image, segmentation_mask)
    section = _section(config)
    requested_points = order_quadrilateral(quadrilateral)
    if _coverage_mode(section) == "quad":
        return _quad_mode_overlay(source, binary_mask, requested_points, section)

    hard_clip = section.get("hard_clip_to_mask")
    if hard_clip is not True:
        raise OverlayError(
            "render 'hard_clip_to_mask' must be true; disabling it violates the safety constraint"
        )
    cover_full_mask = _optional_boolean(
        section,
        "cover_full_segmentation_mask",
        default=False,
    )
    if cover_full_mask:
        coverage_padding = float(
            _number(section, "full_coverage_padding_px", minimum=0)
        )
        # The accepted quadrilateral remains a validation diagnostic.  For
        # rendering, use a rotated rectangle guaranteed to enclose the entire
        # segmentation mask so valid load-area pixels cannot be omitted.
        points = _mask_enclosing_quadrilateral(binary_mask, coverage_padding)
    else:
        points = requested_points
    polygon_mask = rasterize_quadrilateral(points, source.shape[:2])
    if cover_full_mask:
        # Pixel-level source of truth.  Do not re-intersect with an imperfect
        # rasterized polygon; the output is hard-clipped to this exact mask.
        effective_mask = binary_mask > 0
    else:
        effective_mask = np.logical_and(binary_mask > 0, polygon_mask > 0)
    if not np.any(effective_mask):
        raise OverlayError("quadrilateral and segmentation mask do not overlap")

    texture = _make_texture(section)
    warped_texture, warped_alpha = _warp_texture(texture, points, source.shape[:2])
    texture_support = warped_alpha > 0.0

    edge_feather = float(_number(section, "edge_feather_px", minimum=0))
    if edge_feather:
        warped_alpha = cv2.GaussianBlur(warped_alpha, (0, 0), sigmaX=edge_feather)

    opacity = float(_number(section, "alpha", minimum=0, maximum=1))
    if cover_full_mask:
        # A constant configured opacity across all foreground pixels prevents
        # feathering/interpolation from reintroducing visually empty edges.
        # If a pathological degenerate warp misses a pixel, use the configured
        # base colour there rather than leaving an uncovered hole.
        missing_texture = effective_mask & ~texture_support
        if np.any(missing_texture):
            warped_texture[missing_texture] = np.rint(
                _color(section, "color_bgr")
            ).astype(np.uint8)
        alpha_map = np.full(binary_mask.shape, opacity, dtype=np.float32)
    else:
        alpha_map = warped_alpha * opacity
    # HARD CLIP: performed after interpolation/feathering so neither can leak.
    alpha_map = np.where(effective_mask, alpha_map, 0.0).astype(np.float32)

    protected = _protected_mask(source.shape[:2], section)
    alpha_map[protected] = 0.0
    blend = alpha_map[..., None]
    rendered = source.astype(np.float32) * (1.0 - blend) + warped_texture * blend
    output = np.clip(rendered, 0, 255).astype(np.uint8)
    output[protected] = source[protected]
    output = _apply_outline(
        output,
        source,
        points,
        effective_mask,
        protected,
        section,
    )

    return OverlayResult(
        image=np.ascontiguousarray(output),
        alpha_map=np.ascontiguousarray(alpha_map),
        polygon_mask=np.ascontiguousarray(polygon_mask),
        effective_mask=np.ascontiguousarray(effective_mask.astype(np.uint8)),
        warped_texture=np.ascontiguousarray(warped_texture.astype(np.uint8)),
        tarp_polygon=np.ascontiguousarray(points, dtype=np.float32),
        coverage_mode="mask",
    )


# Explicit rendering-oriented alias used by callers that prefer a verb name.
render_tarp_overlay = apply_tarp_overlay

# Domain-oriented alias: "draw the virtual tarp onto the frame".
draw_virtual_tarp = apply_tarp_overlay
