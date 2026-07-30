"""End-to-end, fail-closed damper tarp inference pipeline."""

from __future__ import annotations

from dataclasses import dataclass
import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence
import uuid

import cv2
import numpy as np

from .annotate import annotate_dimensions
from .geometry import rasterize_quadrilateral
from .measure import measure_dimensions
from .overlay import OverlayResult, apply_tarp_overlay


class PipelineConfigError(ValueError):
    """Raised for missing or malformed pipeline configuration."""


@dataclass(frozen=True)
class ProcessResult:
    """Artifact locations and status for one input frame."""

    source: Path
    status: str
    reason: str | None
    report_path: Path
    output_path: Path | None = None
    before_path: Path | None = None
    detection_path: Path | None = None
    failed_original_path: Path | None = None
    failed_debug_path: Path | None = None

    @property
    def accepted(self) -> bool:
        return self.status == "accepted"

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": str(self.source),
            "status": self.status,
            "reason": self.reason,
            "report_path": str(self.report_path),
            "output_path": None if self.output_path is None else str(self.output_path),
            "before_path": None if self.before_path is None else str(self.before_path),
            "detection_path": (
                None if self.detection_path is None else str(self.detection_path)
            ),
            "failed_original_path": (
                None if self.failed_original_path is None else str(self.failed_original_path)
            ),
            "failed_debug_path": (
                None if self.failed_debug_path is None else str(self.failed_debug_path)
            ),
        }


def _mapping(config: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = config.get(key)
    if not isinstance(value, Mapping):
        raise PipelineConfigError(f"missing or invalid configuration section '{key}'")
    return value


def _boolean(mapping: Mapping[str, Any], key: str) -> bool:
    value = mapping.get(key)
    if not isinstance(value, bool):
        raise PipelineConfigError(f"configuration value '{key}' must be boolean")
    return value


def _integer(mapping: Mapping[str, Any], key: str, *, minimum: int = 0) -> int:
    value = mapping.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise PipelineConfigError(
            f"configuration value '{key}' must be an integer >= {minimum}"
        )
    return value


def _number(
    mapping: Mapping[str, Any],
    key: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    value = mapping.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PipelineConfigError(f"configuration value '{key}' must be numeric")
    result = float(value)
    if not np.isfinite(result):
        raise PipelineConfigError(f"configuration value '{key}' must be finite")
    if minimum is not None and result < minimum:
        raise PipelineConfigError(f"configuration value '{key}' must be >= {minimum}")
    if maximum is not None and result > maximum:
        raise PipelineConfigError(f"configuration value '{key}' must be <= {maximum}")
    return result


def _color(mapping: Mapping[str, Any], key: str) -> tuple[int, int, int]:
    value = mapping.get(key)
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or len(value) != 3:
        raise PipelineConfigError(f"configuration value '{key}' must be a BGR triplet")
    channels: list[int] = []
    for channel in value:
        if isinstance(channel, bool) or not isinstance(channel, int) or not 0 <= channel <= 255:
            raise PipelineConfigError(
                f"configuration value '{key}' channels must be integers from 0 to 255"
            )
        channels.append(channel)
    return tuple(channels)  # type: ignore[return-value]


def _json_value(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return value


def _object_dict(value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    converter = getattr(value, "to_dict", None)
    if callable(converter):
        converted = converter()
        return _json_value(converted)
    if isinstance(value, Mapping):
        return _json_value(value)
    return None


def _atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_bytes(payload)
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _encode_image(image: np.ndarray, extension: str) -> bytes:
    success, encoded = cv2.imencode(extension, image)
    if not success:
        raise RuntimeError(f"OpenCV could not encode image as '{extension}'")
    return encoded.tobytes()


def _safe_unlink(paths: Iterable[Path]) -> None:
    for path in paths:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            # Stale output cleanup should not hide the original frame result.
            pass


def _is_within(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
    except ValueError:
        return False
    return True


class TarpPipeline:
    """Run segmentation, hard geometry validation, and safe rendering."""

    def __init__(
        self,
        config: Mapping[str, Any],
        *,
        project_root: str | Path = ".",
        segmenter: Any | None = None,
        validator: Callable[..., Any] | None = None,
        renderer: Callable[..., OverlayResult] = apply_tarp_overlay,
        mask_completer: Callable[..., Any] | None = None,
    ) -> None:
        if not isinstance(config, Mapping):
            raise PipelineConfigError("project configuration must be a mapping")
        self.config = copy.deepcopy(dict(config))
        self.project_root = Path(project_root).expanduser().resolve()
        self.paths_config = _mapping(self.config, "paths")
        self.inference_config = _mapping(self.config, "inference")
        self.debug_config = _mapping(self.config, "debug")
        self.segmentation_config = _mapping(self.config, "segmentation")
        _mapping(self.config, "geometry")
        self.validation_config = _mapping(self.config, "validation")
        self.render_config = _mapping(self.config, "render")

        # Olcum bolumu istege bagli: yok sayilirsa boru hatti eskisi gibi
        # yalnizca alan raporlar, en/boy uretmez.
        measurement_config = self.config.get("measurement")
        if measurement_config is None:
            measurement_config = {}
        if not isinstance(measurement_config, Mapping):
            raise PipelineConfigError(
                "missing or invalid configuration section 'measurement'"
            )
        annotation_config = measurement_config.get("annotation")
        if annotation_config is None:
            annotation_config = {}
        if not isinstance(annotation_config, Mapping):
            raise PipelineConfigError("measurement.annotation must be a mapping")
        self.annotation_config = annotation_config

        coverage_mode = self.render_config.get("coverage_mode", "mask")
        if coverage_mode not in ("mask", "quad"):
            raise PipelineConfigError("render.coverage_mode must be 'mask' or 'quad'")
        self.coverage_mode = str(coverage_mode)
        min_coverage = self.render_config.get("min_mask_coverage", 0.98)
        if (
            isinstance(min_coverage, bool)
            or not isinstance(min_coverage, (int, float))
            or not 0.0 <= float(min_coverage) <= 1.0
        ):
            raise PipelineConfigError(
                "render.min_mask_coverage must be a number within [0, 1]"
            )
        self.min_mask_coverage = float(min_coverage)

        save_detection = self.inference_config.get("save_detection_debug", True)
        if not isinstance(save_detection, bool):
            raise PipelineConfigError("inference.save_detection_debug must be boolean")
        self.save_detection_debug = save_detection

        clipped_fallback = self.validation_config.get(
            "allow_clipped_fallback_on_failure", False
        )
        if not isinstance(clipped_fallback, bool):
            raise PipelineConfigError(
                "validation.allow_clipped_fallback_on_failure must be boolean"
            )
        self.allow_clipped_fallback = clipped_fallback

        manual_override_value = self.config.get("manual_surface_overrides")
        if manual_override_value is None:
            self.manual_surface_config: dict[str, Any] = {
                "enabled": False,
                "targets": [],
            }
        elif isinstance(manual_override_value, Mapping):
            self.manual_surface_config = dict(manual_override_value)
        else:
            raise PipelineConfigError(
                "manual_surface_overrides must be a mapping"
            )
        manual_override_enabled = self.manual_surface_config.get(
            "enabled", False
        )
        if not isinstance(manual_override_enabled, bool):
            raise PipelineConfigError(
                "manual_surface_overrides.enabled must be boolean"
            )
        self.manual_surface_enabled = manual_override_enabled
        targets_value = self.manual_surface_config.get("targets", [])
        if (
            not isinstance(targets_value, Sequence)
            or isinstance(targets_value, (str, bytes))
        ):
            raise PipelineConfigError(
                "manual_surface_overrides.targets must be a list"
            )
        self.manual_surface_targets: tuple[dict[str, Any], ...]
        parsed_targets: list[dict[str, Any]] = []
        seen_target_keys: set[tuple[str, int, int]] = set()
        for index, raw_target in enumerate(targets_value):
            prefix = f"manual_surface_overrides.targets[{index}]"
            if not isinstance(raw_target, Mapping):
                raise PipelineConfigError(f"{prefix} must be a mapping")
            target_id = raw_target.get("id")
            if not isinstance(target_id, str) or not target_id.strip():
                raise PipelineConfigError(f"{prefix}.id must be non-empty text")
            digest_value = raw_target.get("sha256")
            if not isinstance(digest_value, str):
                raise PipelineConfigError(f"{prefix}.sha256 must be text")
            digest = digest_value.strip().lower()
            if len(digest) != 64 or any(
                character not in "0123456789abcdef" for character in digest
            ):
                raise PipelineConfigError(
                    f"{prefix}.sha256 must contain 64 hexadecimal characters"
                )
            width = _integer(raw_target, "image_width", minimum=1)
            height = _integer(raw_target, "image_height", minimum=1)
            polygon_value = raw_target.get("polygon")
            if (
                not isinstance(polygon_value, Sequence)
                or isinstance(polygon_value, (str, bytes))
                or len(polygon_value) < 3
            ):
                raise PipelineConfigError(
                    f"{prefix}.polygon must contain at least three [x, y] points"
                )
            polygon: list[tuple[float, float]] = []
            for point_index, point in enumerate(polygon_value):
                if (
                    not isinstance(point, Sequence)
                    or isinstance(point, (str, bytes))
                    or len(point) != 2
                ):
                    raise PipelineConfigError(
                        f"{prefix}.polygon[{point_index}] must be [x, y]"
                    )
                coordinates: list[float] = []
                for coordinate in point:
                    if (
                        isinstance(coordinate, bool)
                        or not isinstance(coordinate, (int, float))
                        or not np.isfinite(float(coordinate))
                        or not 0.0 <= float(coordinate) <= 1.0
                    ):
                        raise PipelineConfigError(
                            f"{prefix}.polygon coordinates must be within [0, 1]"
                        )
                    coordinates.append(float(coordinate))
                polygon.append((coordinates[0], coordinates[1]))
            normalized_polygon = np.asarray(polygon, dtype=np.float32)
            if abs(float(cv2.contourArea(normalized_polygon))) <= 1e-9:
                raise PipelineConfigError(
                    f"{prefix}.polygon must have positive area"
                )
            target_key = (digest, width, height)
            if target_key in seen_target_keys:
                raise PipelineConfigError(
                    f"{prefix} duplicates an existing sha256/dimension target"
                )
            seen_target_keys.add(target_key)
            parsed_targets.append(
                {
                    "id": target_id.strip(),
                    "sha256": digest,
                    "image_width": width,
                    "image_height": height,
                    "polygon": normalized_polygon,
                }
            )
        self.manual_surface_targets = tuple(parsed_targets)

        edge_recovery_value = self.segmentation_config.get("edge_partial_recovery")
        if edge_recovery_value is None:
            self.edge_partial_config: dict[str, Any] = {"enabled": False}
        elif isinstance(edge_recovery_value, Mapping):
            self.edge_partial_config = dict(edge_recovery_value)
        else:
            raise PipelineConfigError(
                "segmentation.edge_partial_recovery must be a mapping"
            )
        edge_recovery_enabled = self.edge_partial_config.get("enabled", False)
        if not isinstance(edge_recovery_enabled, bool):
            raise PipelineConfigError(
                "segmentation.edge_partial_recovery.enabled must be boolean"
            )
        self.edge_partial_enabled = edge_recovery_enabled

        def edge_number(
            key: str,
            default: float,
            *,
            minimum: float | None = None,
            maximum: float | None = None,
        ) -> float:
            return _number(
                {key: self.edge_partial_config.get(key, default)},
                key,
                minimum=minimum,
                maximum=maximum,
            )

        self.edge_partial_consensus_imgsz = _integer(
            {
                "consensus_imgsz": self.edge_partial_config.get(
                    "consensus_imgsz", 960
                )
            },
            "consensus_imgsz",
            minimum=1,
        )
        self.edge_partial_margin_px = _integer(
            {
                "edge_margin_px": self.edge_partial_config.get(
                    "edge_margin_px", 5
                )
            },
            "edge_margin_px",
            minimum=0,
        )
        self.edge_partial_margin_ratio = edge_number(
            "edge_margin_ratio", 0.005, minimum=0.0, maximum=0.05
        )
        allowed_sides_value = self.edge_partial_config.get(
            "allowed_sides", ["left", "right"]
        )
        if (
            not isinstance(allowed_sides_value, Sequence)
            or isinstance(allowed_sides_value, (str, bytes))
            or not allowed_sides_value
        ):
            raise PipelineConfigError(
                "segmentation.edge_partial_recovery.allowed_sides must be a "
                "non-empty list"
            )
        allowed_sides = {str(value).lower() for value in allowed_sides_value}
        if not allowed_sides.issubset({"left", "right"}):
            raise PipelineConfigError(
                "segmentation.edge_partial_recovery.allowed_sides may contain "
                "only 'left' and 'right'"
            )
        self.edge_partial_allowed_sides = frozenset(allowed_sides)
        self.edge_partial_min_confidence = edge_number(
            "min_confidence", 0.42, minimum=0.0, maximum=1.0
        )
        self.edge_partial_min_score = edge_number(
            "min_score", 0.55, minimum=0.0, maximum=1.0
        )
        self.edge_partial_min_consensus_confidence = edge_number(
            "min_consensus_confidence", 0.58, minimum=0.0, maximum=1.0
        )
        self.edge_partial_min_consensus_score = edge_number(
            "min_consensus_score", 0.60, minimum=0.0, maximum=1.0
        )
        self.edge_partial_min_area_ratio = edge_number(
            "min_mask_area_ratio", 0.006, minimum=0.0, maximum=1.0
        )
        self.edge_partial_max_area_ratio = edge_number(
            "max_mask_area_ratio", 0.20, minimum=0.0, maximum=1.0
        )
        self.edge_partial_min_bbox_area_ratio = edge_number(
            "min_bbox_area_ratio", 0.010, minimum=0.0, maximum=1.0
        )
        self.edge_partial_max_bbox_area_ratio = edge_number(
            "max_bbox_area_ratio", 0.25, minimum=0.0, maximum=1.0
        )
        self.edge_partial_max_center_distance = edge_number(
            "max_center_distance", 0.47, minimum=0.0
        )
        self.edge_partial_min_center_y = edge_number(
            "min_center_y", 0.30, minimum=0.0, maximum=1.0
        )
        self.edge_partial_max_center_y = edge_number(
            "max_center_y", 0.65, minimum=0.0, maximum=1.0
        )
        self.edge_partial_min_rectangularity = edge_number(
            "min_rectangularity", 0.55, minimum=0.0, maximum=1.0
        )
        self.edge_partial_min_solidity = edge_number(
            "min_solidity", 0.84, minimum=0.0, maximum=1.0
        )
        self.edge_partial_min_roi_overlap = edge_number(
            "min_roi_overlap", 0.70, minimum=0.0, maximum=1.0
        )
        self.edge_partial_max_excluded_overlap = edge_number(
            "max_excluded_overlap", 0.05, minimum=0.0, maximum=1.0
        )
        self.edge_partial_min_aspect_ratio = edge_number(
            "min_aspect_ratio", 1.0, minimum=0.0
        )
        self.edge_partial_max_aspect_ratio = edge_number(
            "max_aspect_ratio", 3.5, minimum=0.0
        )
        self.edge_partial_min_bbox_iou = edge_number(
            "min_bbox_iou", 0.80, minimum=0.0, maximum=1.0
        )
        self.edge_partial_min_mask_iou = edge_number(
            "min_mask_iou", 0.80, minimum=0.0, maximum=1.0
        )
        self.edge_partial_min_scale_area_ratio = edge_number(
            "min_scale_area_ratio", 0.75, minimum=0.0
        )
        self.edge_partial_max_scale_area_ratio = edge_number(
            "max_scale_area_ratio", 1.35, minimum=0.0
        )
        self.edge_partial_max_union_inflation = edge_number(
            "max_union_inflation", 1.15, minimum=1.0
        )
        self.edge_partial_quad_expand_scale = edge_number(
            "quad_expand_scale", 1.0, minimum=1.0
        )
        self.edge_partial_quad_padding_px = edge_number(
            "quad_padding_px", 4.0, minimum=0.0
        )
        edge_fallback = self.edge_partial_config.get(
            "allow_geometry_fallback", False
        )
        if not isinstance(edge_fallback, bool):
            raise PipelineConfigError(
                "segmentation.edge_partial_recovery.allow_geometry_fallback "
                "must be boolean"
            )
        self.edge_partial_allow_geometry_fallback = edge_fallback
        self.edge_partial_max_visible_outside_ratio = edge_number(
            "max_visible_outside_ratio", 0.45, minimum=0.0, maximum=1.0
        )
        self.edge_partial_max_visible_area_to_mask_ratio = edge_number(
            "max_visible_area_to_mask_ratio", 1.85, minimum=1.0
        )
        if self.edge_partial_min_area_ratio > self.edge_partial_max_area_ratio:
            raise PipelineConfigError(
                "edge partial min_mask_area_ratio must not exceed max_mask_area_ratio"
            )
        if (
            self.edge_partial_min_bbox_area_ratio
            > self.edge_partial_max_bbox_area_ratio
        ):
            raise PipelineConfigError(
                "edge partial min_bbox_area_ratio must not exceed "
                "max_bbox_area_ratio"
            )
        if self.edge_partial_min_center_y > self.edge_partial_max_center_y:
            raise PipelineConfigError(
                "edge partial min_center_y must not exceed max_center_y"
            )
        if (
            self.edge_partial_min_aspect_ratio
            > self.edge_partial_max_aspect_ratio
        ):
            raise PipelineConfigError(
                "edge partial min_aspect_ratio must not exceed max_aspect_ratio"
            )
        if (
            self.edge_partial_min_scale_area_ratio
            > self.edge_partial_max_scale_area_ratio
        ):
            raise PipelineConfigError(
                "edge partial min_scale_area_ratio must not exceed "
                "max_scale_area_ratio"
            )

        completion_value = self.config.get("mask_completion")
        if completion_value is None:
            self.mask_completion_config: dict[str, Any] = {"enabled": False}
        elif isinstance(completion_value, Mapping):
            self.mask_completion_config = dict(completion_value)
        else:
            raise PipelineConfigError("mask_completion must be a mapping")
        completion_enabled = self.mask_completion_config.get("enabled", False)
        if not isinstance(completion_enabled, bool):
            raise PipelineConfigError("mask_completion.enabled must be boolean")
        self.mask_completion_enabled = completion_enabled
        if "no_extension_seed_area_ratio_threshold" in self.mask_completion_config:
            self.no_extension_seed_area_ratio_threshold = _number(
                self.mask_completion_config,
                "no_extension_seed_area_ratio_threshold",
                minimum=1.0,
            )
        else:
            self.no_extension_seed_area_ratio_threshold = 1.05
        if "proposal_recovery_area_ratio_threshold" in self.mask_completion_config:
            self.proposal_recovery_area_ratio_threshold = _number(
                self.mask_completion_config,
                "proposal_recovery_area_ratio_threshold",
                minimum=1.0,
            )
        else:
            self.proposal_recovery_area_ratio_threshold = 1.20
        if "scale_recovery_area_ratio_threshold" in self.mask_completion_config:
            self.scale_recovery_area_ratio_threshold = _number(
                self.mask_completion_config,
                "scale_recovery_area_ratio_threshold",
                minimum=1.0,
            )
        else:
            self.scale_recovery_area_ratio_threshold = 1.20
        recovery_hflip_enabled = self.mask_completion_config.get(
            "recovery_hflip_enabled", False
        )
        if not isinstance(recovery_hflip_enabled, bool):
            raise PipelineConfigError(
                "mask_completion.recovery_hflip_enabled must be boolean"
            )
        self.recovery_hflip_enabled = recovery_hflip_enabled
        if "recovery_hflip_area_ratio_threshold" in self.mask_completion_config:
            self.recovery_hflip_area_ratio_threshold = _number(
                self.mask_completion_config,
                "recovery_hflip_area_ratio_threshold",
                minimum=1.0,
            )
        else:
            self.recovery_hflip_area_ratio_threshold = 1.10
        if "recovery_hflip_max_score_drop" in self.mask_completion_config:
            self.recovery_hflip_max_score_drop = _number(
                self.mask_completion_config,
                "recovery_hflip_max_score_drop",
                minimum=0.0,
            )
        else:
            self.recovery_hflip_max_score_drop = 0.02
        self.primary_imgsz: int | None = None
        self.seed_imgsz: int | None = None
        self.proposal_imgsz: int | None = None
        self.recovery_imgsz: int | None = None
        if self.mask_completion_enabled:
            self.primary_imgsz = _integer(
                self.segmentation_config, "imgsz", minimum=1
            )
            self.seed_imgsz = _integer(
                self.mask_completion_config, "seed_imgsz", minimum=1
            )
            self.proposal_imgsz = _integer(
                self.mask_completion_config, "proposal_imgsz", minimum=1
            )
            if "recovery_imgsz" in self.mask_completion_config:
                self.recovery_imgsz = _integer(
                    self.mask_completion_config, "recovery_imgsz", minimum=1
                )
            if mask_completer is None:
                from .mask_completion import complete_multiscale_mask

                mask_completer = complete_multiscale_mask
        self.mask_completer = mask_completer

        self.outputs_dir = self._configured_directory("outputs")
        self.reports_dir = self._configured_directory("reports")
        self.failed_dir = self._configured_directory("failed")
        self.output_extension = self._output_extension()
        self.report_indent = _integer(self.inference_config, "report_indent", minimum=0)

        if validator is None:
            from .validate import select_valid_quadrilateral

            validator = select_valid_quadrilateral
        self.validator = validator
        self.renderer = renderer

        if segmenter is None:
            segmentation_config = copy.deepcopy(self.config)
            segmentation = dict(_mapping(segmentation_config, "segmentation"))
            model_path = segmentation.get("model_path")
            if model_path is not None:
                path = Path(str(model_path)).expanduser()
                if not path.is_absolute():
                    segmentation["model_path"] = str(self.project_root / path)
            segmentation_config["segmentation"] = segmentation
            backend = str(segmentation.get("backend", "yolov8-seg")).lower()
            if backend != "yolov8-seg":
                raise PipelineConfigError(
                    "This package supports only the bundled yolov8-seg model."
                )
            from .segmentation import YOLOSegmenter

            segmenter = YOLOSegmenter(segmentation_config)
        self.segmenter = segmenter

    def _manual_surface_override(
        self,
        source_payload: bytes,
        image: np.ndarray,
    ) -> tuple[np.ndarray | None, dict[str, Any]]:
        """Return an exact-content, human-approved tarp mask when configured.

        This is intentionally not a visual or filename similarity fallback.
        A target matches only when its decoded dimensions and the SHA-256 of
        the original uploaded bytes are identical to the allowlisted entry.
        An exact match takes precedence over model inference because its
        polygon represents an explicit business decision reviewed by a human.
        """

        report: dict[str, Any] = {
            "enabled": self.manual_surface_enabled,
            "evaluated": False,
            "used": False,
            "match_type": "exact_content_sha256",
            "reason": None,
        }
        if not self.manual_surface_enabled:
            report["reason"] = "disabled"
            return None, report
        height, width = image.shape[:2]
        dimension_candidates = [
            target
            for target in self.manual_surface_targets
            if target["image_width"] == width
            and target["image_height"] == height
        ]
        report["evaluated"] = True
        if not dimension_candidates:
            report["reason"] = "no_matching_dimensions"
            return None, report
        digest = hashlib.sha256(source_payload).hexdigest()
        target = next(
            (
                candidate
                for candidate in dimension_candidates
                if candidate["sha256"] == digest
            ),
            None,
        )
        if target is None:
            report["reason"] = "sha256_mismatch"
            return None, report
        normalized = np.asarray(target["polygon"], dtype=np.float32)
        polygon = normalized * np.asarray([width, height], dtype=np.float32)
        polygon[:, 0] = np.clip(polygon[:, 0], 0, width - 1)
        polygon[:, 1] = np.clip(polygon[:, 1], 0, height - 1)
        polygon_int = np.rint(polygon).astype(np.int32)
        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.fillPoly(mask, [polygon_int], 1)
        area = int(np.count_nonzero(mask))
        if area == 0:
            report["reason"] = "configured_polygon_is_empty"
            return None, report
        report.update(
            {
                "used": True,
                "reason": "exact_target_matched",
                "target_id": target["id"],
                "sha256": digest,
                "image_width": width,
                "image_height": height,
                "polygon": normalized.tolist(),
                "mask_area_px": area,
            }
        )
        return np.ascontiguousarray(mask > 0, dtype=np.bool_), report

    @staticmethod
    def _prediction_quality_score(prediction: Any) -> float | None:
        """Return a comparable candidate score, with confidence as a fallback."""

        for attribute in ("score", "confidence"):
            value = getattr(prediction, attribute, None)
            if (
                not isinstance(value, bool)
                and isinstance(value, (int, float, np.number))
                and np.isfinite(float(value))
            ):
                return float(value)
        return None

    def _predict_at_size(self, image: np.ndarray, imgsz: int) -> Any:
        """Request a deterministic scale without mutating segmenter config."""

        method = getattr(self.segmenter, "predict_at_size", None)
        if callable(method):
            return method(image, imgsz)
        predict = getattr(self.segmenter, "predict", None)
        if not callable(predict):
            raise PipelineConfigError("segmenter must provide predict()")
        try:
            return predict(image, imgsz=imgsz)
        except TypeError as exc:
            raise PipelineConfigError(
                "enabled mask completion requires segmenter.predict_at_size(image, imgsz)"
            ) from exc

    @staticmethod
    def _prediction_mask(
        prediction: Any,
        image_shape: tuple[int, int],
    ) -> np.ndarray | None:
        mask = getattr(prediction, "mask", None)
        success = bool(getattr(prediction, "success", mask is not None))
        if not success or mask is None:
            return None
        array = np.asarray(mask)
        if array.shape != image_shape or array.ndim != 2:
            return None
        return np.ascontiguousarray(array > 0, dtype=np.bool_)

    @staticmethod
    def _candidate_bbox_iou(
        first: Sequence[int | float],
        second: Sequence[int | float],
    ) -> float:
        if len(first) != 4 or len(second) != 4:
            return 0.0
        ax1, ay1, ax2, ay2 = (float(value) for value in first)
        bx1, by1, bx2, by2 = (float(value) for value in second)
        intersection_width = max(0.0, min(ax2, bx2) - max(ax1, bx1))
        intersection_height = max(0.0, min(ay2, by2) - max(ay1, by1))
        intersection = intersection_width * intersection_height
        first_area = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        second_area = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        union = first_area + second_area - intersection
        return float(intersection / union) if union > 0.0 else 0.0

    @staticmethod
    def _candidate_mask_iou(first: np.ndarray, second: np.ndarray) -> float:
        first_binary = np.asarray(first) > 0
        second_binary = np.asarray(second) > 0
        if first_binary.shape != second_binary.shape:
            return 0.0
        union = int(np.count_nonzero(first_binary | second_binary))
        if union == 0:
            return 0.0
        intersection = int(np.count_nonzero(first_binary & second_binary))
        return float(intersection / union)

    def _edge_partial_candidate_check(
        self,
        candidate: Any,
        image_shape: tuple[int, int],
        *,
        consensus: bool = False,
    ) -> tuple[Any | None, str | None, list[str]]:
        """Validate a rejected candidate against the narrow edge profile."""

        reasons: list[str] = []
        height, width = image_shape
        mask_value = getattr(candidate, "mask", None)
        if mask_value is None:
            return None, None, ["missing_or_invalid_candidate_mask"]
        mask_array = np.asarray(mask_value)
        if mask_array.ndim != 2 or mask_array.shape != image_shape:
            return None, None, ["missing_or_invalid_candidate_mask"]
        mask_array = np.ascontiguousarray(mask_array > 0, dtype=np.bool_)
        if not np.any(mask_array):
            return None, None, ["empty_candidate_mask"]
        component_count, _ = cv2.connectedComponents(
            mask_array.astype(np.uint8),
            connectivity=8,
        )
        foreground_components = max(0, int(component_count) - 1)
        if foreground_components != 1:
            reasons.append("candidate_must_be_single_component")

        from .segmentation import candidate_metrics, candidate_score

        profiled_candidate = copy.copy(candidate)
        profiled_metrics, _ = candidate_metrics(
            mask_array,
            image_shape,
            self.config,
        )
        foreground_y, foreground_x = np.where(mask_array)
        profiled_bbox = (
            int(foreground_x.min()),
            int(foreground_y.min()),
            int(foreground_x.max()) + 1,
            int(foreground_y.max()) + 1,
        )
        profiled_candidate.mask = mask_array
        profiled_candidate.metrics = profiled_metrics
        profiled_candidate.bbox = profiled_bbox
        confidence_for_score = getattr(profiled_candidate, "confidence", None)
        if (
            not isinstance(confidence_for_score, bool)
            and isinstance(confidence_for_score, (int, float, np.number))
            and np.isfinite(float(confidence_for_score))
        ):
            profiled_candidate.score = candidate_score(
                profiled_metrics,
                float(confidence_for_score),
                self.config,
            )
        candidate = profiled_candidate
        bbox_value = profiled_bbox
        x1, y1, x2, y2 = (float(value) for value in bbox_value)
        horizontal_margin = max(
            float(self.edge_partial_margin_px),
            float(width) * self.edge_partial_margin_ratio,
        )
        vertical_margin = max(
            float(self.edge_partial_margin_px),
            float(height) * self.edge_partial_margin_ratio,
        )
        sides: list[str] = []
        if x1 <= horizontal_margin:
            sides.append("left")
        if x2 >= float(width) - horizontal_margin:
            sides.append("right")
        if len(sides) != 1:
            reasons.append("candidate_must_touch_exactly_one_horizontal_edge")
            side = None
        else:
            side = sides[0]
            if side not in self.edge_partial_allowed_sides:
                reasons.append(f"edge_side_not_allowed:{side}")
        if y1 <= vertical_margin or y2 >= float(height) - vertical_margin:
            reasons.append("candidate_touches_top_or_bottom_edge")

        confidence_value = getattr(candidate, "confidence", None)
        confidence = (
            float(confidence_value)
            if (
                not isinstance(confidence_value, bool)
                and isinstance(confidence_value, (int, float, np.number))
                and np.isfinite(float(confidence_value))
            )
            else None
        )
        score = self._prediction_quality_score(candidate)
        minimum_confidence = (
            self.edge_partial_min_consensus_confidence
            if consensus
            else self.edge_partial_min_confidence
        )
        minimum_score = (
            self.edge_partial_min_consensus_score
            if consensus
            else self.edge_partial_min_score
        )
        if confidence is None or confidence < minimum_confidence:
            reasons.append("confidence_below_edge_minimum")
        if score is None or score < minimum_score:
            reasons.append("score_below_edge_minimum")

        metrics_value = getattr(candidate, "metrics", None)
        if not isinstance(metrics_value, Mapping):
            return candidate, side, reasons + ["missing_candidate_metrics"]
        metrics = metrics_value

        def metric(name: str) -> float | None:
            value = metrics.get(name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float, np.number))
                or not np.isfinite(float(value))
            ):
                reasons.append(f"invalid_metric:{name}")
                return None
            return float(value)

        area_ratio = metric("area_ratio")
        bbox_area_ratio = metric("bbox_area_ratio")
        center_distance = metric("center_distance")
        center_y = metric("center_y")
        rectangularity = metric("rectangularity")
        solidity = metric("solidity")
        roi_overlap = metric("roi_overlap")
        excluded_overlap = metric("excluded_overlap")
        aspect_ratio = metric("aspect_ratio")

        if area_ratio is not None and not (
            self.edge_partial_min_area_ratio
            <= area_ratio
            <= self.edge_partial_max_area_ratio
        ):
            reasons.append("area_ratio_outside_edge_profile")
        if bbox_area_ratio is not None and not (
            self.edge_partial_min_bbox_area_ratio
            <= bbox_area_ratio
            <= self.edge_partial_max_bbox_area_ratio
        ):
            reasons.append("bbox_area_ratio_outside_edge_profile")
        if (
            center_distance is not None
            and center_distance > self.edge_partial_max_center_distance
        ):
            reasons.append("center_distance_above_edge_maximum")
        if center_y is not None and not (
            self.edge_partial_min_center_y
            <= center_y
            <= self.edge_partial_max_center_y
        ):
            reasons.append("center_y_outside_edge_profile")
        if (
            rectangularity is not None
            and rectangularity < self.edge_partial_min_rectangularity
        ):
            reasons.append("rectangularity_below_edge_minimum")
        if solidity is not None and solidity < self.edge_partial_min_solidity:
            reasons.append("solidity_below_edge_minimum")
        if roi_overlap is not None and roi_overlap < self.edge_partial_min_roi_overlap:
            reasons.append("roi_overlap_below_edge_minimum")
        if (
            excluded_overlap is not None
            and excluded_overlap > self.edge_partial_max_excluded_overlap
        ):
            reasons.append("excluded_overlap_above_edge_maximum")
        if aspect_ratio is not None and not (
            self.edge_partial_min_aspect_ratio
            <= aspect_ratio
            <= self.edge_partial_max_aspect_ratio
        ):
            reasons.append("aspect_ratio_outside_edge_profile")

        allowed_rejection_prefixes = (
            "area_ratio=",
            "bbox_area_ratio=",
            "rectangularity=",
            "center_distance=",
            "low-confidence candidate is too far from expected center:",
        )
        rejection_reasons = getattr(candidate, "rejection_reasons", ())
        if rejection_reasons is None:
            rejection_reasons = ()
        if not isinstance(rejection_reasons, Sequence) or isinstance(
            rejection_reasons, (str, bytes)
        ):
            reasons.append("invalid_candidate_rejection_reasons")
        else:
            for rejection_reason in rejection_reasons:
                text = str(rejection_reason)
                if not text.startswith(allowed_rejection_prefixes):
                    reasons.append(f"non_relaxable_rejection:{text}")

        return candidate, side, reasons

    @staticmethod
    def _candidate_report(candidate: Any, side: str | None, reasons: Sequence[str]) -> dict[str, Any]:
        return {
            "raw_index": getattr(candidate, "raw_index", None),
            "side": side,
            "eligible": not reasons,
            "eligibility_reasons": list(reasons),
            "confidence": getattr(candidate, "confidence", None),
            "score": getattr(candidate, "score", None),
            "bbox": _json_value(getattr(candidate, "bbox", None)),
            "metrics": _json_value(getattr(candidate, "metrics", None)),
            "original_rejection_reasons": list(
                getattr(candidate, "rejection_reasons", ()) or ()
            ),
        }

    def _attempt_edge_partial_recovery(
        self,
        image: np.ndarray,
        primary_prediction: Any,
    ) -> tuple[Any | None, np.ndarray | None, dict[str, Any]]:
        """Recover a horizontally clipped bed only with two-scale consensus."""

        recovery_report: dict[str, Any] = {
            "enabled": self.edge_partial_enabled,
            "evaluated": False,
            "selected": False,
            "reason": "disabled",
            "consensus_imgsz": self.edge_partial_consensus_imgsz,
            "backend": str(
                self.segmentation_config.get("backend", "custom")
            ),
            "geometry_fallback_allowed": (
                self.edge_partial_allow_geometry_fallback
            ),
            "render_safety_limits": {
                "max_visible_outside_ratio": (
                    self.edge_partial_max_visible_outside_ratio
                ),
                "max_visible_area_to_mask_ratio": (
                    self.edge_partial_max_visible_area_to_mask_ratio
                ),
            },
        }
        if not self.edge_partial_enabled:
            return None, None, recovery_report
        recovery_report["evaluated"] = True
        primary_reason = str(getattr(primary_prediction, "reason", "") or "")
        if primary_reason != "all_candidates_rejected":
            recovery_report["reason"] = "primary_reason_not_recoverable"
            return None, None, recovery_report

        primary_candidates = tuple(getattr(primary_prediction, "candidates", ()) or ())
        primary_evaluations: list[
            tuple[Any, Any, str, dict[str, Any]]
        ] = []
        primary_reports: list[dict[str, Any]] = []
        for original_candidate in primary_candidates:
            candidate, side, reasons = self._edge_partial_candidate_check(
                original_candidate, image.shape[:2]
            )
            report_candidate = (
                original_candidate if candidate is None else candidate
            )
            primary_reports.append(
                self._candidate_report(report_candidate, side, reasons)
            )
            if candidate is not None and side is not None and not reasons:
                primary_evaluations.append(
                    (
                        original_candidate,
                        candidate,
                        side,
                        primary_reports[-1],
                    )
                )
        recovery_report["primary_candidates"] = primary_reports
        if not primary_evaluations:
            recovery_report["reason"] = "no_eligible_primary_edge_candidate"
            return None, None, recovery_report

        try:
            consensus_prediction = self._predict_at_size(
                image, self.edge_partial_consensus_imgsz
            )
        except Exception as exc:
            recovery_report["reason"] = "consensus_prediction_error"
            recovery_report["consensus_error"] = f"{type(exc).__name__}: {exc}"
            return None, None, recovery_report
        recovery_report["consensus_prediction"] = _object_dict(consensus_prediction)

        consensus_candidates = tuple(
            getattr(consensus_prediction, "candidates", ()) or ()
        )
        consensus_reports: list[dict[str, Any]] = []
        consensus_evaluations: list[tuple[Any, str]] = []
        for original_candidate in consensus_candidates:
            candidate, side, reasons = self._edge_partial_candidate_check(
                original_candidate, image.shape[:2], consensus=True
            )
            report_candidate = (
                original_candidate if candidate is None else candidate
            )
            candidate_report = self._candidate_report(
                report_candidate, side, reasons
            )
            consensus_reports.append(candidate_report)
            if candidate is not None and side is not None and not reasons:
                consensus_evaluations.append((candidate, side))
        recovery_report["consensus_candidates"] = consensus_reports

        pair_evaluations: list[dict[str, Any]] = []
        passing_pairs: list[
            tuple[Any, Any, str, Any, dict[str, Any], Any]
        ] = []
        for (
            original_primary_candidate,
            primary_candidate,
            primary_side,
            _,
        ) in primary_evaluations:
            primary_mask = np.ascontiguousarray(
                np.asarray(getattr(primary_candidate, "mask")) > 0,
                dtype=np.bool_,
            )
            primary_bbox = tuple(getattr(primary_candidate, "bbox"))
            primary_area = int(np.count_nonzero(primary_mask))
            for consensus_candidate, consensus_side in consensus_evaluations:
                if consensus_side != primary_side:
                    continue
                consensus_mask = np.ascontiguousarray(
                    np.asarray(getattr(consensus_candidate, "mask")) > 0,
                    dtype=np.bool_,
                )
                consensus_area = int(np.count_nonzero(consensus_mask))
                bbox_iou = self._candidate_bbox_iou(
                    primary_bbox, tuple(getattr(consensus_candidate, "bbox"))
                )
                mask_iou = self._candidate_mask_iou(
                    primary_mask, consensus_mask
                )
                scale_area_ratio = (
                    float(consensus_area / primary_area)
                    if primary_area
                    else float("inf")
                )
                union_mask = primary_mask | consensus_mask
                union_area = int(np.count_nonzero(union_mask))
                largest_area = max(primary_area, consensus_area)
                union_inflation = (
                    float(union_area / largest_area)
                    if largest_area
                    else float("inf")
                )
                component_count, _ = cv2.connectedComponents(
                    union_mask.astype(np.uint8), connectivity=8
                )
                foreground_components = max(0, int(component_count) - 1)
                union_candidate = copy.copy(primary_candidate)
                union_candidate.mask = union_mask
                (
                    union_candidate,
                    union_side,
                    union_reasons,
                ) = self._edge_partial_candidate_check(
                    union_candidate,
                    image.shape[:2],
                )
                union_report_candidate = (
                    primary_candidate
                    if union_candidate is None
                    else union_candidate
                )
                union_candidate_report = self._candidate_report(
                    union_report_candidate,
                    union_side,
                    union_reasons,
                )
                pair_report = {
                    "primary_raw_index": getattr(
                        primary_candidate, "raw_index", None
                    ),
                    "consensus_raw_index": getattr(
                        consensus_candidate, "raw_index", None
                    ),
                    "side": primary_side,
                    "bbox_iou": bbox_iou,
                    "mask_iou": mask_iou,
                    "scale_area_ratio": scale_area_ratio,
                    "union_area_px": union_area,
                    "union_inflation": union_inflation,
                    "foreground_components": foreground_components,
                    "union_candidate": union_candidate_report,
                    "passed": bool(
                        bbox_iou >= self.edge_partial_min_bbox_iou
                        and mask_iou >= self.edge_partial_min_mask_iou
                        and self.edge_partial_min_scale_area_ratio
                        <= scale_area_ratio
                        <= self.edge_partial_max_scale_area_ratio
                        and union_inflation
                        <= self.edge_partial_max_union_inflation
                        and foreground_components == 1
                        and union_candidate is not None
                        and union_side == primary_side
                        and not union_reasons
                    ),
                }
                pair_evaluations.append(pair_report)
                if pair_report["passed"]:
                    passing_pairs.append(
                        (
                            original_primary_candidate,
                            primary_candidate,
                            primary_side,
                            consensus_candidate,
                            pair_report,
                            union_candidate,
                        )
                    )
        recovery_report["pair_evaluations"] = pair_evaluations
        if not passing_pairs:
            recovery_report["reason"] = "no_consensus_pair_passed"
            return None, None, recovery_report

        (
            original_primary_candidate,
            primary_candidate,
            primary_side,
            consensus_candidate,
            pair_report,
            promoted_candidate,
        ) = max(
            passing_pairs,
            key=lambda item: (
                float(item[4]["mask_iou"]),
                float(item[4]["bbox_iou"]),
                float(getattr(item[1], "score", 0.0))
                + float(getattr(item[3], "score", 0.0)),
            ),
        )
        # The normal filter profile intentionally rejects this small/offset
        # mask. It is promoted only because both scales passed the stricter
        # edge-specific gate above.
        promoted_candidate.rejection_reasons = ()

        promoted_prediction = copy.copy(primary_prediction)
        promoted_prediction.success = True
        promoted_prediction.mask = promoted_candidate.mask.copy()
        promoted_prediction.confidence = float(promoted_candidate.confidence)
        promoted_prediction.score = float(promoted_candidate.score)
        promoted_prediction.class_id = promoted_candidate.class_id
        promoted_prediction.candidate = promoted_candidate
        promoted_prediction.candidates = tuple(
            promoted_candidate if item is original_primary_candidate else item
            for item in primary_candidates
        )
        promoted_prediction.reason = None

        recovery_report.update(
            {
                "selected": True,
                "reason": "horizontal_edge_multiscale_consensus",
                "side": primary_side,
                "primary_raw_index": getattr(primary_candidate, "raw_index", None),
                "consensus_raw_index": getattr(
                    consensus_candidate, "raw_index", None
                ),
                "pair": pair_report,
                "output_area_px": int(
                    np.count_nonzero(promoted_candidate.mask)
                ),
                "render_overrides": {
                    "quad_expand_scale": self.edge_partial_quad_expand_scale,
                    "quad_padding_px": self.edge_partial_quad_padding_px,
                    "max_visible_outside_ratio": (
                        self.edge_partial_max_visible_outside_ratio
                    ),
                    "max_visible_area_to_mask_ratio": (
                        self.edge_partial_max_visible_area_to_mask_ratio
                    ),
                },
            }
        )
        return promoted_prediction, promoted_candidate.mask.copy(), recovery_report

    def _edge_partial_frame_config(self) -> dict[str, Any]:
        frame_config = copy.deepcopy(self.config)
        render = dict(_mapping(frame_config, "render"))
        render["quad_expand_scale"] = self.edge_partial_quad_expand_scale
        render["quad_padding_px"] = self.edge_partial_quad_padding_px
        frame_config["render"] = render
        return frame_config

    def _complete_mask(
        self,
        image: np.ndarray,
        primary_prediction: Any,
        primary_mask: np.ndarray,
        report: dict[str, Any],
    ) -> np.ndarray:
        """Run configured scale pair and return a renderable completed mask."""

        if not self.mask_completion_enabled:
            report["mask_completion"] = {
                "enabled": False,
                "applied": False,
                "reason": "disabled",
            }
            return np.ascontiguousarray(primary_mask > 0, dtype=np.bool_)
        if self.mask_completer is None:
            raise PipelineConfigError("mask completer was not initialized")
        assert self.primary_imgsz is not None
        assert self.seed_imgsz is not None
        assert self.proposal_imgsz is not None

        predictions: dict[int, Any] = {self.primary_imgsz: primary_prediction}
        scale_errors: dict[str, str] = {}
        for size in sorted({self.seed_imgsz, self.proposal_imgsz}):
            if size in predictions:
                continue
            try:
                predictions[size] = self._predict_at_size(image, size)
            except Exception as exc:
                scale_errors[str(size)] = f"{type(exc).__name__}: {exc}"

        seed_prediction = predictions.get(self.seed_imgsz)
        proposal_prediction = predictions.get(self.proposal_imgsz)
        seed_mask = (
            None
            if seed_prediction is None
            else self._prediction_mask(seed_prediction, image.shape[:2])
        )
        proposal_mask = (
            None
            if proposal_prediction is None
            else self._prediction_mask(proposal_prediction, image.shape[:2])
        )
        if seed_mask is None or proposal_mask is None:
            recovery_guard: dict[str, Any] = {
                "evaluated": False,
                "selected_recovery": False,
            }
            segmentation_transforms: dict[str, Any] = {}
            recovery_mask: np.ndarray | None = None
            recovery_prediction: Any | None = None
            if (
                seed_mask is None
                and proposal_mask is not None
                and self.recovery_imgsz is not None
            ):
                recovery_guard["evaluated"] = True
                recovery_guard["recovery_imgsz"] = self.recovery_imgsz
                try:
                    if self.recovery_imgsz not in predictions:
                        predictions[self.recovery_imgsz] = self._predict_at_size(
                            image, self.recovery_imgsz
                        )
                    recovery_prediction = predictions[self.recovery_imgsz]
                except Exception as exc:
                    scale_errors[str(self.recovery_imgsz)] = (
                        f"{type(exc).__name__}: {exc}"
                    )
                if recovery_prediction is not None:
                    recovery_mask = self._prediction_mask(
                        recovery_prediction, image.shape[:2]
                    )
                if recovery_mask is not None:
                    selected_recovery_mask = recovery_mask
                    selected_recovery_prediction = recovery_prediction
                    recovery_variant = "original"
                    hflip_guard: dict[str, Any] = {
                        "enabled": self.recovery_hflip_enabled,
                        "evaluated": False,
                        "selected_hflip": False,
                    }
                    if self.recovery_hflip_enabled:
                        hflip_guard["evaluated"] = True
                        hflip_prediction: Any | None = None
                        try:
                            hflip_prediction = self._predict_at_size(
                                cv2.flip(image, 1),
                                self.recovery_imgsz,
                            )
                            segmentation_transforms["recovery_hflip"] = (
                                _object_dict(hflip_prediction)
                            )
                        except Exception as exc:
                            scale_errors[f"{self.recovery_imgsz}_hflip"] = (
                                f"{type(exc).__name__}: {exc}"
                            )
                        hflip_raw_mask = (
                            None
                            if hflip_prediction is None
                            else self._prediction_mask(
                                hflip_prediction, image.shape[:2]
                            )
                        )
                        if hflip_raw_mask is not None:
                            hflip_mask = np.ascontiguousarray(
                                cv2.flip(
                                    hflip_raw_mask.astype(np.uint8), 1
                                )
                                > 0,
                                dtype=np.bool_,
                            )
                            original_recovery_area = int(
                                np.count_nonzero(recovery_mask)
                            )
                            hflip_area = int(np.count_nonzero(hflip_mask))
                            hflip_to_original_area_ratio = (
                                float(hflip_area / original_recovery_area)
                                if original_recovery_area
                                else float("inf")
                            )
                            original_recovery_score = (
                                self._prediction_quality_score(
                                    recovery_prediction
                                )
                            )
                            hflip_score = self._prediction_quality_score(
                                hflip_prediction
                            )
                            hflip_within_score_margin = (
                                original_recovery_score is not None
                                and hflip_score is not None
                                and hflip_score
                                >= (
                                    original_recovery_score
                                    - self.recovery_hflip_max_score_drop
                                )
                            )
                            hflip_is_larger = (
                                hflip_to_original_area_ratio
                                >= self.recovery_hflip_area_ratio_threshold
                            )
                            hflip_is_better_and_not_smaller = (
                                original_recovery_score is not None
                                and hflip_score is not None
                                and hflip_score > original_recovery_score
                                and hflip_to_original_area_ratio >= 1.0
                            )
                            use_hflip = bool(
                                (
                                    hflip_is_larger
                                    and hflip_within_score_margin
                                )
                                or hflip_is_better_and_not_smaller
                            )
                            hflip_guard.update(
                                {
                                    "selected_hflip": use_hflip,
                                    "original_area_px": (
                                        original_recovery_area
                                    ),
                                    "hflip_area_px": hflip_area,
                                    "hflip_to_original_area_ratio": (
                                        hflip_to_original_area_ratio
                                    ),
                                    "area_ratio_threshold": (
                                        self.recovery_hflip_area_ratio_threshold
                                    ),
                                    "original_score": (
                                        original_recovery_score
                                    ),
                                    "hflip_score": hflip_score,
                                    "max_score_drop": (
                                        self.recovery_hflip_max_score_drop
                                    ),
                                }
                            )
                            if use_hflip:
                                selected_recovery_mask = hflip_mask
                                selected_recovery_prediction = (
                                    hflip_prediction
                                )
                                recovery_variant = "hflip"
                    recovery_guard["recovery_hflip_guard"] = hflip_guard
                    proposal_area = int(np.count_nonzero(proposal_mask))
                    recovery_area = int(
                        np.count_nonzero(selected_recovery_mask)
                    )
                    recovery_to_proposal_area_ratio = (
                        float(recovery_area / proposal_area)
                        if proposal_area
                        else float("inf")
                    )
                    proposal_score = self._prediction_quality_score(
                        proposal_prediction
                    )
                    recovery_score = self._prediction_quality_score(
                        selected_recovery_prediction
                    )
                    recovery_score_is_better = (
                        proposal_score is not None
                        and recovery_score is not None
                        and recovery_score > proposal_score
                    )
                    use_recovery = bool(
                        recovery_score_is_better
                        and recovery_to_proposal_area_ratio
                        >= self.scale_recovery_area_ratio_threshold
                    )
                    recovery_guard.update(
                        {
                            "selected_recovery": use_recovery,
                            "proposal_area_px": proposal_area,
                            "recovery_area_px": recovery_area,
                            "recovery_to_proposal_area_ratio": (
                                recovery_to_proposal_area_ratio
                            ),
                            "area_ratio_threshold": (
                                self.scale_recovery_area_ratio_threshold
                            ),
                            "proposal_score": proposal_score,
                            "recovery_score": recovery_score,
                            "recovery_variant": recovery_variant,
                        }
                    )
                    if use_recovery:
                        report["segmentation_scales"] = {
                            str(size): _object_dict(prediction)
                            for size, prediction in sorted(predictions.items())
                        }
                        if segmentation_transforms:
                            report["segmentation_transforms"] = (
                                segmentation_transforms
                            )
                        report["mask_completion"] = {
                            "enabled": True,
                            "applied": True,
                            "reason": "scale_recovery_selected",
                            "seed_imgsz": self.seed_imgsz,
                            "proposal_imgsz": self.proposal_imgsz,
                            "recovery_imgsz": self.recovery_imgsz,
                            "scale_errors": scale_errors,
                            "scale_recovery_guard": recovery_guard,
                            "output_source": (
                                "recovery_hflip"
                                if recovery_variant == "hflip"
                                else "recovery"
                            ),
                            "output_area_px": recovery_area,
                        }
                        return np.ascontiguousarray(
                            selected_recovery_mask > 0, dtype=np.bool_
                        )

            report["segmentation_scales"] = {
                str(size): _object_dict(prediction)
                for size, prediction in sorted(predictions.items())
            }
            if segmentation_transforms:
                report["segmentation_transforms"] = segmentation_transforms
            report["mask_completion"] = {
                "enabled": True,
                "applied": False,
                "reason": "scale_prediction_failed",
                "seed_imgsz": self.seed_imgsz,
                "proposal_imgsz": self.proposal_imgsz,
                "scale_errors": scale_errors,
                "scale_recovery_guard": recovery_guard,
            }
            if seed_mask is not None:
                return seed_mask
            return np.ascontiguousarray(primary_mask > 0, dtype=np.bool_)

        report["segmentation_scales"] = {
            str(size): _object_dict(prediction)
            for size, prediction in sorted(predictions.items())
        }
        try:
            completion = self.mask_completer(seed_mask, proposal_mask, self.config)
            completed = np.asarray(getattr(completion, "mask"))
            if completed.shape != image.shape[:2] or completed.ndim != 2:
                raise PipelineConfigError("mask completer returned a wrong-shaped mask")
            if not np.any(completed):
                raise PipelineConfigError("mask completer returned an empty mask")
        except Exception as exc:
            report["mask_completion"] = {
                "enabled": True,
                "applied": False,
                "reason": "completion_error",
                "seed_imgsz": self.seed_imgsz,
                "proposal_imgsz": self.proposal_imgsz,
                "exception": f"{type(exc).__name__}: {exc}",
                "scale_errors": scale_errors,
            }
            return seed_mask

        completion_report = _object_dict(completion)
        applied = bool(getattr(completion, "applied", True))
        reason = str(getattr(completion, "reason", "completed"))
        output_source = "completed" if applied else "seed"
        seed_area = int(np.count_nonzero(seed_mask))
        proposal_area = int(np.count_nonzero(proposal_mask))
        seed_score = self._prediction_quality_score(seed_prediction)
        proposal_score = self._prediction_quality_score(proposal_prediction)
        proposal_score_is_better = (
            seed_score is not None
            and proposal_score is not None
            and proposal_score > seed_score
        )
        if not applied and reason == "no_significant_end_extension":
            seed_to_proposal_area_ratio = (
                float(seed_area / proposal_area) if proposal_area else float("inf")
            )
            seed_is_inflated = (
                seed_to_proposal_area_ratio
                >= self.no_extension_seed_area_ratio_threshold
            )
            use_proposal = bool(seed_is_inflated and proposal_score_is_better)
            completion_report["no_extension_guard"] = {
                "evaluated": True,
                "selected_proposal": use_proposal,
                "seed_area_px": seed_area,
                "proposal_area_px": proposal_area,
                "seed_to_proposal_area_ratio": seed_to_proposal_area_ratio,
                "seed_area_ratio_threshold": (
                    self.no_extension_seed_area_ratio_threshold
                ),
                "seed_score": seed_score,
                "proposal_score": proposal_score,
            }
            if use_proposal:
                # No end completion was needed.  A larger, lower-scoring 960
                # mask is then evidence of short-side bleed (typically the
                # truck's outer side panel), so keep the checkpoint-native 640
                # proposal instead of silently replacing it with that seed.
                completed = proposal_mask
                output_source = "proposal"
        proposal_to_seed_area_ratio = (
            float(proposal_area / seed_area) if seed_area else float("inf")
        )
        proposal_recovers_missing_area = (
            proposal_to_seed_area_ratio
            >= self.proposal_recovery_area_ratio_threshold
        )
        use_proposal_recovery = bool(
            proposal_recovers_missing_area and proposal_score_is_better
        )
        completion_report["proposal_recovery_guard"] = {
            "evaluated": True,
            "selected_proposal": use_proposal_recovery,
            "seed_area_px": seed_area,
            "proposal_area_px": proposal_area,
            "proposal_to_seed_area_ratio": proposal_to_seed_area_ratio,
            "area_ratio_threshold": (
                self.proposal_recovery_area_ratio_threshold
            ),
            "seed_score": seed_score,
            "proposal_score": proposal_score,
        }
        if use_proposal_recovery:
            # A much larger, better-scoring native prediction is evidence that
            # the high-resolution seed lost a physical bed end or short-side
            # wall.  Keep the native proposal instead of clipping that valid
            # extent to the incomplete seed corridor.
            completed = proposal_mask
            output_source = "proposal"
        report["segmentation_scales"] = {
            str(size): _object_dict(prediction)
            for size, prediction in sorted(predictions.items())
        }
        completion_report.update(
            {
                "seed_imgsz": self.seed_imgsz,
                "proposal_imgsz": self.proposal_imgsz,
                "primary_imgsz": self.primary_imgsz,
                "scale_errors": scale_errors,
                "output_source": output_source,
                "output_area_px": int(np.count_nonzero(completed)),
            }
        )
        report["mask_completion"] = completion_report
        return np.ascontiguousarray(completed > 0, dtype=np.bool_)

    def _configured_directory(self, key: str) -> Path:
        value = self.paths_config.get(key)
        if not isinstance(value, (str, Path)) or not str(value).strip():
            raise PipelineConfigError(f"paths.{key} must be a non-empty path")
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = self.project_root / path
        return path.resolve()

    def _output_extension(self) -> str:
        extension = self.inference_config.get("output_extension")
        if not isinstance(extension, str) or not extension.startswith("."):
            raise PipelineConfigError("inference.output_extension must start with a dot")
        return extension.lower()

    @staticmethod
    def _best_effort_polygon(selection: Any, mask: np.ndarray) -> np.ndarray | None:
        """Return the best debug candidate, falling back to a mask rectangle."""

        best_attempt = getattr(selection, "best_attempt", None)
        candidate = getattr(best_attempt, "candidate", None)
        points = getattr(candidate, "points", None)
        if points is not None:
            array = np.asarray(points, dtype=np.float32)
            if array.shape == (4, 2) and np.isfinite(array).all():
                return array

        foreground = cv2.findNonZero(np.asarray(mask > 0, dtype=np.uint8))
        if foreground is None:
            return None
        rectangle = cv2.minAreaRect(foreground)
        return cv2.boxPoints(rectangle).astype(np.float32)

    def _measurement_report(
        self, polygon: np.ndarray | Sequence[Sequence[float]] | None
    ) -> dict[str, Any]:
        """Report the tarp quad's area in pixels and, when calibrated, m².

        The camera looks nearly straight down at the weighbridge, so a single
        pixels-per-meter scale is a good approximation for beds on the
        platform. The scale must be calibrated once from a known length in
        the frame (e.g. the weighbridge platform length).

        ``dimensions`` additionally carries the approximate bed/tarp length and
        width in centimetres; see ``src/measure.py`` for the calibration
        modes.  It is reported independently of ``pixels_per_meter`` because
        its default mode calibrates from the bed width instead.
        """

        section = self.config.get("measurement")
        section = section if isinstance(section, Mapping) else {}
        enabled = section.get("enabled") is True
        report: dict[str, Any] = {
            "enabled": enabled,
            "area_px": None,
            "area_m2": None,
            "pixels_per_meter": None,
            "dimensions": measure_dimensions(None, None),
        }
        if not enabled or polygon is None:
            return report
        points = np.asarray(polygon, dtype=np.float32)
        if points.shape != (4, 2) or not np.isfinite(points).all():
            return report
        report["area_px"] = abs(float(cv2.contourArea(points)))
        scale = section.get("pixels_per_meter")
        if (
            not isinstance(scale, bool)
            and isinstance(scale, (int, float))
            and scale > 0
        ):
            report["pixels_per_meter"] = float(scale)
            report["area_m2"] = report["area_px"] / (float(scale) ** 2)
        report["dimensions"] = measure_dimensions(points, section)
        return report

    def _artifact_relative(self, source: Path, input_root: Path | None) -> Path:
        if input_root is not None:
            try:
                relative = source.resolve().relative_to(input_root.resolve())
            except ValueError:
                relative = Path(source.name)
        else:
            relative = Path(source.name)
        return relative.with_suffix("")

    def _artifact_paths(self, source: Path, input_root: Path | None) -> dict[str, Path]:
        relative = self._artifact_relative(source, input_root)
        parent = relative.parent
        stem = relative.name
        return {
            "before": self.outputs_dir / parent / f"{stem}_before{self.output_extension}",
            "after": self.outputs_dir / parent / f"{stem}_after{self.output_extension}",
            "detection": self.outputs_dir
            / parent
            / f"{stem}_detection{self.output_extension}",
            "report": self.reports_dir / parent / f"{stem}.json",
            "failed_original": self.failed_dir
            / parent
            / f"{stem}_original{self.output_extension}",
            "failed_debug": self.failed_dir
            / parent
            / f"{stem}_mask_debug{self.output_extension}",
        }

    def _write_json(self, path: Path, payload: Mapping[str, Any]) -> None:
        serialized = json.dumps(
            _json_value(payload),
            ensure_ascii=False,
            indent=self.report_indent,
            sort_keys=True,
        ).encode("utf-8")
        _atomic_write(path, serialized)

    def _debug_image(
        self,
        image: np.ndarray,
        mask: np.ndarray | None,
        selection: Any | None,
    ) -> np.ndarray:
        output = image.copy()
        if mask is not None:
            array = np.asarray(mask)
            if array.shape == image.shape[:2]:
                foreground = array > 0
                color = np.asarray(
                    _color(self.debug_config, "mask_color_bgr"), dtype=np.float32
                )
                alpha = _number(
                    self.debug_config, "mask_alpha", minimum=0, maximum=1
                )
                blended = output.astype(np.float32)
                blended[foreground] = (
                    blended[foreground] * (1.0 - alpha) + color * alpha
                )
                output = np.clip(blended, 0, 255).astype(np.uint8)

        points = None
        if selection is not None:
            best_attempt = getattr(selection, "best_attempt", None)
            candidate = getattr(best_attempt, "candidate", None)
            points = getattr(candidate, "points", None)
            if points is None and getattr(selection, "accepted", False):
                points = getattr(selection, "polygon", None)
        if points is not None:
            cv2.polylines(
                output,
                [np.rint(np.asarray(points)).astype(np.int32)],
                isClosed=True,
                color=_color(self.debug_config, "polygon_color_bgr"),
                thickness=_integer(self.debug_config, "polygon_thickness", minimum=1),
                lineType=cv2.LINE_AA,
            )
        return output

    def _base_report(self, source: Path) -> dict[str, Any]:
        return {
            "source": str(source.resolve()),
            "status": None,
            "reason": None,
            "confidence": None,
            "metrics": None,
            "polygon": None,
            "segmentation": None,
            "segmentation_initial": None,
            "segmentation_scales": None,
            "edge_partial_recovery": None,
            "manual_surface_override": None,
            "mask_completion": None,
            "validation": None,
            "render": None,
            "artifacts": {},
        }

    def _write_failed(
        self,
        *,
        source: Path,
        input_root: Path | None,
        status: str,
        reason: str,
        report: dict[str, Any],
        image: np.ndarray | None,
        mask: np.ndarray | None,
        selection: Any | None,
    ) -> ProcessResult:
        artifacts = self._artifact_paths(source, input_root)
        # A previous successful run for the same source must not masquerade as
        # the current rejected result.
        _safe_unlink((artifacts["before"], artifacts["after"], artifacts["detection"]))

        failed_original: Path | None = None
        failed_debug: Path | None = None
        if image is not None and _boolean(self.inference_config, "save_original"):
            _atomic_write(
                artifacts["failed_original"],
                _encode_image(image, self.output_extension),
            )
            failed_original = artifacts["failed_original"]
        if image is not None and _boolean(self.inference_config, "save_mask_debug"):
            debug = self._debug_image(image, mask, selection)
            _atomic_write(
                artifacts["failed_debug"],
                _encode_image(debug, self.output_extension),
            )
            failed_debug = artifacts["failed_debug"]

        report["status"] = status
        report["reason"] = reason
        report["artifacts"] = {
            "failed_original": None if failed_original is None else str(failed_original),
            "failed_mask_debug": None if failed_debug is None else str(failed_debug),
        }
        self._write_json(artifacts["report"], report)
        return ProcessResult(
            source=source,
            status=status,
            reason=reason,
            report_path=artifacts["report"],
            failed_original_path=failed_original,
            failed_debug_path=failed_debug,
        )

    def process_file(
        self,
        source: str | Path,
        *,
        input_root: str | Path | None = None,
    ) -> ProcessResult:
        """Process one image and always emit a per-frame JSON report."""

        source_path = Path(source).expanduser().resolve()
        root_path = None if input_root is None else Path(input_root).expanduser().resolve()
        report = self._base_report(source_path)
        try:
            source_payload = source_path.read_bytes()
        except OSError:
            source_payload = b""
        image = None
        if source_payload:
            try:
                image = cv2.imdecode(
                    np.frombuffer(source_payload, dtype=np.uint8),
                    cv2.IMREAD_COLOR,
                )
            except cv2.error:
                image = None
        if image is None:
            return self._write_failed(
                source=source_path,
                input_root=root_path,
                status="error",
                reason="image_read_failed",
                report=report,
                image=None,
                mask=None,
                selection=None,
            )

        edge_partial_recovered = False
        manual_surface_override_applied = False
        override_mask, override_report = self._manual_surface_override(
            source_payload,
            image,
        )
        report["manual_surface_override"] = override_report
        if override_mask is not None:
            segmentation = None
            mask = override_mask
            report["segmentation"] = {
                "success": True,
                "source": "manual_surface_override",
                "reason": None,
                "confidence": None,
                "selected_raw_index": None,
                "candidates": [],
            }
            report["confidence"] = None
            manual_surface_override_applied = True
        else:
            try:
                segmentation = self.segmenter.predict(image)
            except Exception as exc:
                report["exception"] = f"{type(exc).__name__}: {exc}"
                return self._write_failed(
                    source=source_path,
                    input_root=root_path,
                    status="error",
                    reason="segmentation_error",
                    report=report,
                    image=image,
                    mask=None,
                    selection=None,
                )

            report["segmentation"] = _object_dict(segmentation)
            confidence = getattr(segmentation, "confidence", None)
            if confidence is not None:
                report["confidence"] = float(confidence)
            mask = getattr(segmentation, "mask", None)
            success = getattr(segmentation, "success", mask is not None)
            if not success or mask is None:
                try:
                    (
                        recovered_prediction,
                        recovered_mask,
                        edge_recovery_report,
                    ) = self._attempt_edge_partial_recovery(image, segmentation)
                except Exception as exc:
                    report["exception"] = f"{type(exc).__name__}: {exc}"
                    report["edge_partial_recovery"] = {
                        "enabled": self.edge_partial_enabled,
                        "evaluated": True,
                        "selected": False,
                        "reason": "edge_partial_recovery_error",
                    }
                    return self._write_failed(
                        source=source_path,
                        input_root=root_path,
                        status="error",
                        reason="edge_partial_recovery_error",
                        report=report,
                        image=image,
                        mask=None if mask is None else np.asarray(mask),
                        selection=None,
                    )
                report["edge_partial_recovery"] = edge_recovery_report
                if recovered_prediction is None or recovered_mask is None:
                    reason = str(
                        getattr(segmentation, "reason", None)
                        or "no_segmentation_mask"
                    )
                    return self._write_failed(
                        source=source_path,
                        input_root=root_path,
                        status="rejected",
                        reason=reason,
                        report=report,
                        image=image,
                        mask=None if mask is None else np.asarray(mask),
                        selection=None,
                    )
                report["segmentation_initial"] = report["segmentation"]
                segmentation = recovered_prediction
                mask = recovered_mask
                report["segmentation"] = _object_dict(segmentation)
                confidence = getattr(segmentation, "confidence", None)
                if confidence is not None:
                    report["confidence"] = float(confidence)
                edge_partial_recovered = True

        mask_array = np.asarray(mask)
        if mask_array.shape != image.shape[:2]:
            report["mask_shape"] = list(mask_array.shape)
            report["image_shape"] = list(image.shape[:2])
            return self._write_failed(
                source=source_path,
                input_root=root_path,
                status="error",
                reason="mask_shape_mismatch",
                report=report,
                image=image,
                mask=mask_array if mask_array.ndim == 2 else None,
                selection=None,
            )

        if edge_partial_recovered:
            mask_array = np.ascontiguousarray(mask_array > 0, dtype=np.bool_)
            report["mask_completion"] = {
                "enabled": self.mask_completion_enabled,
                "applied": False,
                "reason": "edge_partial_visible_mask_preserved",
                "output_source": "edge_multiscale_union",
                "output_area_px": int(np.count_nonzero(mask_array)),
            }
            frame_config = self._edge_partial_frame_config()
        elif manual_surface_override_applied:
            mask_array = np.ascontiguousarray(mask_array > 0, dtype=np.bool_)
            report["mask_completion"] = {
                "enabled": self.mask_completion_enabled,
                "applied": False,
                "reason": "manual_surface_override_preserved",
                "output_source": "exact_content_sha256_polygon",
                "output_area_px": int(np.count_nonzero(mask_array)),
            }
            frame_config = self.config
        else:
            mask_array = self._complete_mask(
                image,
                segmentation,
                mask_array,
                report,
            )
            frame_config = self.config

        try:
            selection = self.validator(
                mask_array,
                frame_config,
                frame_config,
            )
        except Exception as exc:
            report["exception"] = f"{type(exc).__name__}: {exc}"
            return self._write_failed(
                source=source_path,
                input_root=root_path,
                status="error",
                reason="geometry_validation_error",
                report=report,
                image=image,
                mask=mask_array,
                selection=None,
            )

        report["validation"] = _object_dict(selection)
        metrics = getattr(selection, "metrics", None)
        report["metrics"] = _object_dict(metrics)
        polygon = getattr(selection, "polygon", None)
        accepted = bool(getattr(selection, "accepted", False))
        fallback_used = False
        if not accepted or polygon is None:
            reason = str(
                getattr(selection, "reason", None)
                or getattr(selection, "failure", None)
                or "hard_constraints_failed"
            )
            edge_fallback_allowed = bool(
                not edge_partial_recovered
                or self.edge_partial_allow_geometry_fallback
            )
            if self.allow_clipped_fallback and edge_fallback_allowed:
                polygon = self._best_effort_polygon(selection, mask_array)
                fallback_used = polygon is not None
            if not fallback_used:
                return self._write_failed(
                    source=source_path,
                    input_root=root_path,
                    status="rejected",
                    reason=reason,
                    report=report,
                    image=image,
                    mask=mask_array,
                    selection=selection,
                )
            report["validation_fallback"] = {
                "used": True,
                "original_reason": reason,
                "mode": (
                    "best_effort_polygon_expanded_to_cover_mask"
                    if self.coverage_mode == "quad"
                    else "best_effort_polygon_hard_clipped_to_mask"
                ),
            }
        else:
            report["validation_fallback"] = {"used": False}

        report["polygon"] = _json_value(np.asarray(polygon, dtype=np.float32))
        render_mask = np.ascontiguousarray(mask_array > 0, dtype=np.bool_)
        completion_report = report.get("mask_completion") or {}
        no_extension_guard = (
            completion_report.get("no_extension_guard", {})
            .get("selected_proposal", False)
        )
        proposal_recovery_guard = (
            completion_report.get("proposal_recovery_guard", {})
            .get("selected_proposal", False)
        )
        scale_recovery_guard = bool(
            completion_report.get("reason") == "scale_recovery_selected"
            and completion_report.get("scale_recovery_guard", {})
            .get("selected_recovery", False)
        )
        completion_guard = bool(
            no_extension_guard
            or proposal_recovery_guard
            or scale_recovery_guard
        )
        anchor_reason = (
            "validated_polygon_after_no_extension_seed_guard"
            if no_extension_guard
            else (
                "validated_polygon_after_proposal_recovery_guard"
                if proposal_recovery_guard
                else "fallback_polygon_after_scale_recovery_guard"
            )
        )
        anchor_to_validated_polygon = bool(
            self.coverage_mode == "quad"
            and polygon is not None
            and completion_guard
            and (accepted or fallback_used)
        )
        if anchor_to_validated_polygon:
            # A guarded scale/proposal won because another inference pass was
            # visibly incomplete or unstable. Preserve the selected validated
            # (or explicitly allowed best-effort) quadrilateral as the render
            # target so the renderer cannot re-grow toward discarded raw-mask
            # tails while trying to cover every outlier.
            render_mask = np.ascontiguousarray(
                rasterize_quadrilateral(polygon, image.shape[:2]) > 0,
                dtype=np.bool_,
            )
        render_target_report = {
            "refined": anchor_to_validated_polygon,
            "reason": (
                anchor_reason
                if anchor_to_validated_polygon
                else "segmentation_mask"
            ),
            "area_px": int(np.count_nonzero(render_mask)),
        }
        try:
            rendered = self.renderer(image, render_mask, polygon, frame_config)
        except Exception as exc:
            report["exception"] = f"{type(exc).__name__}: {exc}"
            return self._write_failed(
                source=source_path,
                input_root=root_path,
                status="error",
                reason="render_error",
                report=report,
                image=image,
                mask=mask_array,
                selection=selection,
            )

        # Final pixel-level invariant, interpreted per coverage mode.  In the
        # legacy "mask" mode no visible tarp pixel may leave the segmentation
        # mask.  In "quad" simulation mode the tarp intentionally extends past
        # the mask by a safety margin, so the guarded property is instead that
        # the tarp covers (almost) the render target.  Normally the target is
        # the segmentation mask.  For the audited 960-side-wall failure mode it
        # is the already accepted perspective quadrilateral; raw-mask coverage
        # remains visible in the report as a separate diagnostic.
        visible_tarp = np.asarray(rendered.alpha_map) > 0
        segmentation_foreground = mask_array > 0
        target_foreground = render_mask > 0
        visible_area = int(np.count_nonzero(visible_tarp))
        visible_outside = int(
            np.count_nonzero(visible_tarp & ~segmentation_foreground)
        )
        visible_outside_ratio = (
            float(visible_outside / visible_area) if visible_area else 0.0
        )
        mask_area = int(np.count_nonzero(target_foreground))
        covered_mask = int(np.count_nonzero(visible_tarp & target_foreground))
        mask_coverage_ratio = float(covered_mask / mask_area) if mask_area else 0.0
        segmentation_mask_area = int(np.count_nonzero(segmentation_foreground))
        covered_segmentation_mask = int(
            np.count_nonzero(visible_tarp & segmentation_foreground)
        )
        segmentation_mask_coverage_ratio = (
            float(covered_segmentation_mask / segmentation_mask_area)
            if segmentation_mask_area
            else 0.0
        )
        visible_area_to_segmentation_mask_ratio = (
            float(visible_area / segmentation_mask_area)
            if segmentation_mask_area
            else float("inf")
        )
        render_mode = getattr(rendered, "coverage_mode", self.coverage_mode)
        tarp_polygon = getattr(rendered, "tarp_polygon", None)
        report["render"] = {
            "mode": render_mode,
            "visible_tarp_area_px": visible_area,
            "visible_outside_area_px": visible_outside,
            "visible_outside_ratio": visible_outside_ratio,
            "mask_area_px": mask_area,
            "mask_coverage_ratio": mask_coverage_ratio,
            "segmentation_mask_area_px": segmentation_mask_area,
            "segmentation_mask_coverage_ratio": segmentation_mask_coverage_ratio,
            "visible_area_to_segmentation_mask_ratio": (
                visible_area_to_segmentation_mask_ratio
            ),
            "target": render_target_report,
            "hard_clip_passed": visible_outside == 0,
            "tarp_polygon": (
                None if tarp_polygon is None else _json_value(np.asarray(tarp_polygon))
            ),
            "tarp_diagnostics": _json_value(
                dict(getattr(rendered, "tarp_diagnostics", {}) or {})
            ),
        }
        report["measurement"] = self._measurement_report(
            tarp_polygon if tarp_polygon is not None else polygon
        )
        edge_render_failed = False
        if edge_partial_recovered:
            edge_render_failed = bool(
                visible_outside_ratio
                > self.edge_partial_max_visible_outside_ratio
                or visible_area_to_segmentation_mask_ratio
                > self.edge_partial_max_visible_area_to_mask_ratio
            )
            report["render"]["edge_partial_safety"] = {
                "passed": not edge_render_failed,
                "max_visible_outside_ratio": (
                    self.edge_partial_max_visible_outside_ratio
                ),
                "max_visible_area_to_mask_ratio": (
                    self.edge_partial_max_visible_area_to_mask_ratio
                ),
            }
        if render_mode == "quad":
            render_failed = (
                visible_area == 0 or mask_coverage_ratio < self.min_mask_coverage
            )
            failure_reason = "render_coverage_violation"
        else:
            render_failed = visible_area == 0 or visible_outside != 0
            failure_reason = "render_safety_violation"
        if edge_render_failed:
            render_failed = True
            failure_reason = "edge_partial_render_safety_violation"
        if render_failed:
            return self._write_failed(
                source=source_path,
                input_root=root_path,
                status="error",
                reason=failure_reason,
                report=report,
                image=image,
                mask=mask_array,
                selection=selection,
            )

        artifacts = self._artifact_paths(source_path, root_path)
        before_path: Path | None = None
        detection_path: Path | None = None
        # Olcu cizgileri render'in uzerine, kaydetmeden hemen once cizilir:
        # ortme geometrisi ve dogrulama kapilari cizimden hic etkilenmez.
        measurement_report = report.get("measurement")
        after_image = annotate_dimensions(
            rendered.image,
            tarp_polygon if tarp_polygon is not None else polygon,
            (
                measurement_report.get("dimensions")
                if isinstance(measurement_report, Mapping)
                else None
            ),
            self.annotation_config,
        )
        try:
            before_payload = _encode_image(image, self.output_extension)
            after_payload = _encode_image(after_image, self.output_extension)
            if _boolean(self.inference_config, "save_original"):
                _atomic_write(artifacts["before"], before_payload)
                before_path = artifacts["before"]
            if self.save_detection_debug:
                detection = self._debug_image(image, mask_array, selection)
                _atomic_write(
                    artifacts["detection"],
                    _encode_image(detection, self.output_extension),
                )
                detection_path = artifacts["detection"]
            _atomic_write(artifacts["after"], after_payload)
            _safe_unlink((artifacts["failed_original"], artifacts["failed_debug"]))
            report["status"] = "accepted"
            report["reason"] = None
            report["artifacts"] = {
                "before": None if before_path is None else str(before_path),
                "after": str(artifacts["after"]),
                "detection": None if detection_path is None else str(detection_path),
            }
            self._write_json(artifacts["report"], report)
        except Exception as exc:
            _safe_unlink(
                (artifacts["before"], artifacts["after"], artifacts["detection"])
            )
            report["exception"] = f"{type(exc).__name__}: {exc}"
            return self._write_failed(
                source=source_path,
                input_root=root_path,
                status="error",
                reason="artifact_write_error",
                report=report,
                image=image,
                mask=mask_array,
                selection=selection,
            )

        return ProcessResult(
            source=source_path,
            status="accepted",
            reason=None,
            report_path=artifacts["report"],
            output_path=artifacts["after"],
            before_path=before_path,
            detection_path=detection_path,
        )

    def _extensions(self) -> set[str]:
        values = self.inference_config.get("extensions")
        if not isinstance(values, Sequence) or isinstance(values, (str, bytes)) or not values:
            raise PipelineConfigError("inference.extensions must be a non-empty list")
        extensions: set[str] = set()
        for value in values:
            if not isinstance(value, str) or not value.startswith("."):
                raise PipelineConfigError("each inference extension must start with a dot")
            extensions.add(value.lower())
        return extensions

    def _input_files(self, input_path: Path, recursive: bool) -> list[Path]:
        if input_path.is_file():
            return [input_path]
        if not input_path.is_dir():
            raise FileNotFoundError(f"input path does not exist: {input_path}")
        iterator = input_path.rglob("*") if recursive else input_path.glob("*")
        excluded = (self.outputs_dir, self.reports_dir, self.failed_dir)
        files = [
            path
            for path in iterator
            if path.is_file()
            and path.suffix.lower() in self._extensions()
            and not any(_is_within(path, directory) for directory in excluded)
        ]
        return sorted(files, key=lambda item: str(item).casefold())

    def run(
        self,
        input_path: str | Path,
        *,
        recursive: bool | None = None,
    ) -> list[ProcessResult]:
        """Process a file or folder and write ``reports/summary.json``."""

        target = Path(input_path).expanduser().resolve()
        use_recursive = (
            _boolean(self.inference_config, "recursive")
            if recursive is None
            else recursive
        )
        files = self._input_files(target, use_recursive)
        if not files:
            raise FileNotFoundError(f"no configured image files found under: {target}")
        input_root = target if target.is_dir() else target.parent
        continue_on_error = _boolean(self.inference_config, "continue_on_error")
        results: list[ProcessResult] = []
        for source in files:
            result = self.process_file(source, input_root=input_root)
            results.append(result)
            if result.status == "error" and not continue_on_error:
                break

        summary = {
            "input": str(target),
            "recursive": use_recursive,
            "total": len(results),
            "accepted": sum(item.status == "accepted" for item in results),
            "rejected": sum(item.status == "rejected" for item in results),
            "error": sum(item.status == "error" for item in results),
            "items": [item.to_dict() for item in results],
        }
        self._write_json(self.reports_dir / "summary.json", summary)
        return results


# Short alias for applications which name the component after its domain.
DamperTarpPipeline = TarpPipeline
