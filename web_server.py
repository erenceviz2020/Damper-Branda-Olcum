"""Small, dependency-free browser UI for the fail-closed tarp pipeline.

The HTTP layer deliberately delegates all segmentation, validation and render
decisions to :class:`src.pipeline.TarpPipeline`.  It never turns a rejected
frame into a successful response and it only serves artifacts from the three
configured output roots.
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
from dataclasses import dataclass
from email.parser import BytesParser
from email.policy import default as email_policy
from functools import partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import mimetypes
from pathlib import Path, PurePosixPath
import secrets
import tempfile
import threading
import time
from typing import Any, Mapping, Sequence
from urllib.parse import quote, unquote, urlsplit
import uuid

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from src.config import load_config
from src.pipeline import ProcessResult, TarpPipeline


PROJECT_ROOT = Path(__file__).resolve().parent
WEB_ROOT = PROJECT_ROOT / "web"
DEFAULT_MAX_UPLOAD_BYTES = 12 * 1024 * 1024
MAX_MULTIPART_OVERHEAD_BYTES = 1024 * 1024
DEFAULT_MAX_IMAGE_WIDTH = 4096
DEFAULT_MAX_IMAGE_HEIGHT = 4096
DEFAULT_MAX_IMAGE_PIXELS = 4096 * 4096
ALLOWED_IMAGES = {
    "image/jpeg": (".jpg", b"\xff\xd8\xff"),
    "image/png": (".png", b"\x89PNG\r\n\x1a\n"),
}


class WebRequestError(ValueError):
    """An expected client error with a stable machine-readable code."""

    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = int(status)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class UploadedImage:
    """Validated upload payload. The untrusted name is display-only."""

    display_name: str
    media_type: str
    extension: str
    data: bytes


@dataclass(frozen=True)
class ArtifactGrant:
    """One short-lived, unguessable authorization for an exact artifact."""

    path: Path
    expires_at: float


def _safe_display_name(filename: str | None) -> str:
    """Strip both POSIX and Windows components from an untrusted name."""

    value = (filename or "upload").replace("\\", "/")
    name = PurePosixPath(value).name.strip().replace("\x00", "")
    name = name.lstrip(". ")
    return name[:160] or "upload"


def _validate_image_bytes(
    payload: bytes,
    declared_type: str,
    max_upload_bytes: int,
    max_image_width: int,
    max_image_height: int,
    max_image_pixels: int,
    allowed_extensions: Sequence[str],
) -> tuple[str, str]:
    if not payload:
        raise WebRequestError(HTTPStatus.BAD_REQUEST, "empty_file", "Dosya boş.")
    if len(payload) > max_upload_bytes:
        raise WebRequestError(
            HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
            "file_too_large",
            f"Görsel izin verilen {max_upload_bytes} bayt sınırını aşıyor.",
        )

    media_type = declared_type.lower().split(";", 1)[0].strip()
    specification = ALLOWED_IMAGES.get(media_type)
    if specification is None:
        raise WebRequestError(
            HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
            "unsupported_image_type",
            "Yalnızca JPG ve PNG görseller desteklenir.",
        )
    extension, signature = specification
    allowed = {str(value).lower() for value in allowed_extensions}
    type_is_allowed = (
        media_type == "image/jpeg" and bool(allowed & {".jpg", ".jpeg"})
    ) or (media_type == "image/png" and ".png" in allowed)
    if not type_is_allowed:
        raise WebRequestError(
            HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
            "image_type_disabled",
            "Bu görsel biçimi sunucu yapılandırmasında kapalı.",
        )
    if not payload.startswith(signature):
        raise WebRequestError(
            HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
            "invalid_image_signature",
            "Dosya içeriği bildirilen JPG/PNG biçimiyle eşleşmiyor.",
        )
    try:
        with Image.open(BytesIO(payload)) as image_header:
            width, height = image_header.size
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise WebRequestError(
            HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
            "invalid_image_header",
            "Görsel başlığı okunamadı.",
        ) from exc
    if (
        width <= 0
        or height <= 0
        or width > max_image_width
        or height > max_image_height
        or width * height > max_image_pixels
    ):
        raise WebRequestError(
            HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
            "image_dimensions_too_large",
            "Görsel piksel boyutları izin verilen sınırı aşıyor.",
        )
    try:
        decoded = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
    except cv2.error as exc:
        raise WebRequestError(
            HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
            "invalid_image",
            "Görsel çözümlenemedi.",
        ) from exc
    if decoded is None or decoded.ndim != 3 or decoded.shape[2] != 3:
        raise WebRequestError(
            HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
            "invalid_image",
            "Görsel çözümlenemedi veya geçerli bir renkli görüntü değil.",
        )
    return media_type, extension


def parse_multipart_upload(
    content_type: str,
    body: bytes,
    *,
    max_upload_bytes: int,
    multipart_overhead_bytes: int = MAX_MULTIPART_OVERHEAD_BYTES,
    field_name: str = "image",
    max_image_width: int = DEFAULT_MAX_IMAGE_WIDTH,
    max_image_height: int = DEFAULT_MAX_IMAGE_HEIGHT,
    max_image_pixels: int = DEFAULT_MAX_IMAGE_PIXELS,
    allowed_extensions: Sequence[str] = (".jpg", ".jpeg", ".png"),
) -> UploadedImage:
    """Extract and validate the single ``image`` multipart field."""

    if not content_type.lower().startswith("multipart/form-data"):
        raise WebRequestError(
            HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
            "multipart_required",
            "İstek multipart/form-data olmalı.",
        )
    if len(body) > max_upload_bytes + multipart_overhead_bytes:
        raise WebRequestError(
            HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
            "request_too_large",
            "Yükleme isteği izin verilen sınırı aşıyor.",
        )

    envelope = (
        f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("ascii")
        + body
    )
    try:
        message = BytesParser(policy=email_policy).parsebytes(envelope)
    except (ValueError, TypeError) as exc:
        raise WebRequestError(
            HTTPStatus.BAD_REQUEST,
            "invalid_multipart",
            "Yükleme formu çözümlenemedi.",
        ) from exc
    if not message.is_multipart():
        raise WebRequestError(
            HTTPStatus.BAD_REQUEST,
            "invalid_multipart",
            "Geçerli bir multipart sınırı bulunamadı.",
        )

    image_parts = []
    for part in message.iter_parts():
        if part.get_content_disposition() != "form-data":
            continue
        if part.get_param("name", header="content-disposition") == field_name:
            image_parts.append(part)
    if len(image_parts) != 1:
        raise WebRequestError(
            HTTPStatus.BAD_REQUEST,
            "single_image_required",
            f"'{field_name}' alanında tam olarak bir görsel gönderilmelidir.",
        )

    part = image_parts[0]
    payload = part.get_payload(decode=True)
    if not isinstance(payload, bytes):
        raise WebRequestError(
            HTTPStatus.BAD_REQUEST,
            "invalid_file_payload",
            "Görsel verisi okunamadı.",
        )
    media_type, extension = _validate_image_bytes(
        payload,
        part.get_content_type(),
        max_upload_bytes,
        max_image_width,
        max_image_height,
        max_image_pixels,
        allowed_extensions,
    )
    return UploadedImage(
        display_name=_safe_display_name(part.get_filename()),
        media_type=media_type,
        extension=extension,
        data=payload,
    )


class WebApplication:
    """Testable web adapter around one shared pipeline instance."""

    def __init__(
        self,
        config: Mapping[str, Any],
        *,
        project_root: str | Path,
        pipeline: TarpPipeline | Any | None = None,
        max_upload_bytes: int | None = None,
    ) -> None:
        self.config = dict(config)
        self.project_root = Path(project_root).expanduser().resolve()
        self.pipeline = pipeline or TarpPipeline(
            self.config,
            project_root=self.project_root,
        )
        web_config = self.config.get("web", {})
        if not isinstance(web_config, Mapping):
            raise ValueError("web config section must be a mapping")
        configured_limit = web_config.get("max_upload_bytes", DEFAULT_MAX_UPLOAD_BYTES)
        effective_limit = configured_limit if max_upload_bytes is None else max_upload_bytes
        if isinstance(effective_limit, bool) or not isinstance(effective_limit, int):
            raise ValueError("web.max_upload_bytes must be an integer")
        if effective_limit <= 0:
            raise ValueError("web.max_upload_bytes must be positive")
        self.max_upload_bytes = effective_limit

        overhead = web_config.get(
            "multipart_overhead_bytes", MAX_MULTIPART_OVERHEAD_BYTES
        )
        if isinstance(overhead, bool) or not isinstance(overhead, int) or overhead <= 0:
            raise ValueError("web.multipart_overhead_bytes must be a positive integer")
        self.multipart_overhead_bytes = overhead

        timeout = web_config.get("request_timeout_seconds")
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or timeout <= 0
        ):
            raise ValueError("web.request_timeout_seconds must be positive")
        self.request_timeout_seconds = float(timeout)

        field_name = web_config.get("upload_field_name")
        if not isinstance(field_name, str) or not field_name.strip():
            raise ValueError("web.upload_field_name must be a non-empty string")
        self.upload_field_name = field_name.strip()

        allowed_extensions = web_config.get("allowed_extensions")
        supported_extensions = {".jpg", ".jpeg", ".png"}
        if (
            not isinstance(allowed_extensions, Sequence)
            or isinstance(allowed_extensions, (str, bytes))
            or not allowed_extensions
        ):
            raise ValueError("web.allowed_extensions must be a non-empty list")
        normalized_extensions = {
            str(extension).lower() for extension in allowed_extensions
        }
        if not normalized_extensions.issubset(supported_extensions):
            raise ValueError("web.allowed_extensions may contain only JPG/JPEG/PNG")
        self.allowed_extensions = tuple(sorted(normalized_extensions))

        def positive_integer(key: str) -> int:
            value = web_config.get(key)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"web.{key} must be a positive integer")
            return value

        self.max_image_width = positive_integer("max_image_width")
        self.max_image_height = positive_integer("max_image_height")
        self.max_image_pixels = positive_integer("max_image_pixels")
        self.max_concurrent_requests = positive_integer("max_concurrent_requests")
        self.artifact_ttl_seconds = positive_integer("artifact_ttl_seconds")
        self.max_artifact_tokens = positive_integer("max_artifact_tokens")
        self.max_persisted_web_files = positive_integer("max_persisted_web_files")

        self._inference_lock = threading.Lock()
        self._request_slots = threading.BoundedSemaphore(self.max_concurrent_requests)
        self._artifact_lock = threading.Lock()
        self._artifact_grants: OrderedDict[str, ArtifactGrant] = OrderedDict()
        self.artifact_roots = (
            Path(self.pipeline.outputs_dir).resolve(),
            Path(self.pipeline.failed_dir).resolve(),
        )

    def try_acquire_request(self) -> bool:
        return self._request_slots.acquire(blocking=False)

    def release_request(self) -> None:
        self._request_slots.release()

    def _is_publishable_artifact(self, path: Path) -> bool:
        for root in self.artifact_roots:
            try:
                path.relative_to(root)
                return True
            except ValueError:
                continue
        return False

    def _purge_artifact_grants(self, now: float) -> None:
        expired = [
            token
            for token, grant in self._artifact_grants.items()
            if grant.expires_at <= now or not grant.path.is_file()
        ]
        for token in expired:
            self._artifact_grants.pop(token, None)
        while len(self._artifact_grants) >= self.max_artifact_tokens:
            self._artifact_grants.popitem(last=False)

    def _cleanup_persisted_web_files(self, protected: set[Path]) -> None:
        roots = (*self.artifact_roots, Path(self.pipeline.reports_dir).resolve())
        candidates: list[Path] = []
        for root in roots:
            if root.is_dir():
                candidates.extend(
                    path.resolve()
                    for path in root.rglob("web_*")
                    if path.is_file()
                )
        if len(candidates) <= self.max_persisted_web_files:
            return
        candidates.sort(key=lambda path: path.stat().st_mtime, reverse=True)
        keep = set(candidates[: self.max_persisted_web_files]) | protected
        for path in candidates:
            if path not in keep:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass

    def artifact_url(self, path: str | Path | None) -> str | None:
        if path is None:
            return None
        resolved = Path(path).resolve()
        if not resolved.is_file() or not self._is_publishable_artifact(resolved):
            return None
        now = time.monotonic()
        token = secrets.token_urlsafe(32)
        with self._artifact_lock:
            self._purge_artifact_grants(now)
            self._artifact_grants[token] = ArtifactGrant(
                path=resolved,
                expires_at=now + self.artifact_ttl_seconds,
            )
        return f"/artifacts/{token}/{quote(resolved.name, safe='')}"

    def resolve_artifact(self, token: str, encoded_name: str) -> Path:
        requested_name = unquote(encoded_name)
        if (
            not token
            or not requested_name
            or "/" in requested_name
            or "\\" in requested_name
            or requested_name in {".", ".."}
        ):
            raise WebRequestError(
                HTTPStatus.BAD_REQUEST, "invalid_artifact_path", "Geçersiz dosya yolu."
            )
        now = time.monotonic()
        with self._artifact_lock:
            self._purge_artifact_grants(now)
            grant = self._artifact_grants.get(token)
        if grant is None:
            raise WebRequestError(HTTPStatus.NOT_FOUND, "not_found", "Dosya bulunamadı.")
        if requested_name != grant.path.name or not grant.path.is_file():
            raise WebRequestError(HTTPStatus.NOT_FOUND, "not_found", "Dosya bulunamadı.")
        return grant.path

    _NO_DETECTION_REASONS = {
        "model_returned_no_results",
        "no_instance_masks",
        "incomplete_model_instances",
        "no_allowed_class_candidates",
        "no_segmentation_mask",
    }
    _FILTERED_CANDIDATE_REASONS = {"all_candidates_rejected"}

    @classmethod
    def _user_message(
        cls,
        status: str,
        reason: Any,
        fallback_used: bool,
        manual_override_used: bool = False,
    ) -> str:
        """Compose a non-technical Turkish status message for the UI."""

        if status == "accepted":
            if manual_override_used:
                return (
                    "İşletme tarafından onaylanan branda alanı güvenli biçimde "
                    "uygulandı."
                )
            if fallback_used:
                return (
                    "Model çıktısı eksik geldi, geometrik düzeltme uygulandı. "
                    "Branda damperin üzerine yerleştirildi."
                )
            return "Branda damperin üzerine başarıyla uygulandı."
        reason_text = str(reason or "")
        if status == "rejected":
            if reason_text in cls._FILTERED_CANDIDATE_REASONS:
                return (
                    "Açık yük alanı adayı bulundu ancak konum veya şekil "
                    "güvenlik kontrollerinden geçmedi. Damperin mümkünse "
                    "tamamının göründüğü başka bir kare deneyin."
                )
            if reason_text in cls._NO_DETECTION_REASONS:
                return (
                    "Model branda uygulanacak damper yüzeyini bulamadı. Daha net "
                    "ve yüzeyin mümkün olduğunca tamamının göründüğü başka bir "
                    "kare deneyin."
                )
            return (
                "Damper algılandı ancak güvenilir bir branda yerleşimi üretilemedi. "
                "Lütfen damperin tamamının göründüğü bir görsel deneyin."
            )
        return "İşlem sırasında teknik bir sorun oluştu. Lütfen tekrar deneyin."

    @staticmethod
    def _read_report(result: ProcessResult | Any) -> dict[str, Any]:
        report_path = Path(result.report_path)
        try:
            payload = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError("Pipeline raporu okunamadı.") from exc
        if not isinstance(payload, dict):
            raise RuntimeError("Pipeline raporu JSON nesnesi değil.")
        return payload

    def infer(self, uploaded: UploadedImage) -> dict[str, Any]:
        """Persist under an opaque name, run once, and map safe artifacts."""

        opaque_name = f"web_{uuid.uuid4().hex}{uploaded.extension}"
        with tempfile.TemporaryDirectory(prefix="damper-tarp-web-") as temporary:
            source = Path(temporary) / opaque_name
            source.write_bytes(uploaded.data)
            with self._inference_lock:
                result = self.pipeline.process_file(source, input_root=temporary)
            report = self._read_report(result)

        metrics = report.get("metrics")
        if not isinstance(metrics, Mapping):
            metrics = {}
        artifacts = {
            "before": self.artifact_url(getattr(result, "before_path", None)),
            "after": self.artifact_url(getattr(result, "output_path", None)),
            "detection": self.artifact_url(getattr(result, "detection_path", None)),
            "failed_original": self.artifact_url(
                getattr(result, "failed_original_path", None)
            ),
            "failed_debug": self.artifact_url(
                getattr(result, "failed_debug_path", None)
            ),
        }
        protected_paths = {
            Path(path).resolve()
            for path in (
                getattr(result, "before_path", None),
                getattr(result, "output_path", None),
                getattr(result, "detection_path", None),
                getattr(result, "failed_original_path", None),
                getattr(result, "failed_debug_path", None),
                getattr(result, "report_path", None),
            )
            if path is not None
        }
        self._cleanup_persisted_web_files(protected_paths)
        status = str(getattr(result, "status", report.get("status", "error")))
        reason = getattr(result, "reason", report.get("reason"))
        fallback = report.get("validation_fallback")
        completion = report.get("mask_completion")
        manual_override = report.get("manual_surface_override")
        manual_override_used = bool(
            isinstance(manual_override, Mapping)
            and manual_override.get("used") is True
        )
        fallback_used = bool(
            isinstance(fallback, Mapping) and fallback.get("used") is True
        ) or bool(
            isinstance(completion, Mapping) and completion.get("applied") is True
        ) or manual_override_used
        render_report = report.get("render")
        coverage = None
        if isinstance(render_report, Mapping):
            coverage = render_report.get("mask_coverage_ratio")
        return {
            "ok": status == "accepted",
            "status": status,
            "reason": reason,
            "fallback_used": fallback_used,
            "manual_override_used": manual_override_used,
            "message": self._user_message(
                status,
                reason,
                fallback_used,
                manual_override_used,
            ),
            "filename": uploaded.display_name,
            "confidence": report.get("confidence"),
            "metrics": {
                "iou": metrics.get("iou"),
                "outside_ratio": metrics.get("outside_ratio"),
                "center_offset": metrics.get("center_offset"),
                "center_offset_px": metrics.get("center_offset_px"),
                "mask_coverage": coverage,
            },
            "render": render_report,
            "measurement": report.get("measurement"),
            "artifacts": artifacts,
        }


class TarpRequestHandler(BaseHTTPRequestHandler):
    """HTTP transport with strict routes and bounded request bodies."""

    server_version = "DamperTarpWeb/1.0"
    sys_version = ""

    def version_string(self) -> str:
        return self.server_version

    def __init__(self, *args: Any, application: WebApplication, **kwargs: Any) -> None:
        self.application = application
        super().__init__(*args, **kwargs)

    def setup(self) -> None:
        super().setup()
        self.connection.settimeout(self.application.request_timeout_seconds)

    def _common_headers(self, *, cache: bool = False) -> None:
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' blob: data:; "
            "style-src 'self'; script-src 'self'; base-uri 'none'; frame-ancestors 'none'",
        )
        self.send_header("Cache-Control", "public, max-age=3600" if cache else "no-store")

    def _send_bytes(
        self,
        status: int,
        payload: bytes,
        content_type: str,
        *,
        cache: bool = False,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self._common_headers(cache=cache)
        self.end_headers()
        self.wfile.write(payload)

    def _send_json(self, status: int, payload: Mapping[str, Any]) -> None:
        encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send_bytes(status, encoded, "application/json; charset=utf-8")

    def _send_error(self, error: WebRequestError) -> None:
        self._send_json(
            error.status,
            {"ok": False, "status": "error", "error": error.code, "message": error.message},
        )

    def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        route = urlsplit(self.path).path
        try:
            if route == "/healthz":
                self._send_json(HTTPStatus.OK, {"ok": True, "status": "ready"})
                return
            if route == "/api/config":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "max_upload_bytes": self.application.max_upload_bytes,
                        "max_image_width": self.application.max_image_width,
                        "max_image_height": self.application.max_image_height,
                        "max_image_pixels": self.application.max_image_pixels,
                        "allowed_extensions": self.application.allowed_extensions,
                        "request_timeout_seconds": self.application.request_timeout_seconds,
                    },
                )
                return
            if route == "/":
                self._serve_static("index.html")
                return
            if route.startswith("/web/"):
                self._serve_static(route.removeprefix("/web/"))
                return
            if route.startswith("/artifacts/"):
                remainder = route.removeprefix("/artifacts/")
                kind, separator, relative = remainder.partition("/")
                if not separator:
                    raise WebRequestError(
                        HTTPStatus.NOT_FOUND, "not_found", "Dosya bulunamadı."
                    )
                self._serve_artifact(kind, relative)
                return
            raise WebRequestError(HTTPStatus.NOT_FOUND, "not_found", "Sayfa bulunamadı.")
        except WebRequestError as exc:
            self._send_error(exc)

    def _serve_static(self, relative_text: str) -> None:
        relative = Path(unquote(relative_text).replace("\\", "/"))
        if relative.is_absolute() or ".." in relative.parts:
            raise WebRequestError(HTTPStatus.BAD_REQUEST, "invalid_path", "Geçersiz yol.")
        candidate = (WEB_ROOT / relative).resolve()
        try:
            candidate.relative_to(WEB_ROOT.resolve())
        except ValueError as exc:
            raise WebRequestError(HTTPStatus.BAD_REQUEST, "invalid_path", "Geçersiz yol.") from exc
        if not candidate.is_file():
            raise WebRequestError(HTTPStatus.NOT_FOUND, "not_found", "Sayfa bulunamadı.")
        content_type = mimetypes.guess_type(candidate.name)[0] or "application/octet-stream"
        if content_type.startswith("text/") or content_type == "application/javascript":
            content_type += "; charset=utf-8"
        self._send_bytes(HTTPStatus.OK, candidate.read_bytes(), content_type, cache=False)

    def _serve_artifact(self, kind: str, encoded_relative: str) -> None:
        candidate = self.application.resolve_artifact(kind, encoded_relative)
        content_type = mimetypes.guess_type(candidate.name)[0] or "application/octet-stream"
        self._send_bytes(HTTPStatus.OK, candidate.read_bytes(), content_type)

    def do_POST(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        route = urlsplit(self.path).path
        if route != "/api/infer":
            self._send_error(WebRequestError(HTTPStatus.NOT_FOUND, "not_found", "API bulunamadı."))
            return
        if not self.application.try_acquire_request():
            self.send_response(HTTPStatus.TOO_MANY_REQUESTS)
            self.send_header("Retry-After", "2")
            payload = json.dumps(
                {
                    "ok": False,
                    "status": "error",
                    "error": "server_busy",
                    "message": "Sunucu şu anda dolu. Lütfen kısa süre sonra yeniden deneyin.",
                },
                ensure_ascii=False,
            ).encode("utf-8")
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self._common_headers()
            self.end_headers()
            self.wfile.write(payload)
            return
        try:
            self._handle_infer_request()
        finally:
            self.application.release_request()

    def _handle_infer_request(self) -> None:
        try:
            length_text = self.headers.get("Content-Length")
            if length_text is None:
                raise WebRequestError(
                    HTTPStatus.LENGTH_REQUIRED, "length_required", "Content-Length gerekli."
                )
            try:
                content_length = int(length_text)
            except ValueError as exc:
                raise WebRequestError(
                    HTTPStatus.BAD_REQUEST, "invalid_length", "Geçersiz Content-Length."
                ) from exc
            maximum_request = (
                self.application.max_upload_bytes
                + self.application.multipart_overhead_bytes
            )
            if content_length < 0:
                raise WebRequestError(
                    HTTPStatus.BAD_REQUEST,
                    "invalid_length",
                    "Content-Length negatif olamaz.",
                )
            if content_length > maximum_request:
                raise WebRequestError(
                    HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                    "request_too_large",
                    "Yükleme isteği izin verilen sınırı aşıyor.",
                )
            body = self.rfile.read(content_length)
            if len(body) != content_length:
                raise WebRequestError(
                    HTTPStatus.BAD_REQUEST, "incomplete_body", "İstek gövdesi eksik."
                )
            uploaded = parse_multipart_upload(
                self.headers.get("Content-Type", ""),
                body,
                max_upload_bytes=self.application.max_upload_bytes,
                multipart_overhead_bytes=self.application.multipart_overhead_bytes,
                field_name=self.application.upload_field_name,
                max_image_width=self.application.max_image_width,
                max_image_height=self.application.max_image_height,
                max_image_pixels=self.application.max_image_pixels,
                allowed_extensions=self.application.allowed_extensions,
            )
            response = self.application.infer(uploaded)
            self._send_json(HTTPStatus.OK, response)
        except WebRequestError as exc:
            self._send_error(exc)
        except Exception as exc:  # fail closed without leaking paths/tracebacks
            self.log_error("Inference error: %s: %s", type(exc).__name__, exc)
            self._send_error(
                WebRequestError(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    "inference_error",
                    "İşlem tamamlanamadı. Sunucu günlüğünü kontrol edin.",
                )
            )

    def log_message(self, format: str, *args: Any) -> None:
        super().log_message(format, *args)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Damper branda tarayıcı arayüzü")
    parser.add_argument("--host", default=None, help="Dinlenecek IP adresi")
    parser.add_argument("--port", type=int, default=None, help="Dinlenecek TCP portu")
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "config.yaml",
        help="Proje config.yaml dosyası",
    )
    parser.add_argument(
        "--max-upload-mb",
        type=float,
        default=None,
        help="config.yaml web.max_upload_bytes değerini geçersiz kılar",
    )
    return parser


def create_server(
    application: WebApplication,
    host: str,
    port: int,
) -> ThreadingHTTPServer:
    handler = partial(TarpRequestHandler, application=application)
    return ThreadingHTTPServer((host, port), handler)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    upload_limit = None
    if args.max_upload_mb is not None:
        if args.max_upload_mb <= 0:
            raise SystemExit("--max-upload-mb pozitif olmalı")
        upload_limit = int(args.max_upload_mb * 1024 * 1024)
    config = load_config(args.config)
    web_config = config.get("web")
    if not isinstance(web_config, Mapping):
        raise SystemExit("config.yaml içinde web bölümü eksik")
    host = args.host if args.host is not None else web_config.get("host")
    port = args.port if args.port is not None else web_config.get("port")
    if not isinstance(host, str) or not host.strip():
        raise SystemExit("web.host boş olmayan bir metin olmalı")
    if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
        raise SystemExit("web.port 1 ile 65535 arasında olmalı")
    application = WebApplication(
        config,
        project_root=config["project_root"],
        max_upload_bytes=upload_limit,
    )
    server = create_server(application, host.strip(), port)
    shown_host = "127.0.0.1" if host.strip() in {"0.0.0.0", "::"} else host.strip()
    print(f"Damper branda arayüzü: http://{shown_host}:{server.server_port}/")
    print("Durdurmak için Ctrl+C")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nSunucu durduruldu.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
