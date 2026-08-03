"""FastAPI tasima katmani.

Is mantigi burada degil: cikarim, artifact yetkilendirme ve butun guvenlik
sinirlari :mod:`src.web_core` icindeki :class:`WebApplication` tarafindan
yurutulur.  Bu dosya yalnizca HTTP'yi ona baglar.  Boylece cerceve degisse
bile yukleme sinirlari, yol gecisi korumasi ve es zamanlilik siniri ayni
yerde kalir.

Yeni uc: ``POST /api/plan`` -- kasa ve yuk olculerinden kac adet sigdigini
ve branda hizasinin asilip asilmadigini hesaplar (:mod:`src.planner`).
"""

from __future__ import annotations

from http import HTTPStatus
from pathlib import Path
from typing import Any, Literal, Mapping

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, model_validator
from starlette.concurrency import run_in_threadpool

from .planner import (
    MALZEMELER,
    Bed,
    BulkLoad,
    Load,
    PlannerError,
    plan_bulk_load,
    plan_load,
)
from .web_core import (
    WEB_ROOT,
    UploadedImage,
    WebApplication,
    WebRequestError,
    safe_display_name,
    validate_image_bytes,
)

# Eski sunucudaki basliklarin birebir aynisi. script-src/style-src 'self'
# oldugu icin arayuzde satir ici <script> ya da style="" KULLANILAMAZ.
SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Content-Security-Policy": (
        "default-src 'self'; img-src 'self' blob: data:; "
        "style-src 'self'; script-src 'self'; base-uri 'none'; frame-ancestors 'none'"
    ),
}


class BedModel(BaseModel):
    """Kasanin ic olculeri. Derinlik bilinmiyorsa None gecilebilir."""

    length_cm: float = Field(gt=0, le=5000)
    width_cm: float = Field(gt=0, le=1000)
    depth_cm: float | None = Field(default=None, gt=0, le=1000)


class LoadModel(BaseModel):
    """Ayrik birim: tek bir yuk biriminin olculeri ve istenen adet."""

    name: str | None = Field(default=None, max_length=120)
    length_cm: float = Field(gt=0, le=5000)
    width_cm: float = Field(gt=0, le=1000)
    height_cm: float = Field(gt=0, le=1000)
    quantity: int = Field(ge=1, le=100_000)
    stackable: bool = True
    # Tasima limitiyle birlikte verilirse kapasite agirlikla da sinirlanir.
    unit_weight_kg: float | None = Field(default=None, gt=0, le=100_000)


class BulkModel(BaseModel):
    """Dokme yuk: adet yok, malzeme ve tonaj/hacim var."""

    material: str | None = Field(default=None, max_length=40)
    # Malzeme secilmezse yogunluk ve sev acisi elle verilebilir.
    density_t_m3: float | None = Field(default=None, gt=0, le=10)
    repose_angle_deg: float | None = Field(default=None, ge=0, lt=90)
    tonnage_t: float | None = Field(default=None, gt=0, le=1000)
    volume_m3: float | None = Field(default=None, gt=0, le=1000)
    heaped: bool = False

    @model_validator(mode="after")
    def _dogrula(self) -> "BulkModel":
        if self.tonnage_t is None and self.volume_m3 is None:
            raise ValueError("dökme yükte tonaj ya da hacim girilmeli")
        if self.material is not None and self.material not in MALZEMELER:
            gecerli = ", ".join(sorted(MALZEMELER))
            raise ValueError(f"tanımsız malzeme; geçerli olanlar: {gecerli}")
        if self.material is None and self.density_t_m3 is None:
            raise ValueError("malzeme seçilmeli ya da yoğunluk girilmeli")
        return self


class PlanRequest(BaseModel):
    """Yuk tipi hangi hesabin calisacagini belirler.

    Musteri talebi: opsiyonlar kullanicidan alinacak ve hesaplama yontemi
    opsiyona gore degisecek.  ``yuk_tipi`` bu secimi tasir.
    """

    yuk_tipi: Literal["ayrik", "dokme"] = "ayrik"
    bed: BedModel
    load: LoadModel | None = None
    bulk: BulkModel | None = None
    # Dorse tasima kapasitesi (ton). Opsiyonel: bos birakilirsa agirlik
    # kisiti hic uygulanmaz.
    payload_limit_t: float | None = Field(default=None, gt=0, le=200)

    @model_validator(mode="after")
    def _dogrula(self) -> "PlanRequest":
        if self.yuk_tipi == "ayrik" and self.load is None:
            raise ValueError("ayrık birim için 'load' alanı gerekli")
        if self.yuk_tipi == "dokme":
            if self.bulk is None:
                raise ValueError("dökme yük için 'bulk' alanı gerekli")
            if self.bed.depth_cm is None:
                raise ValueError("dökme yük hesabı için kasa derinliği gerekli")
        return self


def _error_payload(code: str, message: str) -> dict[str, Any]:
    """Eski sunucuyla birebir ayni hata govdesi -- arayuz bunu bekliyor."""

    return {"ok": False, "status": "error", "error": code, "message": message}


def create_app(
    config: Mapping[str, Any],
    *,
    project_root: str | Path,
    max_upload_bytes: int | None = None,
) -> FastAPI:
    """Yapilandirilmis FastAPI uygulamasini kur."""

    state = WebApplication(
        config,
        project_root=project_root,
        max_upload_bytes=max_upload_bytes,
    )
    app = FastAPI(
        title="Damper Branda Simülasyonu",
        description=(
            "Damper kasası tespiti, sanal branda simülasyonu, yaklaşık en/boy "
            "ölçümü ve yük yerleştirme hesabı."
        ),
        version="6.3",
    )
    app.state.web = state

    @app.middleware("http")
    async def guvenlik_basliklari(request: Request, call_next):
        response = await call_next(request)
        for key, value in SECURITY_HEADERS.items():
            response.headers[key] = value
        # Arayuz ve artifact'lar tazeliginden emin olunacak icerik degil:
        # her istekte yeniden alinsin.
        response.headers.setdefault("Cache-Control", "no-store")
        return response

    @app.exception_handler(WebRequestError)
    async def web_request_error(_: Request, exc: WebRequestError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status,
            content=_error_payload(exc.code, exc.message),
        )

    @app.get("/healthz")
    async def healthz() -> dict[str, Any]:
        return {"ok": True, "status": "ready"}

    @app.get("/api/config")
    async def api_config() -> dict[str, Any]:
        return {
            "max_upload_bytes": state.max_upload_bytes,
            "max_image_width": state.max_image_width,
            "max_image_height": state.max_image_height,
            "max_image_pixels": state.max_image_pixels,
            "allowed_extensions": list(state.allowed_extensions),
            "request_timeout_seconds": state.request_timeout_seconds,
        }

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(WEB_ROOT / "index.html", media_type="text/html")

    @app.get("/artifacts/{token}/{name}")
    async def artifact(token: str, name: str) -> FileResponse:
        # resolve_artifact token'i dogrular, dosya adinin birebir esledigini
        # kontrol eder ve yalnizca yayimlanabilir koklerden dosya dondurur.
        path = state.resolve_artifact(token, name)
        return FileResponse(path)

    @app.post("/api/infer")
    async def infer(request: Request) -> JSONResponse:
        # Govdeyi okumadan once Content-Length ile erken reddet: sinir asan
        # yukleme sunucuya hic alinmaz.
        maximum = state.max_upload_bytes + state.multipart_overhead_bytes
        declared = request.headers.get("content-length")
        if declared is not None:
            try:
                length = int(declared)
            except ValueError:
                raise WebRequestError(
                    HTTPStatus.BAD_REQUEST, "invalid_length", "Geçersiz Content-Length."
                ) from None
            if length < 0:
                raise WebRequestError(
                    HTTPStatus.BAD_REQUEST,
                    "invalid_length",
                    "Content-Length negatif olamaz.",
                )
            if length > maximum:
                raise WebRequestError(
                    HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                    "request_too_large",
                    "Yükleme isteği izin verilen sınırı aşıyor.",
                )

        if not state.try_acquire_request():
            return JSONResponse(
                status_code=HTTPStatus.TOO_MANY_REQUESTS,
                content=_error_payload(
                    "server_busy",
                    "Sunucu şu anda dolu. Lütfen kısa süre sonra yeniden deneyin.",
                ),
                headers={"Retry-After": "2"},
            )
        try:
            form = await request.form()
            part = form.get(state.upload_field_name)
            if part is None or isinstance(part, str):
                raise WebRequestError(
                    HTTPStatus.BAD_REQUEST,
                    "missing_image",
                    f"'{state.upload_field_name}' alanı bulunamadı.",
                )
            payload = await part.read()
            media_type, extension = validate_image_bytes(
                payload,
                part.content_type or "",
                state.max_upload_bytes,
                state.max_image_width,
                state.max_image_height,
                state.max_image_pixels,
                state.allowed_extensions,
            )
            uploaded = UploadedImage(
                display_name=safe_display_name(part.filename),
                media_type=media_type,
                extension=extension,
                data=payload,
            )
            # Boru hatti bloklayicidir; olay dongusunu tikamasin diye
            # is parcacigi havuzunda calistirilir.
            response = await run_in_threadpool(state.infer, uploaded)
            return JSONResponse(status_code=HTTPStatus.OK, content=response)
        except WebRequestError as exc:
            return JSONResponse(
                status_code=exc.status,
                content=_error_payload(exc.code, exc.message),
            )
        except Exception:  # fail closed: yol/iz birakmadan don
            return JSONResponse(
                status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
                content=_error_payload(
                    "inference_error",
                    "İşlem tamamlanamadı. Sunucu günlüğünü kontrol edin.",
                ),
            )
        finally:
            state.release_request()

    @app.get("/api/materials")
    async def materials() -> dict[str, Any]:
        """Dokme yuk icin tanimli malzemeler ve varsayilan degerleri."""

        return {"malzemeler": MALZEMELER}

    @app.post("/api/plan")
    async def plan(payload: PlanRequest) -> JSONResponse:
        """Yuk tipine gore kapasite, branda hizasi asimi ve tonaj kisiti.

        ``yuk_tipi`` hangi hesabin calisacagini belirler: ``ayrik`` izgara
        istifleme, ``dokme`` hacim + dogal sev acisi.  Hesap saf matematik ve
        mikrosaniyeler surer; cikarimdaki es zamanlilik siniri uygulanmaz.
        """

        bed = Bed(
            length_cm=payload.bed.length_cm,
            width_cm=payload.bed.width_cm,
            depth_cm=payload.bed.depth_cm,
        )
        try:
            if payload.yuk_tipi == "ayrik":
                giris = payload.load
                result = plan_load(
                    bed,
                    Load(
                        length_cm=giris.length_cm,
                        width_cm=giris.width_cm,
                        height_cm=giris.height_cm,
                        quantity=giris.quantity,
                        stackable=giris.stackable,
                        name=giris.name,
                        unit_weight_kg=giris.unit_weight_kg,
                    ),
                    payload_limit_t=payload.payload_limit_t,
                )
            else:
                giris = payload.bulk
                # Malzeme secildiyse yogunluk/sev acisi tablodan gelir;
                # elle girilen deger varsa o kazanir.
                varsayilan = MALZEMELER.get(giris.material or "", {})
                yogunluk = giris.density_t_m3 or varsayilan.get("yogunluk_t_m3")
                aci = giris.repose_angle_deg
                if aci is None:
                    aci = varsayilan.get("sev_acisi_derece", 34.0)
                result = plan_bulk_load(
                    bed,
                    BulkLoad(
                        name=giris.material,
                        density_t_m3=float(yogunluk),
                        repose_angle_deg=float(aci),
                        requested_tonnage_t=giris.tonnage_t,
                        requested_volume_m3=giris.volume_m3,
                        heaped=giris.heaped,
                    ),
                    payload_limit_t=payload.payload_limit_t,
                )
        except PlannerError as exc:
            return JSONResponse(
                status_code=HTTPStatus.UNPROCESSABLE_ENTITY,
                content=_error_payload("invalid_dimensions", str(exc)),
            )
        return JSONResponse(
            status_code=HTTPStatus.OK,
            content={"ok": True, "yuk_tipi": payload.yuk_tipi, **result},
        )

    # Statik dosyalar en sona takilir ki yukaridaki rotalar golgelenmesin.
    app.mount("/web", StaticFiles(directory=WEB_ROOT), name="web")
    return app
