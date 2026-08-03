"""Olculen en/boy degerlerini cikti gorseline cizer.

Olcu cizgileri ``measure.quad_axes`` ile hesaplanan orta cizgilerdir -- yani
sayinin alindigi cizginin tam kendisi; cizgi ile rapor edilen deger
ayrisamaz.  Cizgiler brandanin uzerine, yani duz ve kontrastli bir zemine
dusurulur; boylece kadrajin kenarina tasma ya da arka plandaki toz/golge
uzerinde okunamama sorunu olmaz.

OpenCV'nin Hershey fontlari Turkce karakter icermedigi icin gorsel uzerindeki
etiketler bilincli olarak ASCII'dir ("yaklasik olcum", "guven: yuksek").
Arayuzdeki ve JSON'daki metinler Turkce kalir.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import cv2
import numpy as np

from .measure import quad_axes

FONT = cv2.FONT_HERSHEY_SIMPLEX

DEFAULTS: dict[str, Any] = {
    "enabled": True,
    "font_scale": 1.0,
    "thickness": 2,
    "color_bgr": [255, 255, 255],
    "outline_bgr": [0, 0, 0],
    "panel": True,
    "panel_alpha": 0.55,
}

CONFIDENCE_LABELS = {"high": "yuksek", "medium": "orta", "low": "dusuk"}


class AnnotationError(ValueError):
    """Raised when the annotation configuration is malformed."""


def _colour(section: Mapping[str, Any], key: str) -> tuple[int, int, int]:
    value = section.get(key, DEFAULTS[key])
    if (
        not isinstance(value, Sequence)
        or isinstance(value, (str, bytes))
        or len(value) != 3
    ):
        raise AnnotationError(f"measurement.annotation.{key} uc kanalli BGR olmali")
    channels = []
    for channel in value:
        if isinstance(channel, bool) or not isinstance(channel, (int, float)):
            raise AnnotationError(f"measurement.annotation.{key} kanallari sayisal olmali")
        channels.append(int(np.clip(float(channel), 0, 255)))
    return channels[0], channels[1], channels[2]


def _positive(section: Mapping[str, Any], key: str, *, minimum: float) -> float:
    value = section.get(key, DEFAULTS[key])
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AnnotationError(f"measurement.annotation.{key} sayisal olmali")
    numeric = float(value)
    if not np.isfinite(numeric) or numeric < minimum:
        raise AnnotationError(f"measurement.annotation.{key} >= {minimum} olmali")
    return numeric


def _flag(section: Mapping[str, Any], key: str) -> bool:
    value = section.get(key, DEFAULTS[key])
    if not isinstance(value, bool):
        raise AnnotationError(f"measurement.annotation.{key} mantiksal olmali")
    return value


def _centimetres(value: Any) -> str:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return "?"
    numeric = float(value)
    if float(int(numeric)) == numeric:
        return f"{int(numeric)} cm"
    return f"{numeric:.1f} cm"


def _draw_text(
    image: np.ndarray,
    text: str,
    origin: tuple[int, int],
    scale: float,
    thickness: int,
    colour: tuple[int, int, int],
    outline: tuple[int, int, int],
) -> None:
    """Once kalin konturu, sonra dolguyu ciz -- her zemin uzerinde okunur."""

    cv2.putText(image, text, origin, FONT, scale, outline, thickness + 3, cv2.LINE_AA)
    cv2.putText(image, text, origin, FONT, scale, colour, thickness, cv2.LINE_AA)


def _draw_dimension_line(
    image: np.ndarray,
    start: np.ndarray,
    end: np.ndarray,
    label: str,
    *,
    scale: float,
    thickness: int,
    colour: tuple[int, int, int],
    outline: tuple[int, int, int],
    label_along: float = 0.5,
) -> None:
    """Iki uclu olcu oku + uclarda dik cizik + etiket.

    ``label_along`` etiketin cizgi uzerindeki yerini belirler (0 = baslangic,
    1 = bitis).  Iki olcu cizgisi dortgenin merkezinde kesistigi icin
    etiketlerden biri merkezden kaydirilmalidir, aksi halde ust uste binerler.
    """

    first = tuple(np.rint(start).astype(int))
    second = tuple(np.rint(end).astype(int))
    span = float(np.linalg.norm(np.asarray(end) - np.asarray(start)))
    if span < 8.0:
        return
    tip = float(min(0.04, 24.0 / span))

    for line_colour, line_thickness in ((outline, thickness + 2), (colour, thickness)):
        cv2.arrowedLine(
            image, first, second, line_colour, line_thickness, cv2.LINE_AA, tipLength=tip
        )
        cv2.arrowedLine(
            image, second, first, line_colour, line_thickness, cv2.LINE_AA, tipLength=tip
        )

    direction = (np.asarray(end, dtype=np.float64) - np.asarray(start, dtype=np.float64)) / span
    normal = np.array([-direction[1], direction[0]])
    tick = max(8.0, span * 0.02)
    for point in (np.asarray(start, dtype=np.float64), np.asarray(end, dtype=np.float64)):
        tick_a = tuple(np.rint(point - normal * tick).astype(int))
        tick_b = tuple(np.rint(point + normal * tick).astype(int))
        cv2.line(image, tick_a, tick_b, outline, thickness + 2, cv2.LINE_AA)
        cv2.line(image, tick_a, tick_b, colour, thickness, cv2.LINE_AA)

    (text_width, text_height), _ = cv2.getTextSize(label, FONT, scale, thickness)
    ratio = float(np.clip(label_along, 0.0, 1.0))
    seat = (
        np.asarray(start, dtype=np.float64) * (1.0 - ratio)
        + np.asarray(end, dtype=np.float64) * ratio
    )
    # Etiketi cizginin dik yonunde kaydir. Yatay cizgide bu "yukari" demektir;
    # dikey cizgide yana denk gelir, o yuzden isaret y degil x'e gore secilir.
    offset = normal * (text_height + 12.0)
    if abs(normal[1]) >= abs(normal[0]):
        if offset[1] > 0:
            offset = -offset
    elif offset[0] < 0:
        offset = -offset
    anchor = seat + offset
    origin_x = int(np.clip(anchor[0] - text_width / 2.0, 4, image.shape[1] - text_width - 4))
    origin_y = int(np.clip(anchor[1] + text_height / 2.0, text_height + 6, image.shape[0] - 6))
    _draw_text(image, label, (origin_x, origin_y), scale, thickness, colour, outline)


def _panel_origin(
    image_shape: Sequence[int],
    quad: np.ndarray,
    box_width: int,
    box_height: int,
    margin: int,
) -> tuple[int, int]:
    """Panel icin brandadan en uzak kosede yer sec (ustune binmesin)."""

    height, width = int(image_shape[0]), int(image_shape[1])
    centre = quad.mean(axis=0)
    candidates = {
        "top_left": (margin, margin),
        "top_right": (width - box_width - margin, margin),
        "bottom_left": (margin, height - box_height - margin),
        "bottom_right": (width - box_width - margin, height - box_height - margin),
    }
    best_key = max(
        candidates,
        key=lambda key: float(
            np.linalg.norm(
                np.array(
                    [
                        candidates[key][0] + box_width / 2.0,
                        candidates[key][1] + box_height / 2.0,
                    ]
                )
                - centre
            )
        ),
    )
    left, top = candidates[best_key]
    left = int(np.clip(left, 0, max(0, width - box_width)))
    top = int(np.clip(top, 0, max(0, height - box_height)))
    return left, top


def _draw_panel(
    image: np.ndarray,
    lines: Sequence[str],
    quad: np.ndarray,
    *,
    scale: float,
    thickness: int,
    colour: tuple[int, int, int],
    outline: tuple[int, int, int],
    alpha: float,
) -> None:
    padding = int(round(14 * scale))
    spacing = int(round(16 * scale))
    sizes = [cv2.getTextSize(line, FONT, scale, thickness)[0] for line in lines]
    text_width = max(size[0] for size in sizes)
    line_height = max(size[1] for size in sizes)
    box_width = text_width + 2 * padding
    box_height = len(lines) * line_height + (len(lines) - 1) * spacing + 2 * padding
    left, top = _panel_origin(image.shape[:2], quad, box_width, box_height, padding)

    backdrop = image.copy()
    cv2.rectangle(
        backdrop,
        (left, top),
        (left + box_width, top + box_height),
        outline,
        thickness=-1,
    )
    cv2.addWeighted(backdrop, alpha, image, 1.0 - alpha, 0.0, dst=image)
    cv2.rectangle(
        image, (left, top), (left + box_width, top + box_height), colour, max(1, thickness - 1)
    )

    cursor = top + padding + line_height
    for line in lines:
        _draw_text(image, line, (left + padding, cursor), scale, thickness, colour, outline)
        cursor += line_height + spacing


def annotate_dimensions(
    image: np.ndarray,
    polygon: np.ndarray | Sequence[Sequence[float]] | None,
    dimensions: Mapping[str, Any] | None,
    annotation_config: Mapping[str, Any] | None,
) -> np.ndarray:
    """En/boy olculerini goruntunun bir kopyasina cizip dondur.

    Olcum yapilamadiysa (fail-closed) goruntu oldugu gibi geri verilir --
    sayi uretilemeyen kareye ölcu cizgisi de cizilmez.
    """

    section = annotation_config if isinstance(annotation_config, Mapping) else {}
    if not _flag(section, "enabled"):
        return image
    if polygon is None or not isinstance(dimensions, Mapping):
        return image
    if dimensions.get("available") is not True:
        return image

    bed = dimensions.get("bed")
    tarp = dimensions.get("tarp")
    if not isinstance(bed, Mapping) or not isinstance(tarp, Mapping):
        return image

    try:
        axes = quad_axes(polygon)
    except ValueError:
        return image

    canvas = np.ascontiguousarray(image.copy())
    base_scale = _positive(section, "font_scale", minimum=0.1)
    scale = float(base_scale * max(0.45, canvas.shape[1] / 1920.0))
    thickness = int(_positive(section, "thickness", minimum=1.0))
    colour = _colour(section, "color_bgr")
    outline = _colour(section, "outline_bgr")

    length_start, length_end = axes["length_axis"]
    width_start, width_end = axes["width_axis"]
    _draw_dimension_line(
        canvas,
        length_start,
        length_end,
        f"BRANDA boy {_centimetres(tarp.get('length_cm'))}",
        scale=scale,
        thickness=thickness,
        colour=colour,
        outline=outline,
    )
    _draw_dimension_line(
        canvas,
        width_start,
        width_end,
        f"en {_centimetres(tarp.get('width_cm'))}",
        scale=scale,
        thickness=thickness,
        colour=colour,
        outline=outline,
        # Boy etiketi merkezde durdugu icin en etiketi ucta kalir.
        label_along=0.2,
    )

    if _flag(section, "panel"):
        confidence = CONFIDENCE_LABELS.get(str(dimensions.get("confidence")), "?")
        dorse = (
            f"DORSE   boy {_centimetres(bed.get('length_cm'))}"
            f"   en {_centimetres(bed.get('width_cm'))}"
        )
        depth_cm = bed.get("depth_cm")
        if isinstance(depth_cm, (int, float)) and not isinstance(depth_cm, bool):
            # Tepeden bakan goruntude derinlik gorunmez; tilde ve "tahmin"
            # etiketi bu sayinin olculmedigini acikca soyler.
            dorse += f"   derinlik ~{_centimetres(depth_cm)} (tahmin)"
        lines = [
            dorse,
            f"BRANDA  boy {_centimetres(tarp.get('length_cm'))}"
            f"   en {_centimetres(tarp.get('width_cm'))}",
            f"yaklasik olcum - guven: {confidence}",
        ]
        _draw_panel(
            canvas,
            lines,
            np.asarray(axes["quad"], dtype=np.float64),
            scale=scale * 0.8,
            thickness=max(1, thickness - 1),
            colour=colour,
            outline=outline,
            alpha=float(np.clip(_positive(section, "panel_alpha", minimum=0.0), 0.0, 1.0)),
        )
    return canvas
