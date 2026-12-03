"""Draw the rule zone/line + event bbox + label + time on the engine snapshot (Pillow)."""
from __future__ import annotations

import io
from datetime import datetime
from functools import lru_cache

from PIL import Image, ImageDraw, ImageFont

from .rules.base import Event

RED = (239, 68, 68)
ZONE = (245, 158, 11)
WHITE = (255, 255, 255)

_FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/arial.ttf",
)


@lru_cache(maxsize=8)
def font(size: int) -> ImageFont.ImageFont:
    for path in _FONT_CANDIDATES:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def _label(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, color, size: int, img_w: int) -> None:
    f = font(size)
    l, t, r, b = draw.textbbox((0, 0), text, font=f)
    tw, th = r - l, b - t
    x, y = xy
    x = max(0, min(x, img_w - tw - 8))
    y = y - th - 8 if y - th - 8 >= 0 else y + 2  # above the box, or inside when it touches the top edge
    draw.rectangle([x, y, x + tw + 8, y + th + 6], fill=color)
    draw.text((x + 4 - l, y + 3 - t), text, font=f, fill=WHITE)


def annotate(jpeg: bytes, event: Event, quality: int = 85) -> bytes:
    img = Image.open(io.BytesIO(jpeg)).convert("RGB")
    w, h = img.size
    lw = max(2, w // 400)
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    if event.polygon:
        pts = [(int(x * w), int(y * h)) for x, y in event.polygon]
        od.polygon(pts, fill=RED + (46,))
    img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
    d = ImageDraw.Draw(img)
    if event.polygon:
        pts = [(int(x * w), int(y * h)) for x, y in event.polygon]
        d.line(pts + [pts[0]], fill=RED, width=lw)
    if event.line:
        (ax, ay), (bx, by) = event.line
        a, b = (int(ax * w), int(ay * h)), (int(bx * w), int(by * h))
        d.line([a, b], fill=RED, width=lw + 1)
        r = lw * 3
        for (px, py), name in ((a, "A"), (b, "B")):
            d.ellipse([px - r, py - r, px + r, py + r], fill=RED, outline=WHITE)
            d.text((px + r + 2, py - r - 2), name, font=font(max(14, h // 40)), fill=WHITE)
    if event.bbox:
        bx = event.bbox
        p1 = (int(bx["x"] * w), int(bx["y"] * h))
        p2 = (int((bx["x"] + bx["w"]) * w), int((bx["y"] + bx["h"]) * h))
        d.rectangle([p1, p2], outline=RED, width=lw + 1)
        text = event.label or (f"{event.cls} {event.track}" if event.cls else event.title)
        if event.conf:
            text = f"{text} {event.conf:.2f}"
        _label(d, p1, text, RED, max(14, h // 32), w)
    if event.plate_box:
        pb = event.plate_box
        d.rectangle([(int(pb["x"] * w), int(pb["y"] * h)), (int((pb["x"] + pb["w"]) * w), int((pb["y"] + pb["h"]) * h))],
                    outline=ZONE, width=max(2, lw))
    stamp = datetime.fromtimestamp(event.ts / 1000.0).strftime("%Y-%m-%d %H:%M:%S")
    f = font(max(14, h // 36))
    caption = f"{stamp}  {event.title}"
    d.text((10, h - 12 - f.size if hasattr(f, "size") else h - 30), caption, font=f, fill=WHITE,
           stroke_width=2, stroke_fill=(0, 0, 0))
    if event.image_max_w and img.width > event.image_max_w:  # drawn at full size, stored smaller
        s = event.image_max_w / img.width
        img = img.resize((event.image_max_w, max(1, int(img.height * s))), Image.BILINEAR)
        quality = min(quality, 80)
    out = io.BytesIO()
    img.save(out, "JPEG", quality=quality)
    return out.getvalue()


def head_crop(jpeg: bytes, bbox: dict[str, float], quality: int = 88, max_side: int = 256) -> bytes | None:
    """Upper part of a person box (head + shoulders) from the raw snapshot, for face events ("face_crop")."""
    img = Image.open(io.BytesIO(jpeg)).convert("RGB")
    w, h = img.size
    bx, by, bw, bh = (float(bbox.get(k, 0.0)) for k in ("x", "y", "w", "h"))
    if bw <= 0 or bh <= 0:
        return None
    ch = min(bh, max(bh * 0.4, bw * 1.1))  # head region: top 40 % of the box (at least ~square)
    x0, x1 = max(0.0, bx - bw * 0.1), min(1.0, bx + bw * 1.1)
    y0, y1 = max(0.0, by - bh * 0.03), min(1.0, by + ch)
    box = (int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h))
    if box[2] - box[0] < 8 or box[3] - box[1] < 8:
        return None
    crop = img.crop(box)
    crop.thumbnail((max_side, max_side))
    out = io.BytesIO()
    crop.save(out, "JPEG", quality=quality)
    return out.getvalue()


def plate_crop(jpeg: bytes, plate: dict[str, float], quality: int = 90, min_w: int = 320) -> bytes | None:
    """The plate with a margin (the box can be a few pixels off after realignment), enlarged to at least min_w px
    wide, for plate events ("plate_crop")."""
    img = Image.open(io.BytesIO(jpeg)).convert("RGB")
    w, h = img.size
    px, py, pw, ph = (float(plate.get(k, 0.0)) for k in ("x", "y", "w", "h"))
    if pw <= 0 or ph <= 0:
        return None
    mx, my = pw * 1.0, ph * 1.6
    box = (int(max(0.0, px - mx) * w), int(max(0.0, py - my) * h),
           int(min(1.0, px + pw + mx) * w), int(min(1.0, py + ph + my) * h))
    if box[2] - box[0] < 8 or box[3] - box[1] < 8:
        return None
    crop = img.crop(box)
    if crop.width < min_w:
        s = min_w / crop.width
        crop = crop.resize((min_w, max(1, int(crop.height * s))), Image.LANCZOS)
    out = io.BytesIO()
    crop.save(out, "JPEG", quality=quality)
    return out.getvalue()


def object_crop(jpeg: bytes, bbox: dict[str, float], label: str | None = None, quality: int = 88,
                max_side: int = 480) -> bytes | None:
    """The event's person / object (box padded 15 % / 8 %), at most max_side px, with its label: the whole event
    image when events.image = person_crop."""
    img = Image.open(io.BytesIO(jpeg)).convert("RGB")
    w, h = img.size
    bx, by, bw, bh = (float(bbox.get(k, 0.0)) for k in ("x", "y", "w", "h"))
    if bw <= 0 or bh <= 0:
        return None
    box = (int(max(0.0, bx - bw * 0.15) * w), int(max(0.0, by - bh * 0.08) * h),
           int(min(1.0, bx + bw * 1.15) * w), int(min(1.0, by + bh * 1.08) * h))
    if box[2] - box[0] < 8 or box[3] - box[1] < 8:
        return None
    crop = img.crop(box)
    crop.thumbnail((max_side, max_side))
    if label:
        d = ImageDraw.Draw(crop)
        f = font(max(12, crop.height // 22))
        d.text((4, 4), label, font=f, fill=WHITE, stroke_width=2, stroke_fill=(0, 0, 0))
    out = io.BytesIO()
    crop.save(out, "JPEG", quality=quality)
    return out.getvalue()

