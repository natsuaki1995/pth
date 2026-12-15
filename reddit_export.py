"""Select 4:4:4 JPEGs by decoded sRGB preview errors against the PNG master."""

from io import BytesIO

import cv2
import numpy as np
from PIL import Image, ImageFile

LIMIT = 499_000
MIN_Q = 90


def _size(im, length):
    return tuple(max(1, round(n * length / max(im.size))) for n in im.size)


def _preview(im, size):
    return np.asarray(im.resize(size, Image.Resampling.LANCZOS), dtype=np.float32)


def _references(master):
    for edge, weight in ((128, 0.4), (256, 0.4), (512, 0.2)):
        size = _size(master, min(edge, max(master.size)))
        rgb = _preview(master, size)
        y = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        g = cv2.magnitude(cv2.Sobel(y, -1, 1, 0), cv2.Sobel(y, -1, 0, 1))
        mask = g >= max(float(np.percentile(g, 90)), 1.0)
        yield edge, weight, size, rgb, mask


def _score(data, refs):
    score, previews = 0.0, {}
    with Image.open(BytesIO(data)) as jpeg:
        for edge, weight, size, ref, mask in refs:
            error = np.abs(_preview(jpeg, size) - ref)
            mae = float(error.mean())
            line = float(error[mask].mean()) if mask.any() else mae
            score += weight * (mae + line) / 2
            previews[str(edge)] = dict(size=list(size), mae=round(mae, 5), edge_mae=round(line, 5))
    return round(score, 6), previews


def export_reddit(im: Image.Image, icc: bytes) -> tuple[bytes, dict]:
    """Start with the upstream AREA grid, then compare nearby sizes and filters."""
    if im.mode != "RGB" or min(im.size) < 1:
        raise ValueError("期望非空 RGB sRGB 母版")
    if not icc or len(icc) >= LIMIT:
        raise ValueError("需要可装入 499000 字节的 sRGB ICC")

    edge = max(im.size)
    count = 0
    candidates = []
    refs = list(_references(im))
    src = None

    def encode(image, q):
        nonlocal count
        buf = BytesIO()
        # Progressive 4:4:4 can exceed Pillow's default output block for odd,
        # highly textured images. Reserve room for a full scan, then restore.
        old = ImageFile.MAXBLOCK
        try:
            ImageFile.MAXBLOCK = max(old, image.width * image.height * 4 + len(icc) + 65536)
            image.save(
                buf,
                "JPEG",
                quality=q,
                subsampling=0,
                optimize=True,
                progressive=True,
                icc_profile=icc,
            )
        finally:
            ImageFile.MAXBLOCK = old
        count += 1
        return buf.getvalue()

    def probe(length, method):
        nonlocal src
        size = _size(im, length)
        if length == edge:
            image, method = im, "original"
        elif method == "area":
            if src is None:
                src = np.asarray(im)
            image = Image.fromarray(cv2.resize(src, size, interpolation=cv2.INTER_AREA))
        else:
            image = im.resize(size, Image.Resampling.LANCZOS)
        data = encode(image, MIN_Q)
        if len(data) > LIMIT:
            return False

        lo, hi = MIN_Q, 100
        while lo < hi:
            q = (lo + hi + 1) // 2
            trial = encode(image, q)
            if len(trial) <= LIMIT:
                data, lo = trial, q
            else:
                hi = q - 1
        score, previews = _score(data, refs)
        meta = dict(
            size=list(size),
            quality=lo,
            bytes=len(data),
            resize=method,
            score=score,
            previews=previews,
        )
        candidates.append((data, meta))
        return True

    # First valid candidate is the legacy result. Stop if original fits.
    last_fail = None
    for base in [edge, *range((edge - 1) // 250 * 250, 249, -250)]:
        if probe(base, "area"):
            break
        last_fail = base
    else:
        raise ValueError("在 Q90 下无法满足 499000 字节上限，请检查 ICC 大小")

    if last_fail is not None:
        gap = last_fail - base
        if gap >= 32:
            probe(base + gap // 2, "area")
            probe(base + gap // 2, "lanczos")
        probe(base, "lanczos")
        if base >= 625:
            probe(base - 125, "lanczos")

    # Within 0.005 on the 8-bit scale prefer more native pixels.
    best = min(m["score"] for _, m in candidates)
    data, meta = max(
        ((b, m) for b, m in candidates if m["score"] <= best + 0.005),
        key=lambda item: (max(item[1]["size"]), -item[1]["score"]),
    )
    return data, {
        **meta,
        "subsampling": "4:4:4",
        "below_q499_floor": False,
        "encodes": count,
        "candidates": [m for _, m in candidates],
    }
