"""Edge-aware smoothing for float32, sRGB-encoded RGB after color correction.

All decisions are local. No unsharp mask or extrapolation. Only the input
and returned color arrays are full size. Explicit eye boxes have right/bottom
exclusive coordinates, relative to the supplied raster, not the source image.
"""

import cv2
import numpy as np

# A strip at width 10000 uses 128 rows plus its halo. Largest support:
# Sobel radius 1 + structure tensor radius 3 + dilation 1 + feather radius 2.
_ROWS = 128
_HALO = 10
_BORDER = cv2.BORDER_REFLECT_101
_K3 = np.ones((3, 3), np.uint8)


def _ramp(a, lo, hi):
    t = np.clip((a - lo) / (hi - lo), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _blur(a, size, sigma):
    return cv2.GaussianBlur(a, (size, size), sigma, borderType=_BORDER)


def _luma(rgb):
    return 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]


def _bright_clusters(roi):
    # Diagnostic only. Bound label memory for unusually large boxes.
    stride = max(1, (max(roi.shape[:2]) + 1023) // 1024)
    if not roi.size:
        return 0, stride
    y = _luma(roi[::stride, ::stride])
    low = cv2.erode(y, np.ones((13, 13), np.uint8))
    seeds = (y >= 235.0 / 255) & ((y - low) >= 25.0 / 255)
    count, _ = cv2.connectedComponents(seeds.astype(np.uint8), connectivity=8)
    return int(count - 1), stride


def _weight(rgb, blurred, conservative):
    y = _luma(rgb)
    gx = cv2.Sobel(y, cv2.CV_32F, 1, 0, scale=0.125, borderType=_BORDER)
    gy = cv2.Sobel(y, cv2.CV_32F, 0, 1, scale=0.125, borderType=_BORDER)
    xx = _blur(gx * gx, 7, 1.35)
    xy = _blur(gx * gy, 7, 1.35)
    yy = _blur(gy * gy, 7, 1.35)
    energy = xx + yy
    # Parallel gradients have strong coherence even across a one-pixel
    # dark strand (opposite slopes on its two sides cancel in a mean).
    coherence = cv2.magnitude(xx - yy, 2 * xy) / (energy + 1.0e-9)
    lines = _ramp(coherence, 0.28, 0.8) * _ramp(energy, (0.15 / 255) ** 2, (1.3 / 255) ** 2)
    del xx, xy, yy, gx, gy, coherence, energy

    # Protect chromatic edges even if the luminance difference is small.
    span = np.zeros_like(y)
    for c in range(3):
        p = np.ascontiguousarray(rgb[..., c])
        diff = cv2.dilate(p, _K3) - cv2.erode(p, _K3)
        np.maximum(span, diff, out=span)
    edge = _ramp(span, 26 / 255, 74 / 255)
    glint = _ramp(y, 212 / 255, 244 / 255) * _ramp(y - cv2.erode(y, _K3), 16 / 255, 44 / 255)
    feature = np.maximum(lines, np.maximum(edge, glint))
    feature = _blur(cv2.dilate(feature, _K3), 5, 0.75)

    # Texture raises the amount of smoothing only where edges lack structure.
    residual = _blur(np.abs(y - _luma(blurred)), 7, 1.35)
    noise = _ramp(residual, 0.55 / 255, 3.0 / 255)
    floor, ceiling = (0.20, 0.90) if conservative else (0.10, 0.76)
    base = (floor + (ceiling - floor) * noise) * (1.0 - 0.98 * feature)
    # CUGAN's strong step edges already have a steep transition. Suppressing
    # smoothing there as well makes contours harsher. Spare isolated thin
    # ridges whose left AND right neighbours are lighter, in four directions.
    local = cv2.dilate(y, _K3) - cv2.erode(y, _K3)
    gate = _ramp(local, 9 / 255 if conservative else 12 / 255, 43 / 255)
    hard = _blur(cv2.dilate(gate, _K3), 5, 0.75)
    p = cv2.copyMakeBorder(y, 1, 1, 1, 1, _BORDER)
    ridge = np.zeros_like(y)
    for left, right in [
        (p[1:-1, :-2], p[1:-1, 2:]),
        (p[:-2, 1:-1], p[2:, 1:-1]),
        (p[:-2, :-2], p[2:, 2:]),
        (p[2:, :-2], p[:-2, 2:]),
    ]:
        np.maximum(ridge, np.minimum(left, right) - y, out=ridge)
    fine = _ramp(ridge, 6 / 255, 20 / 255) * lines
    spare = cv2.dilate(fine * _ramp(ridge / (local + 1.0e-6), 0.86, 0.99), _K3)
    return base + (1.0 - base) * hard * (1.0 - spare)


def _protect_eyes(weight, start, boxes):
    # Take the strongest protection where boxes overlap. This also makes
    # repeated boxes and box order immaterial.
    for x0, y0, x1, y1 in boxes:
        if x0 >= x1 or y0 >= y1:
            continue
        radius = max(4, min(18, round(0.04 * (x1 - x0))))
        a, b = max(0, x0 - radius), min(weight.shape[1], x1 + radius)
        c, d = max(start, y0 - radius), min(start + len(weight), y1 + radius)
        if c >= d:
            continue
        xs = np.arange(a, b, dtype=np.float32)
        ys = np.arange(c, d, dtype=np.float32)
        dx = np.maximum(0, np.maximum(x0 - xs, xs - (x1 - 1)))
        dy = np.maximum(0, np.maximum(y0 - ys, ys - (y1 - 1)))
        dist = np.sqrt(dx[None, :] ** 2 + dy[:, None] ** 2)
        cap = 0.015 + 0.985 * _ramp(dist, 0.0, radius)
        part = weight[c - start : d - start, a:b]
        np.minimum(part, cap, out=part)


def smooth_detail(rgb, eyes, *, conservative=False):
    """Return a fresh float32 image and JSON-safe diagnostics.

    eye_hits counts bright, locally contrasting clusters. These are not
    semantic eye detections. The entire eye box is protected even at zero.
    """
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.float32 or not rgb.size:
        raise ValueError("Expected nonempty float32 H x W x 3 RGB")
    h, w = rgb.shape[:2]
    boxes, hits, steps = [], [], []
    for box in () if eyes is None else eyes:
        x0, y0, x1, y1 = (int(v) for v in box)
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = max(0, min(w, x1)), max(0, min(h, y1))
        boxes.append((x0, y0, x1, y1))
        hit, stride = _bright_clusters(rgb[y0:y1, x0:x1])
        hits.append(hit)
        steps.append(stride)

    out = np.empty(rgb.shape, dtype=np.float32)
    total = 0.0
    for start in range(0, h, _ROWS):
        end = min(start + _ROWS, h)
        top = max(0, start - _HALO)
        patch = np.ascontiguousarray(rgb[top : min(end + _HALO, h)])
        take = slice(start - top, end - top)
        blur = _blur(patch, 5, 0.65)
        weight = _weight(patch, blur, conservative)[take]
        _protect_eyes(weight, start, boxes)
        np.clip(weight, 0, 1, out=weight)
        total += float(weight.sum(dtype=np.float64))
        part = out[start:end]
        np.subtract(blur[take], patch[take], out=part)
        part *= weight[..., None]
        part += patch[take]
        np.clip(part, 0.0, 1.0, out=part)

    return out, {
        "filter": "detail_v1",
        "conservative": bool(conservative),
        "mean_blur_weight": round(total / (h * w), 6),
        "eye_hits": hits,
        "eye_hit_metric": "bright_local_contrast_components",
        "eye_hit_stride": steps,
        "eye_max_blur_weight": 0.015,
        "eye_boxes_protected": sum(1 for a, b, c, d in boxes if a < c and b < d),
        "detail_protection": "structure tensor, RGB edges, glints, whole eye boxes",
    }
