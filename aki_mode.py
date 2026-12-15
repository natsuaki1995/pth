"""Aki image processing and six-file export. All dependencies and weights are local."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, JpegImagePlugin

ROOT = Path(__file__).resolve().parent
# Also support "python -I aki_mode.py" from outside the checkout.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

LIMIT = 4000
VERSION = "aki-detail-1.1"
WEIGHTS = {"n0": "up4x-latest-no-denoise.pth", "n-1": "up4x-latest-conservative.pth"}
WEIGHT_SHA256 = {
    "n0": "aaf3ef78a488cce5d3842154925eb70ff8423b8298e2cd189ec66eb7f6f66fae",
    "n-1": "a8c8185def699b0883662a02df0ef2e6db3b0275170b6cc0d28089b64b273427",
}


def extent(size, limit):
    w, h = size
    return tuple(max(1, round(a * limit / max(w, h))) for a in (w, h))


def geometry(size, crop, eyes, eyes4):
    """Source coordinates use the oriented image. Right and bottom are exclusive."""
    W, H = size
    x, y, w, h = crop or (0, 0, W, H)
    if not (0 <= x < x + w <= W and 0 <= y < y + h <= H):
        raise ValueError(f"裁框超出已校正方向的原图 {size}，请核对坐标")
    boxes = [(4 * (left - x), 4 * (t - y), 4 * (r - x), 4 * (b - y)) for left, t, r, b in eyes]
    boxes.extend(tuple(e) for e in eyes4)
    if any(not (0 <= left < r <= 4 * w and 0 <= t < b <= 4 * h) for left, t, r, b in boxes):
        raise ValueError("眼框必须完全位于裁框内。--eye 用原图绝对坐标，--eye4 用裁框内 4 倍坐标")
    return (x, y, w, h), boxes


def route(size, mode="auto", model="n0"):
    length = max(size)
    final = extent(size, min(4 * length, LIMIT))
    if mode == "direct" or (mode == "auto" and model == "n0" and length >= 3000):
        return "direct", final
    return ("supersample" if 4 * length > LIMIT else "4x"), final


def segments(length, tile):
    """Balanced cores on the model's even input grid, each with a cosine overlap."""
    count = (length + tile - 1) // tile
    bounds = [0] + [2 * round(length * i / (2 * count)) for i in range(1, count)] + [length]
    for i, (start, stop) in enumerate(zip(bounds, bounds[1:])):
        fade = 16
        left, right = (fade if i else 0), (fade if i + 1 < count else 0)
        lo, hi = start - left, stop + right
        # Neighbouring ramps have identical phase and add to one.
        ramp = (0.5 - 0.5 * np.cos(np.pi * (np.arange(8 * fade) + 0.5) / (8 * fade))).astype("f")
        weights = np.ones(4 * (hi - lo), np.float32)
        if left:
            weights[: len(ramp)] = ramp
        if right:
            weights[-len(ramp) :] = 1 - ramp
        yield max(0, lo - 32), min(length, hi + 32), lo, hi, weights


def patch_tta(net, pixels, device):
    import torch

    h, w = pixels.shape[:2]
    if min(h, w) < 20:
        pixels = np.pad(
            pixels,
            ((0, max(0, 20 - h)), (0, max(0, 20 - w)), (0, 0)),
            mode="reflect" if min(h, w) > 1 else "edge",
        )
    with torch.inference_mode():
        x = (
            torch.from_numpy(np.ascontiguousarray(pixels.transpose(2, 0, 1)))
            .unsqueeze(0)
            .to(device)
        )
        acc = torch.zeros(
            (1, 3, 4 * x.shape[-2], 4 * x.shape[-1]), dtype=torch.float32, device=device
        )
        for flip in (False, True):
            inp = x.flip(-1) if flip else x
            for k in range(4):
                y = net(torch.rot90(inp, k, (-2, -1)).contiguous()).clamp_(0, 1)
                rev = torch.rot90(y, -k, (-2, -1))
                acc.add_(rev.flip(-1) if flip else rev)
                del y, rev
        return acc.mul_(0.125)[0, :, : 4 * h, : 4 * w].permute(1, 2, 0).contiguous().cpu().numpy()


def mosaic(net, src, device, tile):
    h, w = src.shape[:2]
    if max(w, h) <= tile:
        return patch_tta(net, src, device), 1
    field = np.zeros((h * 4, w * 4, 3), np.float32)
    n = 0
    total = ((h + tile - 1) // tile) * ((w + tile - 1) // tile)
    for a, b, y0, y1, wy in segments(h, tile):
        for c, d, x0, x1, wx in segments(w, tile):
            if n == 0 or (n + 1) % max(1, total // 8) == 0 or n + 1 == total:
                print(f"aki - tile {n + 1}/{total} ({d - c}x{b - a})", file=sys.stderr, flush=True)
            raw = patch_tta(net, src[a:b, c:d], device)
            piece = raw[4 * (y0 - a) : 4 * (y1 - a), 4 * (x0 - c) : 4 * (x1 - c)]
            piece *= wy[:, None, None]
            piece *= wx[None, :, None]
            field[4 * y0 : 4 * y1, 4 * x0 : 4 * x1] += piece
            n += 1
            del piece, raw
    return field, n


def infer(repo, model, src):
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("模型推理需要安装 PyTorch，纯缩放可用 --mode direct") from exc
    if not torch.cuda.is_available():
        raise RuntimeError("模型推理需要 CUDA。仅做裁切与缩放时可用 --mode direct")
    from cugan import load

    weights = repo / WEIGHTS[model]
    if hashlib.sha256(weights.read_bytes()).hexdigest() != WEIGHT_SHA256[model]:
        raise ValueError(f"权重校验失败，请核对 {weights.name}")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    net = load(str(weights))[0].to(device="cuda", dtype=torch.float32).eval()
    # CUDA under WDDM can spill into shared system memory without raising OOM.
    # Budget by the actual largest haloed patch, leaving room for other apps.
    h, w = src.shape[:2]
    avail = torch.cuda.mem_get_info()[0]
    budget = max(0, min(avail * 0.42, avail - 2 * 1024**3, 6 * 1024**3))
    sizes = [1088 if max(h, w) <= 1088 else 1024, 768, 640, 512, 384, 256, 128]

    def area(tile):
        return max(b - a for a, b, *_ in segments(h, tile)) * max(
            d - c for c, d, *_ in segments(w, tile)
        )

    tiles = [s for s in sizes if area(s) * 16 * 1024 <= budget or s == 128]
    if budget < 128 * 128 * 16 * 1024:
        raise RuntimeError("可用显存过低，本次没有降低原图尺寸，请稍后运行")
    first = tiles[0]
    print(f"aki - CUDA {avail // 2**20} MiB free - tile {first}", file=sys.stderr, flush=True)
    for tile in tiles:
        try:
            field, n = mosaic(net, src, "cuda", tile)
            info = dict(
                tile=tile,
                tiles=n,
                tile_downgraded=tile != first,
                tta=8,
                initial_free_mib=avail // 2**20,
                device=torch.cuda.get_device_name(0),
                fp32_strict=True,
            )
            del net
            torch.cuda.empty_cache()
            return field, info
        except torch.cuda.OutOfMemoryError:
            if tile == 128:
                raise
        # No partial results survive a downshift.
        gc.collect()
        torch.cuda.empty_cache()


def correct_colour(src, field):
    """Lab low-frequency correction in strips, with >4 sigma of untouched context."""
    h, w = src.shape[:2]
    # Only keep a rolling tail of *unmodified* rows between neighbouring strips.
    tail = None
    for y0 in range(0, h, 96):
        y1 = min(y0 + 96, h)
        lo, hi = max(0, y0 - 9), min(y1 + 9, h)
        patch = field[4 * lo : 4 * hi].copy()
        if tail is not None:
            patch[: len(tail)] = tail
        tail = patch[4 * (y1 - lo - 9) : 4 * (y1 - lo)].copy() if y1 < h else None
        ref = cv2.resize(src[lo:hi], (w * 4, (hi - lo) * 4), interpolation=cv2.INTER_CUBIC)
        lab = cv2.cvtColor(patch, cv2.COLOR_RGB2Lab)
        base = cv2.cvtColor(np.clip(ref, 0, 1), cv2.COLOR_RGB2Lab)
        for j, s in enumerate((3.5, 6.0, 6.0)):
            lab[:, :, j] += cv2.GaussianBlur(base[:, :, j] - lab[:, :, j], (0, 0), s)
        target = lab[(y0 - lo) * 4 : (y1 - lo) * 4]
        dst = field[y0 * 4 : y1 * 4]
        cv2.cvtColor(target, cv2.COLOR_Lab2RGB, dst=dst)
        np.clip(dst, 0, 1, out=dst)


def glints(master, src, eyes4):
    """Keep tiny, existing source catchlights at their own location and hue.
    Never paint a light where the inference lost it or the source lacks it.
    """
    changes = []
    sx, sy = master.shape[1] / src.width, master.shape[0] / src.height
    if min(sx, sy) < 1.5:
        return changes
    seen = set()
    for box in eyes4:
        x0, y0, x1, y1 = (v // 4 if i < 2 else (v + 3) // 4 for i, v in enumerate(box))
        # At most 16 source pixels per connected glint. Skip non-eye-sized
        # annotations to bound work on pathological bright textures.
        if min(x1 - x0, y1 - y0) < 5 or max(x1 - x0, y1 - y0) > 1024:
            continue
        source = np.asarray(src.crop((x0, y0, x1, y1)), dtype="f") / 255.0
        y = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(
            (y >= 235 / 255).astype("uint8"), connectivity=8
        )
        if n > 300:
            continue
        for i in range(1, n):
            left, t, w, h, area = map(int, stats[i])
            if (
                area > 16
                or max(w, h) > 6
                or min(left, t) < 2
                or left + w + 2 > y.shape[1]
                or t + h + 2 > y.shape[0]
            ):
                continue
            p = np.s_[t - 2 : t + h + 2, left - 2 : left + w + 2]
            ring = y[p][labels[p] != i]
            if not len(ring) or np.median(ring) > 155 / 255:
                continue
            inside = labels[t : t + h, left : left + w] == i
            point = np.where(inside, y[t : t + h, left : left + w], 0.0)
            dy, dx = np.unravel_index(point.argmax(), point.shape)
            colour = source[t + dy, left + dx]
            peak = float(point.max())
            key = (x0 + left, y0 + t, w, h)
            if key in seen:
                continue
            seen.add(key)
            a, b, c, d = (
                round(x0_ * scale)
                for x0_, scale in (
                    (x0 + left, sx),
                    (y0 + t, sy),
                    (x0 + left + w, sx),
                    (y0 + t + h, sy),
                )
            )
            roi = master[b:d, a:c]
            value = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
            region = cv2.resize(
                inside.astype("uint8"), (c - a, d - b), interpolation=cv2.INTER_NEAREST
            )
            value *= region
            oy, ox = np.unravel_index(value.argmax(), value.shape)
            top = float(value[oy, ox])
            if not (max(160 / 255, peak - 52 / 255) <= top < peak - 3 / 255):
                continue
            yy, xx = np.ogrid[: d - b, : c - a]
            dist = ((xx - ox) / (0.32 * sx)) ** 2 + ((yy - oy) / (0.32 * sy)) ** 2
            alpha = (
                0.90 * region * np.exp(-0.5 * dist) * np.clip((value - 0.52) / 0.20, 0, 1)
            ).astype("f")
            roi += (colour - roi) * alpha[..., None]
            changes.append(
                dict(
                    crop_xy=[x0 + left + int(dx), y0 + t + int(dy)],
                    before=round(255 * top, 2),
                    source=round(255 * peak, 2),
                    after=round(float(cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)[oy, ox] * 255), 2),
                )
            )
    return changes


def process(image, box, eyes4, mode, model, repo):
    from detail_filter import smooth_detail

    x, y, w, h = box
    task, final = route((w, h), mode, model)
    base = image.crop((x, y, x + w, y + h))
    info = dict(
        route=task,
        output_size=list(final),
        eye_boxes_4x=eyes4,
        eyes_output=[
            [round(v * final[j % 2] / (4 * (w, h)[j % 2])) for j, v in enumerate(e)] for e in eyes4
        ],
    )
    if task == "direct":
        result = base if base.size == final else base.resize(final, Image.Resampling.LANCZOS)
        info.update(model=None, eye_hits=None, filter="bypass", scale_input=list(base.size))
        return result, info
    # Never shrink a normal crop before inference. Forced restoration of very large,
    # damaged material is the only case with a working input cap.
    if max(w, h) > 3000:
        padded = base.resize(extent((w, h), 3000), Image.Resampling.LANCZOS)
        pl = pt = 0
        sw, sh = padded.size
    else:
        pl, pt = min(16, x), min(16, y)
        padded = image.crop(
            (x - pl, y - pt, min(image.width, x + w + 16), min(image.height, y + h + 16))
        )
        sw, sh = w, h
    mapped = [
        tuple(round(v * (sw / w, sh / h)[j % 2]) + 4 * (pl, pt)[j % 2] for j, v in enumerate(e))
        for e in eyes4
    ]
    if any(a >= c or b >= d for a, b, c, d in mapped):
        raise ValueError("眼框缩放后不足一像素，请复核原图中的框选范围")
    src = np.asarray(padded, dtype="f") / 255.0
    field, stats = infer(repo, model, src)
    print("aki - Lab + detail", file=sys.stderr, flush=True)
    correct_colour(src, field)
    del src
    smooth, diag = smooth_detail(field, mapped, conservative=(model == "n-1"))
    del field
    crop = smooth[4 * pt : 4 * (pt + sh), 4 * pl : 4 * (pl + sw)]
    if final != (sw * 4, sh * 4):
        crop = cv2.resize(crop, final, interpolation=cv2.INTER_AREA)
    del smooth
    # Ease back to the actual drawing as the required enlargement approaches 1x.
    blend = 0.0
    length = max(w, h)
    if mode == "auto" and model == "n0":
        if length <= 2500:
            blend = 0.25 * (length / 2500) ** 2
        else:
            t = (length - 2500) / 500
            blend = 0.25 + 0.75 * t * t * (3 - 2 * t)
        reference = np.asarray(base.resize(final, Image.Resampling.LANCZOS), dtype="f") / 255.0
        cv2.addWeighted(crop, 1.0 - blend, reference, blend, 0, dst=crop)
        del reference
    info["source_glints"] = glints(crop, base, eyes4) if model == "n0" and eyes4 else []
    info.update(
        stats,
        model=model,
        scale_input=[sw, sh],
        raw_4x_size=[sw * 4, sh * 4],
        original_mix=round(blend, 5),
        filter=diag,
        eye_hits=diag.get("eye_hits"),
    )
    np.clip(crop, 0, 1, out=crop)
    buf = np.rint(crop * 255).astype("uint8")
    return Image.fromarray(buf), info


# Platform limits are decimal byte caps, including the ICC profile.
PLATFORM_LIMITS = {"jpg1mb": 1_000_000, "jpg2mb": 2_000_000, "jpg5mb": 5_000_000}


def encode_jpeg(image, icc, quality):
    from io import BytesIO

    from PIL import ImageFile

    saved = ImageFile.MAXBLOCK
    try:
        ImageFile.MAXBLOCK = max(saved, image.width * image.height * 4 + len(icc) + 65536)
        buf = BytesIO()
        image.save(
            buf,
            "JPEG",
            icc_profile=icc,
            quality=quality,
            subsampling=0,
            progressive=True,
            optimize=True,
        )
        return buf.getvalue()
    finally:
        ImageFile.MAXBLOCK = saved


def platform_jpegs(master, icc, full):
    """Use the master independently for each size. Prioritise resolution at Q90+."""
    min_q = 90
    long_edge = max(master.size)
    # Reuse encodings between tiers. Resizing always starts from lossless RGB.
    full_encodes = {100: full}
    floor_size = 0
    floor_jpg = None
    for key, limit in sorted(PLATFORM_LIMITS.items(), key=lambda item: item[1]):
        if len(full) <= limit:
            data, quality, dims = full, 100, master.size
        else:
            if min_q not in full_encodes:
                full_encodes[min_q] = encode_jpeg(master, icc, min_q)
            if len(full_encodes[min_q]) <= limit:
                selected, encodes = master, full_encodes
            else:
                # Full dimensions fail at the quality floor. Search down to
                # an 8 px interval. Keep the last actual fit, even if the
                # encoder's byte count is not perfectly monotonic.
                lo, hi = floor_size, long_edge
                while hi - lo > 8 or not lo:
                    if hi - lo <= 1:
                        raise ValueError(f"Cannot fit JPEG within {limit} bytes")
                    middle = (hi + lo) // 2
                    resized = master.resize(extent(master.size, middle), Image.Resampling.LANCZOS)
                    trial = encode_jpeg(resized, icc, min_q)
                    if len(trial) <= limit:
                        lo, floor_jpg = middle, trial
                    else:
                        hi = middle
                floor_size = lo
                selected = master.resize(extent(master.size, lo), Image.Resampling.LANCZOS)
                encodes = {min_q: floor_jpg}
            quality, high = min_q, 100
            while quality < high:
                q = (quality + high + 1) // 2
                if q not in encodes:
                    encodes[q] = encode_jpeg(selected, icc, q)
                if len(encodes[q]) <= limit:
                    quality = q
                else:
                    high = q - 1
            data, dims = encodes[quality], selected.size
        yield (
            key,
            data,
            {
                "size": list(dims),
                "bytes": len(data),
                "limit_bytes": limit,
                "quality": quality,
                "subsampling": "4:4:4",
                "reused_q100": data is full,
                "resize": "original" if dims == master.size else "lanczos",
            },
        )


def publish(image, out, report, icc):
    from reddit_export import export_reddit

    names = {
        "png": "aki.png",
        "jpg100": "aki.jpg",
        "jpg499": "aki_499kb.jpg",
        "jpg1mb": "aki_1mb.jpg",
        "jpg2mb": "aki_2mb.jpg",
        "jpg5mb": "aki_5mb.jpg",
    }
    report["files"] = {k: str(out / name) for k, name in names.items()}
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"请使用新的输出目录，已保留已有文件 {out}")
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".aki-") as tmp:
        stage = Path(tmp)
        image.save(stage / names["png"], "PNG", icc_profile=icc)
        full = encode_jpeg(image, icc, 100)
        (stage / names["jpg100"]).write_bytes(full)
        reddit, report["jpg499"] = export_reddit(image, icc)
        (stage / names["jpg499"]).write_bytes(reddit)
        for key, data, info in platform_jpegs(image, icc, full):
            (stage / names[key]).write_bytes(data)
            report[key] = info
        caps = {"jpg499": 499_000, **PLATFORM_LIMITS}
        for key, name in names.items():
            path = stage / name
            expected = image.size
            if key in caps:
                info = report[key]
                expected = tuple(info["size"])
                if not (
                    0 < path.stat().st_size == info["bytes"] <= caps[key]
                    and 90 <= info["quality"] <= 100
                    and max(expected) <= max(image.size)
                    and expected == extent(image.size, max(expected))
                ):
                    raise ValueError(f"{name} 文件大小、质量或比例复核失败")
            with Image.open(path) as f:
                f.load()
                if f.size != expected or f.info.get("icc_profile") != icc:
                    raise ValueError(f"{name} 输出尺寸或 ICC 复核失败")
                if key != "png" and JpegImagePlugin.get_sampling(f) != 0:
                    raise ValueError(f"{name} JPEG 非 4:4:4")
        (stage / "report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        stage.rename(out)


def legacy_cli(argv):
    """Keep the prefix-based interface, including its 4x eye coordinates, intact."""
    # Only interpret the documented classic forms as legacy. New named options
    # must never fall through to a prefix writer on a malformed invocation.
    if any(
        arg.split("=", 1)[0] in {"--crop", "--mode", "--eye", "--eye4", "--desktop", "--help", "-h"}
        for arg in argv
    ):
        return False
    if "--full" in argv:
        return True
    positional = []
    it = iter(argv)
    for arg in it:
        if arg in ("--model", "--eye-debug"):
            next(it, None)
        else:
            positional.append(arg)
    if len(positional) < 6:
        return False
    try:
        tuple(map(int, positional[1:5]))
    except ValueError:
        return False
    return True


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if legacy_cli(sys.argv[1:]):
        from aki_legacy import main as classic

        return classic()

    ap = argparse.ArgumentParser(
        description="aki 精修 · 自动选择 4×、超采样或原画缩放，长边最多 4000 像素",
        epilog="旧版 --full 或位置式裁框命令进入兼容模式，详见 README。",
        allow_abbrev=False,
    )
    ap.add_argument("source", type=Path, help="原图文件")
    ap.add_argument("out", type=Path, help="新的输出目录，保存六份成品与 report.json")
    ap.add_argument(
        "--crop",
        nargs=4,
        type=int,
        metavar=("X", "Y", "W", "H"),
        help="原图左上角和裁框宽高，省略则处理整图",
    )
    eyes_group = ap.add_mutually_exclusive_group()
    eyes_group.add_argument(
        "--eye",
        nargs=4,
        type=int,
        action="append",
        default=[],
        metavar=("X0", "Y0", "X1", "Y1"),
        help="原图绝对坐标，可重复",
    )
    eyes_group.add_argument(
        "--eye4",
        nargs=4,
        type=int,
        action="append",
        default=[],
        metavar=("X0", "Y0", "X1", "Y1"),
        help="裁框内的 4 倍坐标，可重复",
    )
    ap.add_argument(
        "--mode",
        choices=("auto", "direct", "restore"),
        default="auto",
        help="自动选择（默认）、仅裁切缩放或强制模型修复",
    )
    ap.add_argument(
        "--model", choices=tuple(WEIGHTS), default="n0", help="n0 保留细节，n-1 保守降噪"
    )
    ap.add_argument(
        "--desktop", action="store_true", help="校验成功后另存六份图片到桌面，重名时整组编号"
    )
    a = ap.parse_args()
    if a.mode == "direct" and a.model == "n-1":
        ap.error("direct 与 n-1 不能同时使用")
    path = a.source.resolve(strict=True)
    out = a.out.absolute()
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"已保留已有目录或文件 {out}")
    if a.desktop:
        from aki_desktop import deliver, desktop_directory

        desktop = desktop_directory()

    from aki_common import SRGB_ICC_BYTES, open_image_safe

    start = time.monotonic()
    cv2.setNumThreads(4)
    src, meta = open_image_safe(str(path))
    box, eyes = geometry(src.size, a.crop, a.eye, a.eye4)
    image, report = process(src, box, eyes, a.mode, a.model, ROOT)
    report.update(
        source=str(path),
        orig_size=list(src.size),
        actual_box=list(box),
        input_meta=meta,
        version=VERSION,
        process_seconds=round(time.monotonic() - start, 3),
    )
    print("aki - encoding + validation", file=sys.stderr, flush=True)
    publish(image, out, report, SRGB_ICC_BYTES)
    if a.desktop:
        report["desktop_files"] = deliver(report["files"], desktop)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
