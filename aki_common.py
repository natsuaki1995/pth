# aki模式 共享图像解码、色彩管理、透明合成与裁框/坐标映射模块
import io
import os
import numpy as np
from PIL import Image, ImageCms, ImageOps


_SRGB_PROFILE = ImageCms.createProfile("sRGB")
SRGB_ICC_BYTES = ImageCms.ImageCmsProfile(_SRGB_PROFILE).tobytes()


def parse_bg_color(spec: str | None = None) -> tuple[int, int, int]:
    raw = os.environ.get("AKI_BG", "white") if spec is None else spec
    s = (raw or "white").strip().lower()
    if s == "white":
        return (255, 255, 255)
    if s == "black":
        return (0, 0, 0)
    try:
        parts = [int(v.strip()) for v in s.split(",")]
        if len(parts) == 3 and all(0 <= v <= 255 for v in parts):
            return (parts[0], parts[1], parts[2])
    except ValueError:
        pass
    return (255, 255, 255)


def _normalize_high_bit_gray(im: Image.Image) -> tuple[Image.Image, bool]:
    """将 16-bit/32-bit/浮点灰度图按原始位深归一化到 8-bit L，避免 PIL.convert('RGB') 截断为 255。"""
    if im.mode in ("I;16", "I;16L", "I;16B", "I;16N"):
        arr = np.asarray(im, dtype=np.float32)
        u8 = np.rint(np.clip(arr / 65535.0, 0.0, 1.0) * 255.0).astype(np.uint8)
        return Image.fromarray(u8, mode="L"), True
    if im.mode == "I":
        arr = np.asarray(im, dtype=np.float32)
        maxv = float(arr.max()) if arr.size else 0.0
        denom = 65535.0 if maxv <= 65535.0 else maxv
        scale = 255.0 / denom if denom > 0 else 0.0
        u8 = np.rint(np.clip(arr * scale, 0.0, 255.0)).astype(np.uint8)
        return Image.fromarray(u8, mode="L"), True
    if im.mode == "F":
        arr = np.asarray(im, dtype=np.float32)
        maxv = float(arr.max()) if arr.size else 0.0
        denom = 1.0 if maxv <= 1.0 else (255.0 if maxv <= 255.0 else maxv)
        scale = 255.0 / denom if denom > 0 else 0.0
        u8 = np.rint(np.clip(arr * scale, 0.0, 255.0)).astype(np.uint8)
        return Image.fromarray(u8, mode="L"), True
    return im, False


def _to_srgb_with_icc(im: Image.Image, icc_bytes: bytes | None) -> tuple[Image.Image, bool, bool]:
    """
    将带 ICC 的图像（含 Display P3 / AdobeRGB / CMYK）统一转换到 sRGB。
    返回: (转换后的图像, icc_converted_to_srgb, cmyk_fallback)
    """
    if icc_bytes:
        try:
            src_prof = ImageCms.ImageCmsProfile(io.BytesIO(icc_bytes))
            if im.mode == "CMYK":
                rgb = ImageCms.profileToProfile(im, src_prof, _SRGB_PROFILE, outputMode="RGB")
                return rgb, True, False
            if im.mode == "RGBA":
                alpha = im.getchannel("A")
                rgb = ImageCms.profileToProfile(im.convert("RGB"), src_prof, _SRGB_PROFILE, outputMode="RGB")
                rgb.putalpha(alpha)
                return rgb, True, False
            if im.mode in ("RGB", "L"):
                rgb = ImageCms.profileToProfile(im, src_prof, _SRGB_PROFILE, outputMode="RGB")
                return rgb, True, False
        except Exception:
            # ICC 损坏或色域不兼容时回退标准转换
            pass

    if im.mode == "CMYK":
        return im.convert("RGB"), False, True
    return im, False, False


def open_image_safe(path: str, bg_spec: str | None = None) -> tuple[Image.Image, dict]:
    """
    安全解码原图：
    - EXIF 方向校正
    - 16-bit/32-bit 灰度正确归一化（防止变纯白）
    - 完整透明检测（含 RGBA/LA/PA、预乘 RGBa/La、以及 P/RGB/L 的 PNG tRNS）
    - 源 ICC 统一转换到 sRGB（含 CMYK/Display P3）
    - 按 AKI_BG 统一合成底色（主脚本与 helper 行为 100% 一致）
    """
    raw = Image.open(path)
    orig_mode = raw.mode
    source_icc = raw.info.get("icc_profile")
    trns = raw.info.get("transparency", None)

    im = ImageOps.exif_transpose(raw)
    if trns is not None and "transparency" not in im.info:
        im.info["transparency"] = trns

    im, high_bit_gray_norm = _normalize_high_bit_gray(im)
    if high_bit_gray_norm and trns is not None and isinstance(trns, int):
        # 16-bit 灰度图的 tRNS 也是 16-bit 整数值，按比例映射到 8-bit
        im.info["transparency"] = int(round(min(max(trns, 0), 65535) / 65535.0 * 255.0))

    has_alpha = (
        im.mode in ("RGBA", "LA", "PA", "RGBa", "La")
        or ("transparency" in im.info and im.info["transparency"] is not None)
    )
    premultiplied_alpha = im.mode in ("RGBa", "La")

    rgba_composited = False
    icc_converted = False
    cmyk_fallback = False
    bg_rgb = parse_bg_color(bg_spec)

    if has_alpha:
        # 预乘模式(RGBa/La)由 Pillow convert("RGBA") 解除一次预乘；直通/tRNS 直接转 RGBA
        rgba = im.convert("RGBA")
        rgba, icc_converted, cmyk_fallback = _to_srgb_with_icc(rgba, source_icc)
        bg = Image.new("RGBA", rgba.size, (*bg_rgb, 255))
        im = Image.alpha_composite(bg, rgba).convert("RGB")
        rgba_composited = True
    else:
        if im.mode not in ("RGB", "CMYK", "L"):
            im = im.convert("RGB")
        im, icc_converted, cmyk_fallback = _to_srgb_with_icc(im, source_icc)
        if im.mode != "RGB":
            im = im.convert("RGB")

    meta = {
        "orig_mode": orig_mode,
        "size": list(im.size),
        "high_bit_gray_normalized": high_bit_gray_norm,
        "has_alpha": has_alpha,
        "premultiplied_alpha": premultiplied_alpha,
        "rgba_composited": rgba_composited,
        "bg_color": list(bg_rgb),
        "source_icc_detected": bool(source_icc),
        "icc_converted_to_srgb": icc_converted,
        "cmyk_fallback": cmyk_fallback,
        "output_icc_srgb": True,
    }
    return im, meta


def resolve_crop(W0: int, H0: int, req_x: int, req_y: int, req_w: int, req_h: int) -> dict:
    """
    统一裁框解析（主脚本与 helper 共用）：
    - 校验宽高必须为正整数
    - 越界时一致夹紧到图像范围内，避免主脚本平移而 helper 补黑的不一致
    """
    if req_w <= 0 or req_h <= 0:
        raise ValueError(f"非法裁框尺寸: w={req_w}, h={req_h}（宽高必须为正整数）")

    w = min(req_w, W0)
    h = min(req_h, H0)
    x = min(max(req_x, 0), W0 - w)
    y = min(max(req_y, 0), H0 - h)
    was_clamped = (x != req_x or y != req_y or w != req_w or h != req_h)
    return {
        "requested_box": [req_x, req_y, req_w, req_h],
        "actual_box": [x, y, w, h],
        "was_clamped": was_clamped,
    }


def map_eye_box_to_work(
    eye: tuple[int, int, int, int],
    orig_box: tuple[int, int, int, int],
    scale_x: float,
    scale_y: float,
    scaled_box: tuple[int, int, int, int],
    pl: int,
    pt: int,
) -> tuple[int, int, int, int]:
    """
    将相对原始裁框 4x 坐标系的眼框精确映射到工作面（含左侧/顶部余量 pl, pt）的 4x 坐标系。
    先换算回原图绝对坐标，再乘真实分轴缩放比例并减去实际预缩裁框原点，消除舍入偏移。
    """
    ox, oy, _, _ = orig_box
    sx, sy, _, _ = scaled_box
    ex0, ey0, ex1, ey1 = eye

    abs_x0 = ox + ex0 / 4.0
    abs_y0 = oy + ey0 / 4.0
    abs_x1 = ox + ex1 / 4.0
    abs_y1 = oy + ey1 / 4.0

    wx0 = round((abs_x0 * scale_x - sx + pl) * 4.0)
    wy0 = round((abs_y0 * scale_y - sy + pt) * 4.0)
    wx1 = round((abs_x1 * scale_x - sx + pl) * 4.0)
    wy1 = round((abs_y1 * scale_y - sy + pt) * 4.0)
    return (wx0, wy0, wx1, wy1)
