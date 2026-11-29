# aki模式 本地辅助工具：
#   1) grid         : 给原图叠加高对比度坐标网格，用于精准定裁框 (x y w h)
#   2) crop-preview : 按裁框切出预览图并叠加 4x 输出坐标系网格，用于精准定位眼框 (x0,y0,x1,y1)
#   3) compare      : 生成 1:1 局部对比图（双三次基准 vs aki 母版 PNG [vs 499KB JPG]），供自检发丝/蕾丝/眼睑/眼高光
import sys
import os
import json
import numpy as np
import cv2
from PIL import Image, ImageDraw

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from aki_common import open_image_safe, resolve_crop


def draw_grid(im: Image.Image, step: int, label_scale: float = 1.0, max_preview: int = 1400) -> Image.Image:
    W, H = im.size
    ratio = min(1.0, max_preview / max(W, H))
    pw, ph = max(1, round(W * ratio)), max(1, round(H * ratio))
    vis = im.resize((pw, ph), Image.Resampling.LANCZOS).convert("RGB")
    draw = ImageDraw.Draw(vis)

    for x in range(0, W + 1, step):
        px = min(pw - 1, round(x * ratio))
        color = (0, 220, 255) if (x % (step * 2) == 0) else (255, 200, 0)
        draw.line([(px, 0), (px, ph)], fill=color, width=1)
        lbl = str(round(x * label_scale))
        draw.rectangle([px + 2, 2, px + 2 + len(lbl) * 7 + 4, 16], fill=(0, 0, 0))
        draw.text((px + 4, 3), lbl, fill=(255, 255, 255))

    for y in range(0, H + 1, step):
        py = min(ph - 1, round(y * ratio))
        color = (0, 220, 255) if (y % (step * 2) == 0) else (255, 200, 0)
        draw.line([(0, py), (pw, py)], fill=color, width=1)
        lbl = str(round(y * label_scale))
        draw.rectangle([2, py + 2, 2 + len(lbl) * 7 + 4, py + 16], fill=(0, 0, 0))
        draw.text((4, py + 3), lbl, fill=(255, 255, 255))

    return vis


def cmd_grid(src: str, out_path: str):
    O, meta = open_image_safe(src)
    W, H = O.size
    step = max(50, round(max(W, H) / 12 / 50) * 50)
    vis = draw_grid(O, step=step, label_scale=1.0)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    vis.save(out_path)
    meta["grid_step"] = step
    meta["preview"] = os.path.abspath(out_path)
    print(json.dumps(meta, ensure_ascii=False))


def cmd_crop_preview(src: str, x: int, y: int, w: int, h: int, out_path: str):
    O, meta = open_image_safe(src)
    W0, H0 = O.size
    crop_info = resolve_crop(W0, H0, x, y, w, h)
    ax, ay, aw, ah = crop_info["actual_box"]
    if crop_info["was_clamped"]:
        print(
            f"[warn] crop-preview 裁框已夹紧: requested={crop_info['requested_box']} -> actual={crop_info['actual_box']}",
            file=sys.stderr,
        )
    crop = O.crop((ax, ay, ax + aw, ay + ah))
    # 标注原裁框的 4 倍输出坐标系（与 aki_mode 眼框传参规范完全一致；若发生预缩/超采样，aki_mode 会自动精确换算）
    step_orig = max(25, round(max(aw, ah) / 10 / 25) * 25)
    vis = draw_grid(crop, step=step_orig, label_scale=4.0, max_preview=1200)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    vis.save(out_path)
    print(json.dumps({
        "orig_size": meta["size"],
        "requested_box": crop_info["requested_box"],
        "crop_box": [ax, ay, aw, ah],
        "was_clamped": crop_info["was_clamped"],
        "bg_color": meta["bg_color"],
        "out4x_coord_space": [aw * 4, ah * 4],
        "grid_step_4x": step_orig * 4,
        "preview": os.path.abspath(out_path),
    }, ensure_ascii=False))


def cmd_compare(src: str, x: int, y: int, w: int, h: int, out_png: str, cmp_path: str, extra_args: list[str]):
    eye_args = []
    custom_rois = []
    jpg499_path = None
    i = 0
    while i < len(extra_args):
        tok = extra_args[i]
        if tok == "--roi" and i + 1 < len(extra_args):
            spec = extra_args[i + 1]
            if ":" in spec:
                title, coords = spec.split(":", 1)
            else:
                title, coords = f"ROI {len(custom_rois) + 1}", spec
            custom_rois.append((title, tuple(map(int, coords.split(",")))))
            i += 2
        elif tok == "--jpg499" and i + 1 < len(extra_args):
            jpg499_path = extra_args[i + 1]
            i += 2
        else:
            eye_args.append(tok)
            i += 1

    # 自动探测同前缀的 _499kb.jpg 纳入对比
    if jpg499_path is None:
        base, _ = os.path.splitext(out_png)
        cand_499 = base + "_499kb.jpg"
        if os.path.isfile(cand_499):
            jpg499_path = cand_499

    O, _ = open_image_safe(src)
    W0, H0 = O.size
    crop_info = resolve_crop(W0, H0, x, y, w, h)
    ax, ay, aw, ah = crop_info["actual_box"]
    if crop_info["was_clamped"]:
        print(
            f"[warn] compare 裁框已夹紧: requested={crop_info['requested_box']} -> actual={crop_info['actual_box']}",
            file=sys.stderr,
        )

    aki, _ = open_image_safe(out_png)
    AW, AH = aki.size
    bic = Image.fromarray(
        cv2.resize(np.asarray(O.crop((ax, ay, ax + aw, ay + ah))), (AW, AH), interpolation=cv2.INTER_CUBIC)
    )

    jpg499_im = None
    jpg499_native_size = None
    if jpg499_path and os.path.isfile(jpg499_path):
        j_im, _ = open_image_safe(jpg499_path)
        jpg499_native_size = list(j_im.size)
        if j_im.size == (AW, AH):
            jpg499_im = j_im
        else:
            # 用最近邻放大对齐到母版像素网格，便于肉眼直观看清 499KB 的真实分辨率与压缩伪影
            jpg499_im = j_im.resize((AW, AH), Image.Resampling.NEAREST)

    # 按成品实际尺寸相对原裁框 4x 坐标系的精确比例映射，不再从当前环境变量反推
    sx_4x = AW / (4.0 * aw)
    sy_4x = AH / (4.0 * ah)
    eff_scale_x = AW / aw
    eff_scale_y = AH / ah
    scale_label = f"{eff_scale_x:.2f}x" if abs(eff_scale_x - eff_scale_y) < 0.01 else f"{eff_scale_x:.2f}x/{eff_scale_y:.2f}x"

    rois = []
    patch = min(384, AW // 2, AH // 2)
    if custom_rois:
        for title, (rx0_4x, ry0_4x, rx1_4x, ry1_4x) in custom_rois:
            rx0 = max(0, min(AW - 1, round(rx0_4x * sx_4x)))
            ry0 = max(0, min(AH - 1, round(ry0_4x * sy_4x)))
            rx1 = max(rx0 + 1, min(AW, round(rx1_4x * sx_4x)))
            ry1 = max(ry0 + 1, min(AH, round(ry1_4x * sy_4x)))
            rois.append((f"{title} 1:1", (rx0, ry0, rx1, ry1)))
    else:
        rois.append(("Hair/Edge 1:1", (AW // 2 - patch // 2, max(0, AH // 10), AW // 2 + patch // 2, max(0, AH // 10) + patch)))

    for idx, s in enumerate(eye_args[:2]):
        ex0_raw, ey0_raw, ex1_raw, ey1_raw = map(int, s.split(","))
        ex0, ex1 = round(ex0_raw * sx_4x), round(ex1_raw * sx_4x)
        ey0, ey1 = round(ey0_raw * sy_4x), round(ey1_raw * sy_4x)
        cx, cy = (ex0 + ex1) // 2, (ey0 + ey1) // 2
        half = max(160, min(256, max(ex1 - ex0, ey1 - ey0)))
        rx0 = max(0, min(AW - 2 * half, cx - half))
        ry0 = max(0, min(AH - 2 * half, cy - half))
        rois.append((f"Eye {idx + 1} 1:1", (rx0, ry0, min(AW, rx0 + 2 * half), min(AH, ry0 + 2 * half))))

    if not eye_args and not custom_rois:
        rois.append(("Center 1:1", (AW // 2 - patch // 2, AH // 2 - patch // 2, AW // 2 + patch // 2, AH // 2 + patch // 2)))

    rows = []
    cols = 3 if jpg499_im is not None else 2
    for title, (rx0, ry0, rx1, ry1) in rois:
        p_bic = bic.crop((rx0, ry0, rx1, ry1))
        p_aki = aki.crop((rx0, ry0, rx1, ry1))
        pw, ph = p_bic.size
        row = Image.new("RGB", (pw * cols + 12 * (cols - 1), ph + 28), (24, 24, 28))
        row.paste(p_bic, (0, 28))
        row.paste(p_aki, (pw + 12, 28))
        d = ImageDraw.Draw(row)
        d.text((8, 6), f"{title} - Bicubic {scale_label}", fill=(230, 230, 230))
        d.text((pw + 20, 6), f"{title} - PNG ({AW}x{AH})", fill=(120, 240, 180))
        if jpg499_im is not None:
            p_499 = jpg499_im.crop((rx0, ry0, rx1, ry1))
            row.paste(p_499, (pw * 2 + 24, 28))
            d.text(
                (pw * 2 + 32, 6),
                f"{title} - 499KB ({jpg499_native_size[0]}x{jpg499_native_size[1]})",
                fill=(255, 200, 110),
            )
        rows.append(row)

    total_w = max(r.width for r in rows)
    total_h = sum(r.height for r in rows) + 8 * (len(rows) - 1)
    canvas = Image.new("RGB", (total_w, total_h), (16, 16, 20))
    yy = 0
    for r in rows:
        canvas.paste(r, (0, yy))
        yy += r.height + 8
    os.makedirs(os.path.dirname(os.path.abspath(cmp_path)), exist_ok=True)
    canvas.save(cmp_path)
    print(json.dumps({
        "compare_image": os.path.abspath(cmp_path),
        "panels": len(rows),
        "columns": cols,
        "effective_scale": scale_label,
        "png_size": [AW, AH],
        "jpg499_size": jpg499_native_size,
        "was_clamped": crop_info["was_clamped"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "grid":
        cmd_grid(sys.argv[2], sys.argv[3])
    elif cmd == "crop-preview":
        cmd_crop_preview(sys.argv[2], *map(int, sys.argv[3:7]), sys.argv[7])
    elif cmd == "compare":
        cmd_compare(sys.argv[2], *map(int, sys.argv[3:7]), sys.argv[7], sys.argv[8], sys.argv[9:])
    else:
        raise ValueError(f"Unknown subcommand: {cmd}")
