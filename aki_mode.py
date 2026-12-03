# aki模式 本地增强定稿脚本（RTX 4080 CUDA FP32 + 高分原图自动超采样）
# 流程：EXIF/16-bit/ICC->sRGB/透明安全预处理 → Real-CUGAN SE 4x（8 向 TTA）→ Lab 校色 → σ0.65 平滑 + 眼睛高光保护 →（高分原图 FP32 INTER_AREA 精缩回目标边长，仅最终量化一次）→ 原子输出三件套（PNG / JPG q100 4:4:4 / ≤499,000 字节 4:4:4 JPG）
# 用法：
#   python aki_mode.py 原图 x y w h [n0|n-1] 输出前缀 [眼框1 眼框2 ...] [--eye-debug 调试图路径]
#   python aki_mode.py 原图 --full [n0|n-1] 输出前缀 [眼框1 眼框2 ...] [--eye-debug 调试图路径]
#   环境变量：
#     AKI_TARGET_OUT  : 成品边长（默认 1932 = Claude 高分辨率视觉档正方形上限 69×28px；4x 结果更大时 FP32 INTER_AREA 精缩到此边长）
#     AKI_SMALL       : fit | keep（默认 fit：4x 结果不足 AKI_TARGET_OUT 时 FP32 Lanczos 拉到 AKI_TARGET_OUT；keep：保持 4x 原样）
#     AKI_MAX_CROP    : 非超采样（CPU）时裁框边长上限（默认 1000，超过先等比预缩）
#     AKI_SUPERSAMPLE : auto | 1 | 0（默认 auto：CUDA 环境下当裁框 > AKI_MAX_CROP 时自动启用超采样）
#     AKI_SS_MAX_CROP : 超采样模式单边最大直跑输入上限（默认 2200）
#     AKI_Q499        : 499KB 版最低 JPEG 质量（默认 90）
#     AKI_Q499_STRICT : 1 | 0（默认 0：允许极限情况下低于 AKI_Q499 并在报告中标注；1 则严守下限不突破）
#     AKI_DEVICE      : auto | cuda | cpu（默认 auto；显式指定 cuda 而不可用时直接报错不静默降级）
#     AKI_TILE        : 分块大小（默认 CUDA=1024 / CPU=256，须为正整数，分块时自动对齐偶数步幅）
#     AKI_BG          : 透明 PNG 合成底色，默认 white（可选 black 或 R,G,B）
#     AKI_EYE_DEBUG   : 可选，1:1 眼高光掩模调试叠图输出路径
import sys
import os
import io
import glob
import json
import time
import numpy as np
import cv2
import torch
from PIL import Image, ImageDraw

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from cugan import load
from aki_common import SRGB_ICC_BYTES, open_image_safe, resolve_crop, map_eye_box_to_work

MIN_MODEL_SIDE = 20  # UpCunet4x 反射填充要求输入单边 >= 20


def parse_cli_args(argv: list[str]) -> dict:
    full_mode = False
    eye_debug = os.environ.get("AKI_EYE_DEBUG", "").strip() or None
    model_opt = None
    pos = []

    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok == "--full":
            full_mode = True
            i += 1
        elif tok == "--eye-debug":
            if i + 1 >= len(argv):
                raise ValueError("--eye-debug 缺少输出路径参数")
            eye_debug = argv[i + 1]
            i += 2
        elif tok == "--model":
            if i + 1 >= len(argv):
                raise ValueError("--model 缺少模型档位参数（n0 或 n-1）")
            model_opt = argv[i + 1]
            i += 2
        else:
            pos.append(tok)
            i += 1

    if full_mode:
        # 形式: 原图 [n0|n-1] 输出前缀 [眼框...]
        if len(pos) < 2:
            raise ValueError("用法: python aki_mode.py 原图 --full [n0|n-1] 输出前缀 [眼框1 眼框2 ...]")
        src = pos[0]
        rest = pos[1:]
        req_box = None
    else:
        # 形式: 原图 x y w h [n0|n-1] 输出前缀 [眼框...]
        if len(pos) < 6:
            raise ValueError("用法: python aki_mode.py 原图 x y w h [n0|n-1] 输出前缀 [眼框1 眼框2 ...]")
        src = pos[0]
        req_box = tuple(map(int, pos[1:5]))
        rest = pos[5:]

    if model_opt is not None:
        mdl = model_opt
        if len(rest) < 1:
            raise ValueError("缺少输出前缀参数")
        out = rest[0]
        eye_strs = rest[1:]
    else:
        if len(rest) >= 2 and rest[0] in ("n0", "n-1"):
            mdl = rest[0]
            out = rest[1]
            eye_strs = rest[2:]
        elif len(rest) >= 1 and rest[0] not in ("n0", "n-1"):
            # 允许省略模型档位时默认使用 n0；但若第二个参数不是逗号分隔的眼框，则大概率传错了模型名
            if len(rest) >= 2 and "," not in rest[1]:
                raise ValueError(f"不支持的模型档位: {rest[0]}（仅支持 n0 或 n-1）")
            mdl = "n0"
            out = rest[0]
            eye_strs = rest[1:]
        else:
            raise ValueError("缺少输出前缀参数")

    if mdl not in ("n0", "n-1"):
        raise ValueError(f"不支持的模型档位: {mdl}（仅支持 n0 或 n-1）")

    eyes = []
    for s in eye_strs:
        parts = tuple(map(int, s.split(",")))
        if len(parts) != 4:
            raise ValueError(f"非法眼框参数: {s}（应为 x0,y0,x1,y1）")
        eyes.append(parts)

    return {
        "src": src,
        "full_mode": full_mode,
        "req_box": req_box,
        "mdl": mdl,
        "out": out,
        "eyes": eyes,
        "eye_debug": eye_debug,
    }


def save_eye_debug_image(panels: list[Image.Image], path: str) -> None:
    if not panels:
        return
    total_w = max(p.width for p in panels)
    total_h = sum(p.height for p in panels) + 8 * (len(panels) - 1)
    canvas = Image.new("RGB", (total_w, total_h), (16, 16, 20))
    yy = 0
    for p in panels:
        canvas.paste(p, (0, yy))
        yy += p.height + 8
    out_dir = os.path.dirname(os.path.abspath(path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    canvas.save(path)


def main():
    t0 = time.perf_counter()
    stages = {}

    try:
        cfg = parse_cli_args(sys.argv[1:])
    except ValueError as e:
        print(str(e), file=sys.stderr)
        sys.exit(2)

    src = cfg["src"]
    mdl = cfg["mdl"]
    out = cfg["out"]
    eyes = cfg["eyes"]
    eye_debug_path = cfg["eye_debug"]

    _nm = {"n0": "no-denoise", "n-1": "conservative"}[mdl]
    candidates = (
        glob.glob(os.path.join(HERE, "up4x-latest-" + _nm + ".pth"))
        + glob.glob("/home/claude/natsuaki1995/pth/up4x-latest-" + _nm + ".pth")
        + glob.glob("/mnt/user-data/uploads/*up4x-latest-" + _nm + ".pth")
        + glob.glob("/mnt/data/*up4x-latest-" + _nm + ".pth")
    )
    if not candidates:
        raise FileNotFoundError(f"未找到权重文件 up4x-latest-{_nm}.pth")
    MP = os.path.abspath(candidates[0])

    # 设备决策：显式请求 cuda 而不可用时直接报错，不静默降级 CPU
    req_dev = os.environ.get("AKI_DEVICE", "auto").strip().lower()
    if req_dev not in ("auto", "cuda", "cpu"):
        raise ValueError(f"不支持的 AKI_DEVICE: {req_dev}（仅支持 auto | cuda | cpu）")
    if req_dev == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("已显式指定 AKI_DEVICE=cuda，但当前环境 CUDA 不可用")
    use_cuda = (req_dev == "cuda") or (req_dev == "auto" and torch.cuda.is_available())
    device = torch.device("cuda" if use_cuda else "cpu")
    if use_cuda:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        default_tile = 1024
    else:
        torch.set_num_threads(min(4, os.cpu_count() or 2))
        default_tile = 256

    # 1. 安全解码与统一 sRGB 色彩管理
    t_s = time.perf_counter()
    O, img_meta = open_image_safe(src)
    W0_orig, H0_orig = O.size
    W0, H0 = W0_orig, H0_orig

    if cfg["full_mode"]:
        req_x, req_y, req_w, req_h = 0, 0, W0, H0
    else:
        req_x, req_y, req_w, req_h = cfg["req_box"]

    crop_info = resolve_crop(W0, H0, req_x, req_y, req_w, req_h)
    x, y, w, h = crop_info["actual_box"]
    if crop_info["was_clamped"]:
        print(
            f"[warn] 裁框已夹紧: requested={crop_info['requested_box']} -> actual={crop_info['actual_box']}",
            file=sys.stderr,
        )

    orig_box = (x, y, w, h)
    orig_crop_img = O.crop((x, y, x + w, y + h))
    orig_w, orig_h = w, h

    LIMIT = int(os.environ.get("AKI_MAX_CROP", "1000"))
    if LIMIT <= 0:
        raise ValueError(f"AKI_MAX_CROP 必须为正整数，当前: {LIMIT}")
    TARGET_OUT = int(os.environ.get("AKI_TARGET_OUT", "1932"))
    if TARGET_OUT <= 0:
        raise ValueError(f"AKI_TARGET_OUT 必须为正整数，当前: {TARGET_OUT}")
    SMALL_MODE = os.environ.get("AKI_SMALL", "fit").strip().lower()
    if SMALL_MODE not in ("keep", "fit"):
        raise ValueError(f"不支持的 AKI_SMALL: {SMALL_MODE}（仅支持 keep | fit）")
    ss_env = os.environ.get("AKI_SUPERSAMPLE", "auto").strip().lower()
    ss_enabled = (ss_env in ("1", "true", "yes", "on")) or (ss_env == "auto" and use_cuda)
    SS_MAX = int(os.environ.get("AKI_SS_MAX_CROP", "2200"))
    if SS_MAX <= 0:
        raise ValueError(f"AKI_SS_MAX_CROP 必须为正整数，当前: {SS_MAX}")

    pre_limit = SS_MAX if ss_enabled else LIMIT
    scale_x = 1.0
    scale_y = 1.0
    if max(w, h) > pre_limit:
        nom_scale = pre_limit / max(w, h)
        sq = (w == h)
        new_W0 = max(1, round(W0 * nom_scale))
        new_H0 = max(1, round(H0 * nom_scale))
        scale_x = new_W0 / W0
        scale_y = new_H0 / H0
        O = Image.fromarray(
            cv2.resize(np.asarray(O), (new_W0, new_H0), interpolation=cv2.INTER_AREA)
        )
        W0, H0 = O.size
        sx = round(x * scale_x)
        sy = round(y * scale_y)
        sw = round(w * scale_x)
        sh = sw if sq else round(h * scale_y)
        sc_info = resolve_crop(W0, H0, sx, sy, max(1, sw), max(1, sh))
        x, y, w, h = sc_info["actual_box"]

    scaled_box = (x, y, w, h)
    pl, pt = min(16, x), min(16, y)
    pr, pb = min(16, W0 - x - w), min(16, H0 - y - h)
    inp = np.asarray(O.crop((x - pl, y - pt, x + w + pr, y + h + pb))).astype(np.float32) / 255.0
    del O  # 释放整幅原图内存

    # 精确映射眼框到当前工作面 4x 坐标系（消除预缩原点舍入偏差）
    work_eyes = [
        map_eye_box_to_work(e, orig_box, scale_x, scale_y, scaled_box, pl, pt)
        for e in eyes
    ]

    # 校验并规整 AKI_TILE（必须为正，分块时对齐偶数输入像素以匹配网络 2x 下采样相位）
    if "AKI_TILE" in os.environ:
        raw_tile = int(os.environ["AKI_TILE"])
        if raw_tile <= 0:
            raise ValueError(f"AKI_TILE 必须为正整数，当前: {raw_tile}")
        tile_size = raw_tile if raw_tile >= max(inp.shape[:2]) else max(2, raw_tile - (raw_tile % 2))
    elif use_cuda and max(inp.shape[:2]) <= 1088:
        tile_size = 1088
    else:
        tile_size = default_tile
    stages["decode"] = round(time.perf_counter() - t_s, 3)

    # 2. 模型加载与 8 向 TTA 推理（含极小图安全补边、偶数步幅分块、严格递减 OOM 降级与 8 向一致重算）
    t_s = time.perf_counter()
    m, _ = load(MP)
    m = m.to(device=device, dtype=torch.float32).eval()

    Hh, Ww = inp.shape[:2]
    pad_b_min = max(0, MIN_MODEL_SIDE - Hh)
    pad_r_min = max(0, MIN_MODEL_SIDE - Ww)
    if pad_b_min > 0 or pad_r_min > 0:
        pad_mode = "reflect" if min(Hh, Ww) >= 2 else "edge"
        inp_model = np.pad(inp, ((0, pad_b_min), (0, pad_r_min), (0, 0)), mode=pad_mode)
    else:
        inp_model = inp

    used_tile = tile_size
    tile_downgraded = False

    def build_tile_candidates(start_tile: int) -> list[int]:
        raw = [start_tile, 1024, 512, 256, 128]
        out_cands = []
        for c in raw:
            if c <= start_tile and c > 0:
                c_even = c if c >= max(inp_model.shape[:2]) else max(2, c - (c % 2))
                if c_even not in out_cands:
                    out_cands.append(c_even)
        return out_cands

    def run_once(img_arr: np.ndarray, T: int, P: int = 24) -> np.ndarray:
        ih, iw = img_arr.shape[:2]
        with torch.inference_mode():
            if ih <= T and iw <= T:
                t_in = (
                    torch.from_numpy(np.ascontiguousarray(img_arr.transpose(2, 0, 1)))
                    .unsqueeze(0)
                    .to(device, dtype=torch.float32)
                )
                return m(t_in).clamp_(0, 1)[0].detach().cpu().numpy().transpose(1, 2, 0)

            # 仅在真正分块时才分配输出缓冲 R，避免整图直推时多占一份内存
            R_buf = np.empty((ih * 4, iw * 4, 3), np.float32)
            T_step = max(2, T - (T % 2))
            P_even = P - (P % 2)
            for y0 in range(0, ih, T_step):
                for x0 in range(0, iw, T_step):
                    y1, x1 = min(y0 + T_step, ih), min(x0 + T_step, iw)
                    a = max(y0 - P_even, 0) & ~1
                    b = max(x0 - P_even, 0) & ~1
                    c = min(y1 + P_even, ih)
                    d = min(x1 + P_even, iw)
                    patch = img_arr[a:c, b:d]
                    pb_loc = max(0, MIN_MODEL_SIDE - patch.shape[0])
                    pr_loc = max(0, MIN_MODEL_SIDE - patch.shape[1])
                    if pb_loc > 0 or pr_loc > 0:
                        pm = "reflect" if min(patch.shape[:2]) >= 2 else "edge"
                        patch = np.pad(patch, ((0, pb_loc), (0, pr_loc), (0, 0)), mode=pm)
                    t_in = (
                        torch.from_numpy(np.ascontiguousarray(patch.transpose(2, 0, 1)))
                        .unsqueeze(0)
                        .to(device, dtype=torch.float32)
                    )
                    r = m(t_in).clamp_(0, 1)[0].detach().cpu().numpy().transpose(1, 2, 0)
                    R_buf[y0 * 4 : y1 * 4, x0 * 4 : x1 * 4] = r[
                        (y0 - a) * 4 : (y1 - a) * 4, (x0 - b) * 4 : (x1 - b) * 4
                    ]
            return R_buf

    def run_tta_all() -> np.ndarray:
        nonlocal used_tile, tile_downgraded
        mh, mw = inp_model.shape[:2]
        while True:
            M_acc = np.zeros((mh * 4, mw * 4, 3), np.float64)
            cands = build_tile_candidates(used_tile)
            restarted = False
            for idx_dir, (flip, k) in enumerate(
                [(f, kk) for f in (False, True) for kk in range(4)]
            ):
                x_ = np.rot90(inp_model[:, ::-1] if flip else inp_model, k)
                x_c = np.ascontiguousarray(x_)
                y_raw = None
                for ci, cand in enumerate(cands):
                    try:
                        y_raw = run_once(x_c, T=cand, P=24)
                        if cand != used_tile:
                            used_tile = cand
                            tile_downgraded = True
                            if idx_dir > 0:
                                # 中途降级后以统一 tile 重算 8 向，保证严格对称可复现
                                restarted = True
                                break
                        break
                    except torch.cuda.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        if ci == len(cands) - 1:
                            raise
                if restarted:
                    del M_acc
                    break
                y_ = np.rot90(y_raw, -k)
                M_acc += y_[:, ::-1] if flip else y_
                del y_raw, y_, x_, x_c
            if not restarted:
                M_acc /= 8.0  # 原地除以 8，避免分配第二份 FP64 大数组
                res = M_acc.astype(np.float32)
                del M_acc
                return res

    M = run_tta_all()
    if pad_b_min > 0 or pad_r_min > 0:
        M = np.ascontiguousarray(M[: Hh * 4, : Ww * 4])
    del inp_model, m
    if use_cuda:
        torch.cuda.empty_cache()
    stages["infer_tta"] = round(time.perf_counter() - t_s, 3)

    # 3. 后处理：Lab 低频校色 → σ=0.65 平滑 + 局部眼高光保护（带框外上下文与可选调试叠图）→ 裁去余量 → FP32 超采样精缩（仅量化一次）
    t_s = time.perf_counter()
    B = np.clip(cv2.resize(inp, (Ww * 4, Hh * 4), interpolation=cv2.INTER_CUBIC), 0, 1)
    del inp
    Lb = cv2.cvtColor(B, cv2.COLOR_RGB2Lab)
    del B
    Lm = cv2.cvtColor(M, cv2.COLOR_RGB2Lab)
    del M
    g = lambda a, s: cv2.GaussianBlur(a, (0, 0), s, borderType=cv2.BORDER_REFLECT_101)
    Lm[..., 0] += g(Lb[..., 0] - Lm[..., 0], 3.5)
    Lm[..., 1] += g(Lb[..., 1] - Lm[..., 1], 6.0)
    Lm[..., 2] += g(Lb[..., 2] - Lm[..., 2], 6.0)
    del Lb
    C = np.clip(cv2.cvtColor(Lm, cv2.COLOR_Lab2RGB), 0, 1)
    del Lm

    # 全图 σ=0.65 平滑，随后仅在眼框局部计算亮度与羽化混合，避免全图 Y / Hm 峰值内存
    S = g(C, 0.65)
    CH, CW = C.shape[:2]
    log = []
    debug_panels = []

    for e_idx, (ex0_raw, ey0_raw, ex1_raw, ey1_raw) in enumerate(work_eyes):
        ex0 = max(0, min(CW, ex0_raw))
        ex1 = max(0, min(CW, ex1_raw))
        ey0 = max(0, min(CH, ey0_raw))
        ey1 = max(0, min(CH, ey1_raw))
        E = ex1 - ex0
        if E <= 2 or (ey1 - ey0) <= 2:
            log.append(0)
            continue

        rad = max(2, round(0.025 * E))
        # 在标定框外多读少量上下文，避免贴框高光被直接拒掉或膨胀/羽化被框边截断
        ctx = max(8, rad + 4)
        rx0, ry0 = max(0, ex0 - ctx), max(0, ey0 - ctx)
        rx1, ry1 = min(CW, ex1 + ctx), min(CH, ey1 + ctx)
        bx0_rel, by0_rel = ex0 - rx0, ey0 - ry0
        bx1_rel, by1_rel = ex1 - rx0, ey1 - ry0

        c_roi = C[ry0:ry1, rx0:rx1]
        reg = (0.2126 * c_roi[..., 0] + 0.7152 * c_roi[..., 1] + 0.0722 * c_roi[..., 2]) * 255.0
        n, lab, st, centroids = cv2.connectedComponentsWithStats((reg >= 235).astype(np.uint8), connectivity=8)

        hits = 0
        keep = np.zeros(reg.shape, np.uint8)
        reject_vis = np.zeros((*reg.shape, 3), np.uint8) if eye_debug_path else None
        area_lo, area_hi = max(2, 1e-4 * E * E), 0.04 * E * E

        for i in range(1, n):
            bx, by, bw, bh, area = st[i]
            cx_c, cy_c = centroids[i]
            # 归属约束：质心必须位于原始标定眼框内
            if not (bx0_rel <= cx_c < bx1_rel and by0_rel <= cy_c < by1_rel):
                continue
            comp = (lab == i).astype(np.uint8)
            if not (area_lo <= area <= area_hi):
                if reject_vis is not None:
                    reject_vis[comp > 0] = (230, 60, 60)  # 红: 面积超限
                continue
            if bx == 0 or by == 0 or bx + bw >= reg.shape[1] or by + bh >= reg.shape[0]:
                if reject_vis is not None:
                    reject_vis[comp > 0] = (255, 160, 40)  # 橙: 触及上下文外边界
                continue
            ring = cv2.dilate(comp, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad + 1, 2 * rad + 1))) - comp
            rv = reg[ring > 0]
            if rv.size == 0:
                continue
            if reg[comp > 0].mean() - np.median(rv) >= 25 and (rv <= 170).mean() >= 0.25:
                keep |= comp
                hits += 1
                if reject_vis is not None:
                    reject_vis[comp > 0] = (60, 235, 110)  # 绿: 接受
            else:
                if reject_vis is not None:
                    reject_vis[comp > 0] = (70, 150, 255)  # 蓝: 反差或暗环不足

        w_roi = np.zeros(reg.shape, np.float32)
        if hits:
            core = cv2.dilate(keep, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
            dist = cv2.distanceTransform(1 - core, cv2.DIST_L2, 5)
            w_roi = np.clip(1.0 - dist / 2.0, 0.0, 1.0)
            s_roi = S[ry0:ry1, rx0:rx1]
            S[ry0:ry1, rx0:rx1] = w_roi[..., None] * c_roi + (1.0 - w_roi[..., None]) * s_roi

        if eye_debug_path is not None:
            base_u8 = np.rint(c_roi * 255.0).astype(np.uint8)
            p1 = Image.fromarray(base_u8.copy())
            ImageDraw.Draw(p1).rectangle([bx0_rel, by0_rel, bx1_rel - 1, by1_rel - 1], outline=(0, 230, 120), width=1)

            cand_blend = base_u8.copy()
            mask_any = reject_vis.any(axis=2)
            cand_blend[mask_any] = reject_vis[mask_any]
            p2 = Image.fromarray(cand_blend)
            ImageDraw.Draw(p2).rectangle([bx0_rel, by0_rel, bx1_rel - 1, by1_rel - 1], outline=(0, 230, 120), width=1)

            heat = base_u8.astype(np.float32)
            heat[..., 1] = np.clip(heat[..., 1] * (1.0 - 0.5 * w_roi) + 255.0 * 0.5 * w_roi, 0, 255)
            heat[..., 0] = np.clip(heat[..., 0] * (1.0 - 0.5 * w_roi) + 255.0 * 0.5 * w_roi, 0, 255)
            p3 = Image.fromarray(np.rint(heat).astype(np.uint8))
            ImageDraw.Draw(p3).rectangle([bx0_rel, by0_rel, bx1_rel - 1, by1_rel - 1], outline=(0, 230, 120), width=1)

            pw, ph = p1.size
            row = Image.new("RGB", (pw * 3 + 16, ph + 28), (24, 24, 28))
            row.paste(p1, (0, 28))
            row.paste(p2, (pw + 8, 28))
            row.paste(p3, (pw * 2 + 16, 28))
            dr = ImageDraw.Draw(row)
            dr.text((6, 6), f"Eye {e_idx + 1} 4x (hits={hits})", fill=(230, 230, 230))
            dr.text((pw + 14, 6), "Candidates (G=ok R=area O=edge B=ring)", fill=(230, 210, 120))
            dr.text((pw * 2 + 22, 6), "Final Feather Mask", fill=(120, 240, 180))
            debug_panels.append(row)

        log.append(hits)

    del C
    if eye_debug_path and debug_panels:
        save_eye_debug_image(debug_panels, eye_debug_path)

    # 裁去余量，保持 FP32；若启用超采样精缩，先在 FP32 上 INTER_AREA 精缩，最后只做一次 uint8 量化
    R_f32 = np.ascontiguousarray(S[pt * 4 : pt * 4 + h * 4, pl * 4 : pl * 4 + w * 4])
    del S
    raw_4x_size = [int(R_f32.shape[1]), int(R_f32.shape[0])]

    supersampled = False
    resize_mode = "none"
    long_4x = max(raw_4x_size)
    if long_4x > TARGET_OUT or (SMALL_MODE == "fit" and long_4x < TARGET_OUT):
        ds = TARGET_OUT / long_4x
        tw = max(1, round(raw_4x_size[0] * ds))
        th = max(1, round(raw_4x_size[1] * ds))
        if raw_4x_size[0] == raw_4x_size[1]:
            tw = th = TARGET_OUT
        if long_4x > TARGET_OUT:
            R_final = cv2.resize(R_f32, (tw, th), interpolation=cv2.INTER_AREA)
            supersampled = True
            resize_mode = "down_area"
        else:
            R_final = np.clip(cv2.resize(R_f32, (tw, th), interpolation=cv2.INTER_LANCZOS4), 0.0, 1.0)
            resize_mode = "up_lanczos"
        del R_f32
    else:
        R_final = R_f32

    im_u8 = np.rint(np.clip(R_final, 0.0, 1.0) * 255.0).astype(np.uint8)
    del R_final
    im = Image.fromarray(im_u8, mode="RGB")
    stages["postprocess"] = round(time.perf_counter() - t_s, 3)

    # 4. 内存编码三件套（PNG + Q100 JPG + 快速搜索 499KB JPG），全部成功后再原子落盘
    t_s = time.perf_counter()
    kw = {"icc_profile": SRGB_ICC_BYTES}

    png_buf = io.BytesIO()
    im.save(png_buf, "PNG", **kw)
    png_bytes = png_buf.getvalue()

    jpg100_buf = io.BytesIO()
    im.save(jpg100_buf, "JPEG", quality=100, subsampling=0, optimize=True, **kw)
    jpg100_bytes = jpg100_buf.getvalue()
    stages["encode_png_q100"] = round(time.perf_counter() - t_s, 3)

    t_s = time.perf_counter()
    Q499 = int(os.environ.get("AKI_Q499", "90"))
    if not (1 <= Q499 <= 100):
        raise ValueError(f"AKI_Q499 必须在 1..100 之间，当前: {Q499}")
    q499_strict = os.environ.get("AKI_Q499_STRICT", "0").strip().lower() in ("1", "true", "yes", "on")
    MAX_499_BYTES = 499000

    L0 = max(im.size)
    im_arr_for_shrink = im_u8

    def enc_jpg(r_im: Image.Image, q: int, sub: int = 0) -> bytes:
        bb = io.BytesIO()
        r_im.save(bb, "JPEG", quality=q, subsampling=sub, optimize=True, progressive=True, **kw)
        return bb.getvalue()

    def shrink_im(L: int) -> Image.Image:
        if L == L0:
            return im
        return Image.fromarray(
            cv2.resize(
                im_arr_for_shrink,
                (max(1, round(im.size[0] * L / L0)), max(1, round(im.size[1] * L / L0))),
                interpolation=cv2.INTER_AREA,
            ),
            mode="RGB",
        )

    def search_best_quality(r_im: Image.Image, q_lo: int, q_hi: int, b_lo: bytes) -> tuple[int, bytes]:
        """在 [q_lo, q_hi] 内二分搜索满足 <= MAX_499_BYTES 的最高质量，并对 q+1 复核以防偶发非单调。"""
        best_q, best_b = q_lo, b_lo
        lo, hi = q_lo + 1, q_hi
        while lo <= hi:
            mid = (lo + hi) // 2
            b_mid = enc_jpg(r_im, mid, 0)
            if len(b_mid) <= MAX_499_BYTES:
                best_q, best_b = mid, b_mid
                lo = mid + 1
            else:
                hi = mid - 1
        # 复核 best_q + 1（防止编码大小在相邻质量点偶发非单调）
        if best_q < q_hi:
            b_next = enc_jpg(r_im, best_q + 1, 0)
            if len(b_next) <= MAX_499_BYTES:
                best_q, best_b = best_q + 1, b_next
        return best_q, best_b

    done = None
    below_q499_floor = False
    last_r = im
    size_cands = [L0] + list(range((L0 - 1) // 250 * 250, 249, -250))

    # 快速定位：每个尺寸先只测下限 Q499，不达标立即跳过，达标后再二分找最高质量
    for L in size_cands:
        r = shrink_im(L)
        last_r = r
        b_floor = enc_jpg(r, Q499, 0)
        if len(b_floor) <= MAX_499_BYTES:
            best_q, best_b = search_best_quality(r, Q499, 100, b_floor)
            done = (0, best_q, best_b, r.size)
            break

    if done is None and not q499_strict and Q499 > 1:
        b_min = enc_jpg(last_r, 1, 0)
        if len(b_min) <= MAX_499_BYTES:
            best_q, best_b = search_best_quality(last_r, 1, Q499 - 1, b_min)
            done = (0, best_q, best_b, last_r.size)
            below_q499_floor = True

    if done is None:
        raise RuntimeError(
            f"无法生成 <= {MAX_499_BYTES} 字节的 499KB JPEG："
            f"最小尝试尺寸={list(last_r.size)}，质量下限={Q499}（strict={q499_strict}），"
            f"sRGB ICC 开销={len(SRGB_ICC_BYTES)} 字节。未写入任何输出文件。"
        )
    stages["encode_499kb"] = round(time.perf_counter() - t_s, 3)

    # 全部编码成功后统一落盘，杜绝 0 字节损坏小图或残缺三件套
    out_dir = os.path.dirname(os.path.abspath(out))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out + ".png", "wb") as f:
        f.write(png_bytes)
    with open(out + ".jpg", "wb") as f:
        f.write(jpg100_bytes)
    with open(out + "_499kb.jpg", "wb") as f:
        f.write(done[2])

    # 5. 量化验收指标（始终对照未预缩的原始裁图 orig_crop_img，不掩盖预缩细节损失）
    t_s = time.perf_counter()
    ref = np.asarray(orig_crop_img, dtype=np.float32)
    d = np.asarray(im.resize((orig_w, orig_h), Image.Resampling.BOX), dtype=np.float32)
    Bc = cv2.resize(np.asarray(orig_crop_img), im.size, interpolation=cv2.INTER_CUBIC).astype(np.float32)
    Rc = im_u8.astype(np.float32)

    sat = lambda a: cv2.cvtColor(np.rint(np.clip(a, 0, 255)).astype(np.uint8), cv2.COLOR_RGB2HSV)[..., 1].astype(float).mean()
    Yf = lambda a: 0.2126 * a[..., 0] + 0.7152 * a[..., 1] + 0.0722 * a[..., 2]
    stages["metrics"] = round(time.perf_counter() - t_s, 3)

    report = {
        "model": mdl,
        "model_file": MP,
        "tta": "8x",
        "device": torch.cuda.get_device_name(0) if use_cuda else "cpu",
        "fp32_strict": True,
        "supersampled": supersampled,
        "target_out": TARGET_OUT,
        "small_mode": SMALL_MODE,
        "resize_mode": resize_mode,
        "raw_4x_size": raw_4x_size,
        "tile": used_tile,
        "tile_downgraded": tile_downgraded,
        "min_side_padded": [pad_r_min, pad_b_min],
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "stage_elapsed_sec": stages,
        "orig_size": [W0_orig, H0_orig],
        "requested_box": crop_info["requested_box"],
        "actual_box": list(orig_box),
        "was_clamped": crop_info["was_clamped"],
        "work_box": list(scaled_box),
        "box": list(scaled_box),  # 向后兼容旧字段名
        "pad": [pl, pt, pr, pb],
        "scale": round(scale_x, 4),
        "scale_xy": [round(scale_x, 6), round(scale_y, 6)],
        "effective_scale_xy": [round(im.size[0] / orig_w, 4), round(im.size[1] / orig_h, 4)],
        "output_size": list(im.size),
        "high_bit_gray_normalized": img_meta["high_bit_gray_normalized"],
        "rgba_composited": img_meta["rgba_composited"],
        "premultiplied_alpha": img_meta["premultiplied_alpha"],
        "bg_color": img_meta["bg_color"],
        "source_icc_detected": img_meta["source_icc_detected"],
        "icc_converted_to_srgb": img_meta["icc_converted_to_srgb"],
        "cmyk_fallback": img_meta["cmyk_fallback"],
        "output_icc_srgb": True,
        "icc_preserved": img_meta["source_icc_detected"],  # 向后兼容旧字段名
        "eye_hits": log,
        "eye_debug_file": os.path.abspath(eye_debug_path) if (eye_debug_path and debug_panels) else None,
        "rgb_bias": np.round((d - ref).mean((0, 1)), 2).tolist(),
        "mae": round(float(np.abs(d - ref).mean()), 2),
        "sat_delta": round(sat(d) - sat(ref), 2),
        "dark_pp_vs_bicubic": round(float(((Yf(Rc) < 64).mean() - (Yf(Bc) < 64).mean()) * 100), 2),
        "jpg499": {
            "size": list(done[3]),
            "subsampling": "4:4:4",
            "quality": done[1],
            "bytes": len(done[2]),
            "below_q499_floor": below_q499_floor,
        },
        "files": {
            "png": os.path.abspath(out + ".png"),
            "jpg100": os.path.abspath(out + ".jpg"),
            "jpg499": os.path.abspath(out + "_499kb.jpg"),
        },
    }
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
