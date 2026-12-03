# aki模式

动漫头像/插画高清精修流程（RTX 4080 CUDA 严格 FP32、Real-CUGAN SE 4x、8 向 TTA、统一 sRGB 色彩管理、Lab 低频校色、σ0.65 平滑 + 眼高光保护、高分原图自动超采样、三种格式原子输出）。

## 文件
- `up4x-latest-no-denoise.pth` / `up4x-latest-conservative.pth`：Real-CUGAN SE 4x 权重（FP32）
- `cugan.py`：网络结构
- `aki_common.py`：共享安全解码（16-bit 灰度归一化、Display P3 / CMYK → sRGB 色彩转换、含 `tRNS` 透明底色合成、裁框夹紧与精确眼框坐标映射）
- `aki_mode.py`：主处理脚本
- `aki_helper.py`：网格定框（`grid`）、4x 眼框预览（`crop-preview`）与 1:1 局部对比验收（`compare`，自动同步对比母版 PNG 与 499KB JPG）

## 运行
```bash
# 裁框模式（n0 可省略，默认 n0）
python aki_mode.py 原图 x y w h n0 输出前缀 眼框1 眼框2

# 整图模式
python aki_mode.py 原图 --full n0 输出前缀

# 可选：输出 1:1 眼高光掩模调试叠图
python aki_mode.py 原图 x y w h n0 输出前缀 眼框1 眼框2 --eye-debug eye_debug.png
```

## 关键规则与环境变量
- `x y w h`：原图裁框（自动在四周多取最多 16 像素上下文余量，处理后裁回）；越界裁框由 `aki_common.resolve_crop` 在主脚本与辅助工具间统一夹紧。
- `n0`：`no-denoise`（默认）；`n-1`：`conservative`（仅在 1:1 原图可见明显 JPEG 方块/黑线压缩杂点时使用）。
- **高分原图自动超采样（CUDA 默认启用）**：
  - 裁框边长 `≤ 1000`：零缩图直跑 4x（CUDA 下默认整图 `tile=1088` 零分块接缝）。
  - 裁框边长 `1001 ~ 2200`：零前置缩图直跑 4x，并在 FP32 空间用 `INTER_AREA` 精缩回目标边长后再做唯一一次 8-bit 量化。
  - 裁框边长 `> 2200`：先等比预缩至 `2200`（`AKI_SS_MAX_CROP`）再走超采样流程；眼框坐标自动按真实分轴比例与预缩原点精确换算。CPU 环境下默认关闭超采样并回退为前置缩至 `AKI_MAX_CROP`（默认 `1000`）。
- **成品边长 1932×1932（`AKI_TARGET_OUT`，2026-12）**：1932 = 69×28px，是 Claude 高分辨率视觉档正方形不被缩图的上限。4x 结果大于 1932 时（CPU/CUDA 都一样）在 FP32 里 `INTER_AREA` 精缩到 1932；小于 1932 时由 `AKI_SMALL` 决定：`keep`（默认，保持 4x 原样）或 `fit`（FP32 Lanczos 拉到 1932）。
- **三件套原子输出**：`前缀.png`、`前缀.jpg`（质量 100、4:4:4）、`前缀_499kb.jpg`（≤499,000 字节 4:4:4，快速下限探测 + 二分搜索最高质量，三件套全部内存编码成功后再统一落盘，统一内嵌标准 sRGB ICC），并输出含分阶段耗时的 JSON 验收报告。
- 常用环境变量：`AKI_TARGET_OUT`（默认 `1932`）、`AKI_SMALL`（`keep|fit`，默认 `keep`）、`AKI_MAX_CROP`（默认 `1000`）、`AKI_SUPERSAMPLE`（`auto|1|0`）、`AKI_SS_MAX_CROP`（默认 `2200`）、`AKI_Q499`（默认 `90`）、`AKI_Q499_STRICT`（`0|1`，默认 `0`）、`AKI_DEVICE`（`auto|cuda|cpu`，显式 `cuda` 不可用时报错不静默降级）、`AKI_TILE`（正整数，分块自动对齐偶数步幅）、`AKI_BG`（默认 `white`）、`AKI_EYE_DEBUG`。
