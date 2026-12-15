# aki 模式

用本地原图制作动漫头像和插画成品。新版 `aki_mode.py` 一次导出无损母版、最高质量 JPG、Reddit 头像和 1 / 2 / 5 MB 三档 JPG。支持方形与非方形裁框、双眼细节保护、Real-CUGAN 4× 和高分辨率原画缩放。

## 开始使用

下载完整仓库并保留目录结构。以下命令在仓库根目录执行，使用 Python 3.10 或更高版本。处理过程在本机完成，不会自动更新仓库或上传图片。

```bash
python -m pip install -r requirements.txt
python aki_mode.py --help
```

模型推理另需安装支持本机 CUDA 的 PyTorch，仓库内已包含两份权重。可以用 `python -c "import torch; print(torch.cuda.is_available())"` 检查当前 Python 是否能使用 CUDA。没有 CUDA 时可用 `--mode direct`，不需要安装 PyTorch。经典版也支持 CPU 推理。

```bash
# 处理整张原画，输出到尚不存在的 result 目录
python aki_mode.py input.png result

# 裁切与缩放，不使用模型
python aki_mode.py input.png result-direct --mode direct --crop 100 200 800 800

# 用原图坐标框出双眼，成品另存一组到桌面
python aki_mode.py input.png result-avatar --crop 100 200 800 800 --eye 330 510 435 605 --eye 560 510 665 605 --desktop
```

示例坐标仅演示格式。换图后请重新定位。每次运行使用一个**新的输出目录**，以免覆盖上次的成品。原图只读。

## 选裁框与眼框

坐标以按 EXIF 方向校正后的原图为准。可以先用辅助工具查看网格，或在已选裁框上标注眼睛。

```bash
python aki_helper.py grid input.png grid.png
python aki_helper.py crop-preview input.png 100 200 800 800 preview.png
python aki_mode.py input.png result-eyes --crop 100 200 800 800 --eye4 920 1240 1340 1620 --eye4 1840 1240 2260 1620
python aki_helper.py compare input.png 100 200 800 800 result-eyes/aki.png comparison.png 920,1240,1340,1620 1840,1240,2260,1620
```

| 参数 | 坐标含义 |
| --- | --- |
| `--crop X Y W H` | 原图左上角、宽度、高度。省略时处理整图，越界会报错。 |
| `--eye X0 Y0 X1 Y1` | 原图绝对坐标，右侧和底部不包含终点。每只眼单独传一次。 |
| `--eye4 X0 Y0 X1 Y1` | 以裁框左上角为原点的 4 倍坐标，对应 `crop-preview` 标注。即使最终长边被限制到 4000，也继续用这个坐标系。 |

两种眼框参数选一种。由原图换算时先减去裁框左上角坐标，再乘 4。眼框应包含虹膜、高光和睫毛，且完全位于裁框内。省略眼框时仍会保护细线和彩色边缘，不会自动定位眼睛。`compare` 同步查找母版旁的 `aki_499kb.jpg`，供局部对照。

头像构图可以先看 32、56 和 112 像素的圆形预览，再检查方图四边。留意贴边的短线、被截断的轮廓和角落的孤立色块。缩小裁框前可以先平移几像素，比较发丝走向和下巴留量。预览用的圆形遮罩不写进成品。

## 分辨率与细节

长边取裁切后的尺寸。母版长边为 `min(原始长边 × 4, 4000)`，保持比例。例如 940 × 940 输出 3760 × 3760。

| 默认 `--mode auto --model n0` | 处理过程 |
| --- | --- |
| 长边 ≤ 1000 | 原尺寸推理，输出 4×。 |
| 1001 至 2999 | 原尺寸推理，先做 4× 超采样，再在 FP32 中缩至目标尺寸。原图占比随分辨率提升。 |
| 长边 ≥ 3000 | Lanczos 缩放或保留原尺寸，跳过模型、平滑和眼部补偿。 |

- `--mode direct` 只裁切和缩放。适合不需要模型修复的原画。
- `--mode restore` 强制使用模型。长边超过 3000 时先等比缩至 3000，再推理。
- `--model n-1` 为保守降噪模式，适合可见的压缩杂点。该选项启用模型，不能与 `direct` 合用。默认 `n0` 使用无降噪权重。
- 模型路径使用 CUDA FP32、8 向测试时增强、带重叠的分块融合和 Lab 低频校色。分块大小随可用显存调整。自适应平滑会区分纹理噪声、发丝和亮点。指定眼框后，整个眼框限制平滑强度。默认模型只在原图和推理结果都有亮点时尝试补偿细小高光。
- `AKI_BG` 控制透明图合成底色，支持 `white`、`black` 或 `R,G,B`。输入解码和色彩管理由 `aki_common.py` 统一处理。

## 成品与验收

| 文件 | 规格 |
| --- | --- |
| `aki.png` | 无损母版 |
| `aki.jpg` | Q100 JPG |
| `aki_499kb.jpg` | ≤ 499,000 字节，按 128、256、512 像素预览的颜色和边缘误差择优 |
| `aki_1mb.jpg` | ≤ 1,000,000 字节 |
| `aki_2mb.jpg` | ≤ 2,000,000 字节 |
| `aki_5mb.jpg` | ≤ 5,000,000 字节 |

所有文件嵌入 sRGB ICC。JPEG 使用 4:4:4 采样，四档限额包含 ICC，质量范围为 Q90 至 Q100。各档从同一母版独立编码。1、2、5 MB 档优先保留分辨率，Q100 能放下时直接复用。

各文件通过解码、尺寸和编码检查后，成品与 `report.json` 一并写入新目录。报告包含本机路径、裁框、处理分支、眼框和各档大小，请在分享前检查。`eye_hits` 统计局部亮点候选，值为零时眼框仍受保护。可用 `source_glints` 核对具体补偿位置。

加上 `--desktop` 后，六张成品会另存到当前用户桌面。任一文件重名时整组改用 `aki-02`、`aki-03` 等前缀。桌面副本逐字节核对，路径见命令行返回的 JSON 字段 `desktop_files`。Windows 使用系统桌面位置，其他系统使用已存在的 `~/Desktop`。报告留在输出目录。

## 兼容旧版

旧命令仍由 `aki_mode.py` 识别并转交给 [aki_legacy.py](aki_legacy.py)。经典版按输出前缀生成 PNG、Q100 JPG 和 499 KB JPG 三份文件，保留原来的 CPU / CUDA 选择、环境变量和调试参数。建议使用新前缀。切换到新版六份输出时，改用上面的输入文件和输出目录写法。

```bash
python aki_mode.py input.png --full n0 output-prefix
python aki_mode.py input.png 100 200 800 800 n0 crop-prefix 920,1240,1340,1620 --eye-debug mask.png
```

经典版逗号眼框对应新版的 `--eye4`。经典版会夹紧越界裁框。经典版的 `AKI_DEVICE`、`AKI_TILE`、`AKI_MAX_CROP`、`AKI_SUPERSAMPLE`、`AKI_SS_MAX_CROP`、`AKI_Q499`、`AKI_Q499_STRICT`、`AKI_EYE_DEBUG` 仅适用于该入口。

## 回归测试

```bash
python -B -m unittest discover -s tests -v
```

测试使用合成图和临时目录，无需 CUDA，也不会向真实桌面写入文件。
