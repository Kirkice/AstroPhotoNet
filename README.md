# SirliMax-ResNet

深空摄影的配对后期训练工具。输入是**线性叠加 FITS**，训练目标是**同一批亮场制作的后期成片**。小型残差 U-Net 同时读取压缩后的线性 RGB 和固定拉伸生成的基础成片，只预测相对于基础成片的修正量。

模型输出是用于观看的 sRGB，不是测光数据，也不替代暗场、平场或亮场叠加。请保留原始线性 FITS。

## 安装与 RTX 加速

Windows PowerShell，在仓库根目录运行。已有 `.venv` 时可跳过创建；更新项目后重新安装依赖：

```powershell
python -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -e '.[onnx]'
& $py -m sirlimax --help
```

需要 Python 3.10 或更新版本。`[onnx]` 提供 ONNX 导出和运行时验证依赖；只训练或使用 PyTorch 推理时可改为 `-e .`。

训练和推理支持 NVIDIA RTX 的 **PyTorch/CUDA** 加速，无需 RTXNS 或 Slang。`--device auto` 优先选 CUDA，否则使用 CPU；`--device cuda` 显式要求使用 GPU。若新环境检测不到 CUDA，按 [PyTorch 安装指南](https://pytorch.org/get-started/locally/)给同一环境安装与显卡驱动兼容的 CUDA 版 PyTorch，然后检查：

```powershell
& $py -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

当前未显式启用 AMP 混合精度；FITS 校准、配准、叠加和 ONNX 导出仍在 CPU 上。

## 用 M15 跑通流程

从[下载清单](deep_sky_downloads.md)的 **044 M15** 下载两个 ZIP 和 `M15.jpg`，原样放在 `datasets/044_M15/`，无需解压。下面用缩小版跑通管线；输出目录已存在时，请换一个输出名或直接复用现有产物。

```powershell
$d = 'datasets/044_M15'
& $py -m sirlimax stack-rgb `
  --lights "$d/M15_60sec_1x1_RGB.zip" --calibration "$d/Calibration_Masters_G90.zip" `
  --output "$d/source_bin8.fits" --bin 8

& $py -m sirlimax prepare `
  --source "$d/source_bin8.fits" --target "$d/M15.jpg" `
  --field M15 --align --max-side 512 --output "$d/pair_preview"

& $py -m sirlimax train --train "$d/pair_preview" --train-only `
  --epochs 1 --steps 2 --batch 1 --patch 64 --run runs/m15_smoke

& $py -m sirlimax infer --source "$d/source_bin8.fits" `
  --checkpoint runs/m15_smoke/last.pt --output runs/m15_smoke/enhanced.png `
  --baseline runs/m15_smoke/baseline.png

& $py -m sirlimax export-onnx --checkpoint runs/m15_smoke/last.pt `
  --output runs/m15_smoke/sirlimax.onnx
```

`stack-rgb` 适用于 M15 这种**分 R/G/B 滤镜拍摄的单色亮场**与匹配主校准帧，不用于 Seestar 的 Bayer 单帧。如果已有 Seestar 线性叠加 FITS 或 Siril 导出的线性叠加结果，直接从 `prepare` 开始。源 FITS 可以是单色二维图像或轴顺序为 `(3, H, W)` 的 RGB 数据；参考图需为三通道 8/16-bit sRGB。已经对齐且尺寸相同的配对可不传 `--align`。

`--train-only` 仅用于没有独立验证集时检查流程，M15 的两步训练不代表成片质量。收齐多组数据后，用独立天区正式训练，例如（先生成对应目录）：

```powershell
& $py -m sirlimax train --train datasets/pairs/M15 datasets/pairs/M45 `
  --val datasets/pairs/M42 --run runs/heldout --device auto
```

同一天区的不同夜晚、裁切或不同设备版本应使用相同的 `--field`，不能跨训练集与验证集。训练输出 `last.pt` 和 `metrics.jsonl`；提供验证集后，还会按训练目标对应的验证损失保存 `best.pt`、记录固定后期基线的 `baseline_val_mae`。除误差外，检查暗星、淡星云和背景假结构；公开数据不能代替独立的 Seestar 验证集。

## 训练配置

在 [`configs/train.toml`](configs/train.toml) 里集中设置训练数据、验证模式、输出目录、轮数、步数、批大小、图块大小、学习率和设备。示例引用上面的 M15 配对，使用 `train_only = true`，不产生独立验证指标。

```powershell
& $py -m sirlimax train --config configs/train.toml
```

优先级是 **命令行 > TOML > 内置默认值**。例如改用 12 轮并写入新目录：

```powershell
& $py -m sirlimax train --config configs/train.toml --epochs 12 --run runs/m15_config_12
```

TOML 中的相对路径以配置文件所在目录为基准，命令行路径仍以当前目录为基准。不传 `--config` 时原有命令可照常使用。正式训练时删除 `train_only = true`，再设置 `val = ["../datasets/pairs/M42"]` 等独立天区的配对目录。

### 续训与原尺寸推理

用 `--resume`（或 TOML 的 `resume` 路径）加载已有 `last.pt`，并为新权重指定一个尚不存在的运行目录：

```powershell
& $py -m sirlimax train --config configs/train.toml --resume output/m15_24epochs/last.pt `
  --epochs 4 --lr 0.0001 --run output/m15_finetune
```

`--epochs` 是在已有轮数上**再训多少轮**。新权重会保存 AdamW 状态，续训会恢复该状态；如果显式给出 `--lr` 或在 TOML 中设置 `lr`，则使用指定学习率。旧版只保存网络权重，加载时会提示重新初始化 AdamW。新目录的 `metrics.jsonl` 只记录本次运行的轮次。

新版从头训练时使用带软过渡的有界残差，避免在网络后逐通道硬截断；`gradient_weight`（`--gradient-weight`，默认 `0.2`）控制对两个尺度 RGB 渐变的约束，`0` 只保留像素 MAE。旧权重仍用原来的映射推理和续训；要使用新映射，开始一次不带 `--resume` 的训练。

要保留原始像素尺寸，叠加时用 `stack-rgb --bin 1`，配对时不要传 `--max-side`，并在原尺寸配对上裁块训练。`infer` 分块处理线性叠加 FITS，输出与该输入同尺寸。

成片会补回源图紧凑星点中被模型削弱的局部高频对比，并从缺失的外侧覆盖边界向内渐隐。它不替换模型的背景调整，不填补未观测区域，也不能保证测光精度。`--baseline` 应用相同的覆盖渐隐，便于与网络成片对照。

## 部署与验证

ONNX 文件只包含网络，输入为固定大小的 `NCHW float32` 六通道图块，由线性压缩 RGB 和基础 sRGB 各三通道组成。导出的 JSON 记录通道顺序、图块和重叠边距，以及整图后处理版本。Rust 接入时应复现 [`preprocess`](sirlimax/images.py) 的整图预处理，并在拼接后应用 [`postprocess`](sirlimax/postprocess.py) 的星点保护和覆盖渐隐；这些操作不在 ONNX 图中。

```powershell
& $py -m unittest discover -s tests -v
```

## 已发布的 M15 检查点

[`models/m15-soft-tone-v2.pt`](models/m15-soft-tone-v2.pt) 是原尺寸 M15 的第 32 轮 PyTorch 检查点（24 轮训练 + 8 轮微调），包含模型权重和 AdamW 状态，可用于 `infer` 或 `train --resume`。训练数据来自 [Moana Project 的 M15 亮场与同源成片](https://erellaz.com/moana/open-datasets/m15/)，按 [Moana Project 数据条款](https://erellaz.com/moana/open-datasets/)署名。它只在 M15 上训练和检查，不是经过独立 Seestar 验证的通用模型。

有原尺寸线性叠加 FITS 后可直接推理，例如：

```powershell
& $py -m sirlimax infer --source output/m15_fullres/source.fits `
  --checkpoint models/m15-soft-tone-v2.pt --output output/m15-published.png
```

## LBN 777 小鹰星云叠加对照

[`res/lbn777/`](res/lbn777/) 的 `light.fits` 与 `truth.fits` 使用同一批 131 张 RGB 亮场和相同配准。`light` 只叠加亮场，`truth` 先用 120 秒主暗场和 RGB 主平场校准。FITS 是原尺寸线性结果，PNG 仅供预览。四个文件由 Git LFS 管理，可用 `git lfs pull --include="res/lbn777/*"` 下载。

原始素材：[Moana Project — Baby Eagle](https://erellaz.com/moana/open-datasets/baby-eagle/)，署名 **Moana Project**，原数据许可 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。本仓库发布的是重新配准、叠加的结果，不含原始素材。

## M8 礁湖星云叠加对照

[`res/m8_t1p1/`](res/m8_t1p1/) 发布 T1P1 单视场的 `light.fits` 和 `truth.fits`，以及对应 PNG 预览。两套结果使用同一批 54 张 RGB 亮场和相同配准，不混入 L 滤镜数据。`truth` 使用 120 秒主暗场和 RGB 主平场校准；FITS 保留 4656×3520 的线性数据。用 `git lfs pull --include="res/m8_t1p1/*"` 下载四个文件。

原始素材：[Moana Project — Lagoon Nebula](https://erellaz.com/moana/open-datasets/lagoon-nebula/)，署名 **Moana Project**，原数据许可 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。这里发布的是重新配准、叠加的单视场结果，不是作者的拼接成片，也不含原始素材。

## 玫瑰星云叠加对照

[`res/rosette_p1/`](res/rosette_p1/) 的 `light.fits` 和 `truth.fits` 来自 P1 的 61 张 RGB 亮场（每张 300 秒），不混入窄带数据。两套结果使用相同配准；`truth` 额外使用 300 秒主暗场和 RGB 主平场校准。FITS 保留 4656×3520 的线性数据，PNG 仅供预览。用 `git lfs pull --include="res/rosette_p1/*"` 下载四个文件。

原始素材：[Moana Project — Rosette nebula](https://erellaz.com/moana/open-datasets/rosette-nebula/)，署名 **Moana Project**，原数据许可 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。本仓库只发布重新配准、叠加的结果，不含原始素材。

## NGC 7000 北美星云叠加对照

[`res/ngc7000/`](res/ngc7000/) 发布 Cygnus Wall 视场的短曝光 `light.fits`、深曝光 `truth.fits` 及对应 PNG 预览。`light` 共 45 分钟，SII、Hα、OIII 各取 3 张 300 秒亮场直接叠加；`truth` 用相同的配准参考，将两包共 282 张亮场经 300 秒主暗场和 SHO 主平场校准后叠加，累计 23 小时 30 分钟。两个 4656×3520 的线性 FITS 通道顺序为 SII、Hα、OIII，不是自然色 RGB。用 `git lfs pull --include="res/ngc7000/*"` 下载四个文件。

原始素材：[Moana Project — NGC 7000](https://erellaz.com/moana/open-datasets/ngc-7000/)，署名 **Moana Project**，原数据许可 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。本仓库只发布重新配准、叠加的结果，不含原始素材。

## 数据与许可

[下载清单](deep_sky_downloads.md)和 [CSV 索引](deep_sky_pairs.csv)记录了亮场包、同源成片与来源。代码使用 [MIT](LICENSE) 许可；第三方照片、亮场和校准数据不受本项目许可证授权，按各来源条款核对训练与发布权限。除上文点名的模型外，不提交原始数据、权重或 `output/`、`runs/` 下的试验产物。
