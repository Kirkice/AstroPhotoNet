# SirliMax-ResNet

深空摄影的配对后期训练工具。输入是**线性叠加 FITS**，训练目标是**同一批亮场制作的后期成片**。小型残差 U-Net 同时读取压缩后的线性 RGB 和固定拉伸生成的基础成片，只预测相对于基础成片的修正量。

模型输出是用于观看的 sRGB，不是测光数据，也不替代暗场、平场或亮场叠加。请保留原始线性 FITS。

## 本机训练工作台

先安装 Git LFS，在仓库根目录运行 `git lfs install` 和 `git lfs pull --include="res/denoise/**"`，获取 12 组配对 PNG。激活 `.venv`，运行 `python -m sirlimax web`，打开 <http://127.0.0.1:8765/>。无需安装 Node.js。默认扫描 `res/denoise` 中的 `light.png` / `truth.png`，从 `configs/denoise.toml` 读取初始分组和参数。可用 `--data-root`、`--config`、`--runs`、`--port` 更换目录、配置或端口。添加数据后重启服务即可重新扫描。

在「工作流」中，点「配置数据集」选择训练与验证天体，点缩略图查看配对。筛选器只改变显示，不改变分组。在裁块、模型和训练节点直接编辑下一次实验的参数。连线表示固定训练流程，拖动节点标题可调整布局，拖动空白平移，滚轮缩放，按 F 适应画布。手机上按节点顺序显示。

右侧预览与损失来自已记录的实验，不会因修改参数而改变。每次只运行一个实验。训练监控显示实时步数、每轮损失与 MAE、可切换轮次的验证裁块和日志。关闭浏览器不影响训练；停止任务或用 Ctrl+C 退出服务会丢弃未完成的一轮。已保存 `last.pt` 的网页实验可从历史记录追加轮数。实验参数、状态和日志在输出目录的 `.web/` 中。

## 联合恢复：全图色调、星云渐变与星点

`joint` 在一个模型内联合训练背景、星云、星点三个残差分支。输入为 RGB、只由 `light` 计算的三张软蒙版、全图缩略图对应位置的 RGB（含整场平均色）。共享多尺度编码器使用 NAF 风格的门控卷积。网络可修正传统蒙版权重，按像素融合后再限制输出范围。不需要单独跑 `fuse`，不能用旧 `full`、单专家或 FITS 权重续训。

```powershell
python -m sirlimax web --config configs/joint.toml
# 或直接使用 CLI，首次生成蒙版需要额外内存、时间和可写的数据目录
python -m sirlimax train-png --config configs/joint.toml
python -m sirlimax train-png --config configs/joint.toml --resume runs/joint-rgb/last.pt --epochs 10
python -m sirlimax denoise --task joint --checkpoint runs/joint-rgb/best.pt --source res/denoise/M45/RGB/light.png --output output/M45-joint.png
python -m sirlimax evaluate-png --task joint --checkpoint runs/joint-rgb/best.pt --pairs res/denoise/M45/RGB res/lbn777 --output output/joint-test.json
```

`configs/joint.toml` 使用宽度 32、512 像素裁块、batch 1。原有五个 RGB 训练天区外，M8、玫瑰星云是同曝光校准对，不代表更长曝光。M78 用于固定裁块选模；M45、小鹰星云留作全图测试。不要将 `res/ngc7000`（SHO）混入 RGB。自备窄带数据请按 `天区/SHO` 放置。显存不足可在新实验中下调裁块尺寸。

损失在融合结果上比较亮度、色度、星点对比度和 8/32/128 像素尺度的 RGB 均值与斜率（`low_freq_weight`）；另在压缩前惩罚相对参考图的暗部和亮部越界。`val_low_freq` 和 `val_clipping` 越小越好，后者是越界损失而非像素比例。不同损失定义的 `val_loss` 不宜直接比较。

`joint` 的 `star_weight` 同时控制星核局部形状（`val_star_shape`）和扣除周边背景后的星点亮度（`val_star_aperture`）。根据参考图噪声和输入的星点蒙版筛选候选，降低孤立噪点的影响；弱星获得额外权重，变暗比同幅度变亮受罚更重。旧版联合模型可直接续训，保留轮次和优化器状态，从新损失的第一轮重新选优并计算早停。建议用新的 `--run` 保留旧版最佳权重。全图报告的 `star_contrast_mae` 仍是旧对照指标，并非新损失或真实恒星计数。

全图评估会拒绝训练或验证天区。对旧模型改用 `--task full` 和对应权重，同一批测试图分别比较输入和预测相对 `truth` 的 MAE、PSNR、低频色差、渐变误差、误剪切通道比例与星点对比度误差。PSNR 越高越好，其他误差越低越好。完全一致的 PSNR、无参考星点的星点误差及无相邻块的梯度误差记为 `null`。这些指标针对已拉伸 PNG，不是线性测光结果。

## 分层专家训练与融合

在工作台选择训练任务。默认 `full` 仍是三通道整图降噪；已有整图权重和实验可继续使用。另三种任务分别训练独立权重，输入为原始 RGB 加一张软蒙版，不是分解后的图层。一次训练一个任务，使用不同的实验名。先试 `sky` 即可，不必等齐三个模型。

| 任务 | 重点 |
|---|---|
| `sky` · SkyClean | 背景亮度与杂色，限制对非背景区域的改动 |
| `nebula` · NebulaRestore | 弥散区域的多尺度结构、梯度与颜色 |
| `stars` · StarRestore | 局部星点亮度、中心位置与对比度，不是缩星或反卷积 |

支持原生 BF16 的 CUDA 显卡在专家训练前向计算时自动用混合精度；损失、验证和推理使用 FP32。CPU、MPS 和整图训练保留原精度。`metrics.jsonl` 记录各项损失和蒙版覆盖率，星点亮度和位置约束仅为拉伸图像上的局部估计，不是测光结果。

仅 `light.png` 参与蒙版生成，`truth.png` 用作监督。首次训练会在每组数据下生成 `masks/`，三个任务共享；输入或蒙版版本变化后自动重建。数据目录需可写，缓存不进 Git。裁块、翻转和旋转与图像同步。RGB 与 SHO 分开训练，L 不用于训练。沿用默认的五组 RGB 训练数据和 M78 验证，保留 M45 独立测试。

```bash
# 可选：预生成或强制刷新指定组的蒙版
python -m sirlimax masks res/denoise/M16/RGB res/denoise/M78 --refresh

# 每条命令独立运行；按实验选择合适的显存和训练规模
python -m sirlimax train-png --config configs/denoise.toml --task sky --run runs/sky
python -m sirlimax train-png --config configs/denoise.toml --task nebula --run runs/nebula --width 32 --lr 0.0001
python -m sirlimax train-png --config configs/denoise.toml --task stars --run runs/stars --patch 128

# 续训使用同一任务、数据和模型设置
python -m sirlimax train-png --config configs/denoise.toml --task sky --run runs/sky --resume runs/sky/last.pt --epochs 10

# 可只提供一个模型；强度取 0 到 1，提供权重时默认为 1
python -m sirlimax fuse --source res/denoise/M45/RGB/light.png --output output/M45-fused.png --sky runs/sky/best.pt --sky-strength 0.85 --nebula runs/nebula/best.pt --nebula-strength 0.7 --stars runs/stars/best.pt --stars-strength 0.25
```

工作台的融合面板可选择当前实验目录下的专家 `best.pt`，比较输入与结果并下载 16 位 PNG。使用与训练一致的滤镜类型。切换前请下载需要保留的结果，工作台只保存最近一次融合。每个专家读取同一原图，预测的 RGB 修正量按对应蒙版与滑块强度加权后相加，不重复套用蒙版。强度全为零时输出保持原图像素。不同任务的训练损失不可直接比较，评估时请用相同天体、相同裁块与整图基准比较，并检查暗星和微弱星云。

## 图层分解（无需训练）

在工作台打开「图层分解」，选择天体和 `light.png` 或 `truth.png`。预览先将长边缩至最多 1200 像素再分解，支持灰度、RGB 和 SHO。分辨率会影响星点尺度，检查细小结构时请导出原尺寸结果：

```bash
python -m sirlimax decompose --source res/denoise/M16/RGB/truth.png --output output/M16-layers
```

输出目录必须不存在。导出 16 位 PNG：`source`、星点 `stars`、星云候选 `nebula`、背景 `sky`、对应的 `star_mask`、`nebula_mask`、`sky_mask`、重建 `reconstruction`、绝对误差放大一百万倍的 `error`。灰度输入按相同的三个通道保存，蒙版为单通道。三张图层直接相加，不要再乘一次蒙版。最大与平均绝对误差按 0–1 浮点值在编码前计算；分别量化后再叠加可能相差约一个灰阶。

算法先估算局部星点下方的信号，提取紧凑亮源，再估计大尺度天空背景，将高于背景的弥散信号分到星云候选层。三层均非负。暗尘埃可以在星云蒙版中标出，但吸收造成的减光不是正的发射信号，仍体现在背景或星云亮度的下降中。

星点层也收集穿过亮核的双侧衍射星芒，以及多个方向共有的近圆形光晕。边缘亮星、单侧星芒或与反射星云重叠的光晕可能分离不全。过曝处的底色只能根据周围估计，不能恢复被遮挡的真实细节。

这是已拉伸图像上的信号估计，不是线性测光或无星真值。蒙版表示算法的软权重，星云候选也可能包含光晕或背景梯度。重建误差小不代表分层准确；请放大检查暗星、亮星边缘和微弱弥散区域。结果不会自动加入训练集。

## RGB PNG 降噪（独立于 FITS 后期）

激活下方的虚拟环境后，在仓库根目录运行。`train-png` 直接读取已配准、同尺寸的 `light.png` / `truth.png`（8 或 16 位 RGB），不需要 `prepare`。输入为已拉伸的图像，不是线性测光数据。三通道残差 U-Net 从原图开始学习修正，不能和六通道 FITS 权重互换。

```bash
python -m sirlimax train-png --config configs/denoise.toml
# 中断后从上一轮继续，--epochs 是追加轮数
python -m sirlimax train-png --config configs/denoise.toml --resume runs/denoise-rgb/last.pt --epochs 10
# 使用验证损失最低的权重处理独立测试图
python -m sirlimax denoise --checkpoint runs/denoise-rgb/best.pt \
  --source res/denoise/M45/RGB/light.png --output output/M45.png
```

`configs/denoise.toml` 的路径相对于配置文件，命令行路径相对于当前目录。WizardNebula、TheWing、M27、M16、M20 的 RGB 用于训练，M78 验证，M45 不参与选模。`目标/RGB`、`目标/SHO`、`目标/L` 以父目录名作为天体 ID，其余用配对目录名；同一天体不得跨训练与验证集。不要混入窄带、灰度或未对齐的图像。大图裁块避开四边各 10%，以减轻配准黑边影响。

[`res/denoise/`](res/denoise/) 的原始数据来自 **Moana Project**（[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)）：[Wizard Nebula](https://erellaz.com/moana/open-datasets/wizard-nebula/)、[The Wing](https://erellaz.com/moana/open-datasets/the-wing/)、[M78](https://erellaz.com/moana/open-datasets/m78/)、[M27](https://erellaz.com/moana/open-datasets/m27/)、[M16](https://erellaz.com/moana/open-datasets/m16/)、[M20](https://erellaz.com/moana/open-datasets/trifid-nebula/)、[Tadpole](https://erellaz.com/moana/open-datasets/tadpole/)、[M45](https://erellaz.com/moana/open-datasets/m45/)。这里发布的是重新配准、叠加和拉伸后的 PNG，不含原始帧。`light.png` 为短曝光亮场叠加，`truth.png` 为校准后的长曝光参考图。

训练使用随机裁块、同步旋转和翻转。总损失为亮度 MAE + `chroma_weight` × 色差 MAE（R−Y、B−Y）+ `star_weight` × 参考图局部亮峰周围的亮度对比度误差。星点约束是近似方法，不保证测光保真。验证固定取样，`patience` 轮未改善就早停（0 关闭）。

每轮刷新 `curves.png`、`preview.png`、`metrics.jsonl` 和 `last.pt`，改善时更新 `best.pt`。`previews/0001/` 等目录保存固定验证裁块的四张 16 位图：原图、预测、参考、残差（中灰表示无变化，差值放大 4 倍）。比较 `val_mae` 与未处理的 `baseline_val_mae`，越小越好。续训保留历史最优成绩、AdamW 状态和采样轮次，保持数据、图块、种子、网络宽度与损失权重不变。另开实验请用 `--run` 指定新目录。

## 安装与 GPU 加速

训练和推理默认使用 `--device auto`，按 CUDA → MPS → CPU 的顺序选择可用设备。启动时会打印实际使用的设备。可用 `--device cpu` 强制使用 CPU。

### macOS（Apple Silicon）

在仓库根目录使用原生 arm64 Python 3.12 创建环境。已有 `.venv` 时只需激活：

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[onnx]'
python -c "import torch; print(torch.__version__, torch.backends.mps.is_available())"
```

检查结果为 `True` 时可用 `--device mps` 指定 Apple GPU。已有线性叠加 FITS 时，无需训练即可使用随仓库提供的权重（将 `source.fits` 换成实际路径）：

```bash
python -m sirlimax infer --source source.fits --checkpoint models/m15-soft-tone-v2.pt \
  --output output/enhanced.png --baseline output/baseline.png --device mps
```

准备好配对数据后，可用 `python -m sirlimax train --config configs/train.toml` 训练。

### Windows（NVIDIA RTX）

Windows PowerShell，在仓库根目录运行。已有 `.venv` 时可跳过创建；更新项目后重新安装依赖：

```powershell
python -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -e '.[onnx]'
& $py -m sirlimax --help
```

需要 Python 3.10 或更新版本。`[onnx]` 提供 ONNX 导出和运行时验证依赖；只训练或使用 PyTorch 推理时可改为 `-e .`。

训练和推理支持 NVIDIA RTX 的 **PyTorch/CUDA** 加速，无需 RTXNS 或 Slang。`--device cuda` 显式要求使用 NVIDIA GPU。若新环境检测不到 CUDA，按 [PyTorch 安装指南](https://pytorch.org/get-started/locally/)给同一环境安装与显卡驱动兼容的 CUDA 版 PyTorch，然后检查：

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

[`res/lbn777/`](res/lbn777/) 的 `light.png` 与 `truth.png` 使用同一批 131 张 RGB 亮场和相同配准。`light` 只叠加亮场，`truth` 先用 120 秒主暗场和 RGB 主平场校准。用 `git lfs pull --include="res/lbn777/*.png"` 下载两张预览图。

原始素材：[Moana Project — Baby Eagle](https://erellaz.com/moana/open-datasets/baby-eagle/)，署名 **Moana Project**，原数据许可 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。本仓库发布的是重新配准、叠加的结果，不含原始素材。

## M8 礁湖星云叠加对照

[`res/m8_t1p1/`](res/m8_t1p1/) 的 `light.png` 和 `truth.png` 使用 T1P1 单视场的同一批 54 张 RGB 亮场和相同配准，不混入 L 滤镜数据。`truth` 使用 120 秒主暗场和 RGB 主平场校准。用 `git lfs pull --include="res/m8_t1p1/*.png"` 下载两张预览图。

原始素材：[Moana Project — Lagoon Nebula](https://erellaz.com/moana/open-datasets/lagoon-nebula/)，署名 **Moana Project**，原数据许可 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。这里发布的是重新配准、叠加的单视场结果，不是作者的拼接成片，也不含原始素材。

## 玫瑰星云叠加对照

[`res/rosette_p1/`](res/rosette_p1/) 的 `light.png` 和 `truth.png` 来自 P1 的 61 张 RGB 亮场（每张 300 秒），不混入窄带数据。两套结果使用相同配准；`truth` 额外使用 300 秒主暗场和 RGB 主平场校准。用 `git lfs pull --include="res/rosette_p1/*.png"` 下载两张预览图。

原始素材：[Moana Project — Rosette nebula](https://erellaz.com/moana/open-datasets/rosette-nebula/)，署名 **Moana Project**，原数据许可 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。本仓库只发布重新配准、叠加的结果，不含原始素材。

## NGC 7000 北美星云叠加对照

[`res/ngc7000/`](res/ngc7000/) 发布 Cygnus Wall 视场的短曝光 `light.png` 和深曝光 `truth.png` 预览。`light` 共 45 分钟，SII、Hα、OIII 各取 3 张 300 秒亮场直接叠加；`truth` 用相同的配准参考，将两包共 282 张亮场经 300 秒主暗场和 SHO 主平场校准后叠加，累计 23 小时 30 分钟。通道顺序为 SII、Hα、OIII，不是自然色 RGB。用 `git lfs pull --include="res/ngc7000/*.png"` 下载两张预览图。

原始素材：[Moana Project — NGC 7000](https://erellaz.com/moana/open-datasets/ngc-7000/)，署名 **Moana Project**，原数据许可 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。本仓库只发布重新配准、叠加的结果，不含原始素材。

## 数据与许可

[下载清单](deep_sky_downloads.md)和 [CSV 索引](deep_sky_pairs.csv)记录了亮场包、同源成片与来源。代码使用 [MIT](LICENSE) 许可；第三方照片、亮场和校准数据不受本项目许可证授权，按各来源条款核对训练与发布权限。除上文点名的模型外，不提交原始数据、权重或 `output/`、`runs/` 下的试验产物。
