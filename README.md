<div align="center">

<img src="astrophotonet/static/logo.svg" alt="" width="96" height="96" />

# AstroPhotoNet

**简体中文** &nbsp; | &nbsp; [English](README.en.md)

**深空摄影的图像恢复、星点保护与全分辨率评估**

Deep-sky image restoration · Stellar profile preservation · Full-resolution diagnostics

[快速开始](#快速开始) · [模型与权重](#模型与权重) · [实测结果](#实测结果) · [训练工作台](#训练工作台) · [图像诊断](#图像诊断) · [数据与许可](#数据与许可)

</div>

[![实拍星场全图对照：左侧是输入，右侧是 AstroPhotoNet V4 输出](assets/v4/8567-overview.png)](assets/v4/8567-overview.png)

*同一幅实拍星场，左为输入，右为 V4 第 191 轮输出。两侧使用相同的显示尺度，未分别调整黑场或对比度。点击查看大图。*

AstroPhotoNet 从一张已经叠加的深空照片出发，学习天空背景、弥散星云和恒星各自需要的修正。它将全图色调与局部细节分开处理，并在原始分辨率上检查暗星是否丢失、星核是否变形、微弱云气是否出现断层。

**如果你使用 Seestar，先从 RGB PNG 开始。** 导出一张已拉伸的叠加图，使用仓库提供的 V4 权重即可出图。无需准备参考成片，也无需下载训练集。线性 FITS 有单独的[处理流程](#线性-fits)。

> [!IMPORTANT]
> 这里的目标是摄影成片。模型输出不能替代暗场与平场校准，也不能用作线性测光数据。请保留原始曝光和线性叠加文件，尤其是需要判断暗弱结构真实性时。

## 快速开始

### 1. 获取代码

需要 **Python 3.10+** 和 Git。仅做推理时，可以跳过大体积训练素材。以下是 PowerShell 命令：

```powershell
$env:GIT_LFS_SKIP_SMUDGE = '1'
git clone https://github.com/Kirkice/AstroPhotoNet.git
Remove-Item Env:GIT_LFS_SKIP_SMUDGE
cd AstroPhotoNet
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

<details>
<summary>Linux / macOS</summary>

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/Kirkice/AstroPhotoNet.git
cd AstroPhotoNet
python3 -m venv .venv
source .venv/bin/activate
```

Apple Silicon 建议使用原生 arm64 Python 环境。

</details>

### 2. 安装并选择设备

如需 NVIDIA RTX 加速，先按 [PyTorch 官方安装指南](https://pytorch.org/get-started/locally/)在当前环境安装与驱动兼容的 CUDA 版本。然后在仓库根目录运行：

```bash
python -m pip install -e .
astrophotonet --help
python -c "import torch; print('PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available(), 'MPS:', torch.backends.mps.is_available())"
```

`astrophotonet` 与 `python -m astrophotonet` 等价。默认设备选择顺序为 **CUDA → MPS → CPU**；可用 `--device cuda`、`--device mps` 或 `--device cpu` 显式指定。FITS 校准、配准与叠加在 CPU 上完成。

### 3. 生成第一张成片

将输入保存为 `light.png`，使用已拉伸、无透明通道的 8 位或 16 位 RGB 图像。

```bash
astrophotonet denoise --task joint --checkpoint models/joint-asinh-v4-191.pt --source light.png --output output/result.png
```

输出为**原尺寸 16 位 RGB PNG**。推理采用重叠分块，默认 `--tile 512 --halo 96`。显存不足时可尝试 `--tile 384 --halo 96`。两者都须为 8 的倍数，且 `tile > 2 × halo`。减小分块不改变输出分辨率。

<details>
<summary>没有自己的素材？仅下载一组 LBN 777 测试图</summary>

安装 [Git LFS](https://git-lfs.com/) 后运行：

```bash
git lfs install
git lfs pull --include="res/lbn777/*.png"
astrophotonet denoise --task joint --checkpoint models/joint-asinh-v4-191.pt --source res/lbn777/light.png --output output/lbn777-v4.png
```

同时打开 `light.png`、输出图与 `truth.png`。这组参考图来自传统校准叠加，适合检查降噪与暗部保留之间的取舍，并非人工精修的风格目标。

</details>

## 模型与权重

| 路线 | 输入与命令 | 权重状态 | 适用场景 |
|---|---|---|---|
| **V4 · Joint** | 已拉伸 RGB · `denoise --task joint` | [第 191 轮](models/joint-asinh-v4-191.pt) | 首次出图、固定基线、原尺寸对照 |
| **V6.5 · AstroPhotoNet** | 已拉伸 RGB · `denoise --task v6` | [55 组微调 · 第 8 轮](models/v6-nebula-55-epoch8.pt) | 星云分区保护、暗星恢复与渐变诊断 |
| V5 · AstroFusion | 已拉伸 RGB · `denoise --task v5` | 需自行训练 | 分离研究图像恢复与风格调整 |
| **M15 · FITS** | 线性叠加 FITS · `infer` | [第 32 轮](models/m15-soft-tone-v2.pt) | 线性输入流程与 ONNX 部署验证 |

V6.5 可以直接加载 V4 权重，新增分支以零修正启动。**加载成功不代表这些分支已经学会增强**。迁移不改变输入类型，FITS 与 RGB PNG 权重不能互换。旧版 V6、V6.4 和更名前的 V6.5 检查点仍可读取。

直接使用分区保护模型（10 轮微调中验证损失最低的普通权重）：

```bash
astrophotonet denoise --task v6 --checkpoint models/v6-nebula-55-epoch8.pt --source light.png --output output/v6.png
```

### V8 · 分层神经超分（实验脚本）

只运行 V4～V7.2 或 AstroSR **不需要下载扩散模型**。V8 从仓库根目录运行 [render.py](runs/rosette-sr/render.py)，不在 Studio 或安装包内。需要 NVIDIA CUDA，以下配置在 Windows、Python 3.10、RTX 4070 上实测。

| V8 必需组件 | 本地位置 | 获取方式 |
|---|---|---|
| V7.1 检查点（含 V6.5 主干和场景参数） | `runs/v71-55x30/best.pt` | 未随仓库提供，约 3.5 MiB。放入已有的 V7.1 检查点或按下方命令训练。不要直接改名使用 V6.5 权重。 |
| OSEDiff 通用超分适配器（非人脸版） | [osediff.pkl](runs/rosette-sr/weights/osediff.pkl) | **已随 Git 提供**，20,072,053 字节。不能单独推理。 |
| [Stable Diffusion 2.1 Base](https://huggingface.co/Manojb/stable-diffusion-2-1-base) | `runs/rosette-sr/weights/sd/` | 单独下载约 2.4 GiB 的 FP16 权重及配置，保留原目录结构。 |
| V7.2 ISP | [astrophoto_isp/](astrophoto_isp/) | 随源码提供，无额外权重，无需安装 Siril。 |

V8 先恢复并分层。星点只做双三次插值；星云先经 V7.1、V7.2，再由 OSEDiff 生成一次；背景独立生成一次，按 15% 生成结果与 85% 插值结果混合。两路共用同一份模型。脚本使用手写提示词，不需要 RAM、DAPE、Real-ESRGAN、SDXL 或 ControlNet。生成的纹理不代表真实观测。

**安装并下载底模**：在已激活的项目虚拟环境中执行。若已有匹配的 CUDA 版 PyTorch 和 torchvision，可跳过第一行。下载命令需要联网；推理脚本只读取本地文件。

```powershell
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -e .
python -m pip install diffusers==0.33.1 transformers==4.49.0 accelerate==1.5.2 peft==0.14.0 huggingface-hub==0.29.3 tokenizers==0.21.1 safetensors==0.8.0 Pillow scipy
huggingface-cli download Manojb/stable-diffusion-2-1-base --revision 0094d483a120f3f33dafbd187ea4aa60d10de75c --local-dir runs/rosette-sr/weights/sd --include "scheduler/scheduler_config.json" "tokenizer/*.json" "tokenizer/merges.txt" "text_encoder/config.json" "text_encoder/model.fp16.safetensors" "unet/config.json" "unet/diffusion_pytorch_model.fp16.safetensors" "vae/config.json" "vae/diffusion_pytorch_model.fp16.safetensors"
```

**训练或放入 V7.1 权重**：已有 `best.pt` 则跳过。示例路径换成自己的 RGB 配对目录，每组含对齐的 `light.png` 和 `truth.png`。验证天区不得出现在本轮或主干训练集中。示例用于生成兼容检查点，不复现实验权重。

```powershell
astrophotonet train-v7 --task v7.1 --checkpoint models/v6-nebula-55-epoch8.pt --train pairs/field-a pairs/field-b --val pairs/field-c --run runs/v71-55x30
```

**推理**：替换输入路径和末尾的天体描述。输出为 `runs/v8/<输入父目录名>/<输入文件名不含扩展名>/merged.png`（2×、16 位 RGB），同目录保存各层。相同输出路径会覆盖已有结果。

```powershell
python runs/rosette-sr/render.py sd --v8 "res/M42 猎户座大星云/light.png" "Orion Nebula"
```

<details>
<summary>V8.1 · SDXL + Canny ControlNet 分层超分（实验）</summary>

V8.1 沿用 V8 的 V7.1 权重、内置 ISP 和星点保护，星云和背景改用下方两份模型，不需要 SD 2.1 或 OSEDiff。输出到 `runs/v8.1/<输入父目录名>/<输入文件名不含扩展名>/merged.png`。生成的纹理不代表真实观测。

```powershell
python runs/rosette-sr/render.py xl --v8.1 "res/M45 昴星团 IMG_8555/light.png" "Pleiades, faint blue reflection nebula and fine wisps of interstellar dust"
```

单独的 `xl` 模式使用 [SDXL Base 1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) 和 [Canny ControlNet Small](https://huggingface.co/diffusers/controlnet-canny-sdxl-1.0-small)，合计约 6.8 GiB。它读取固定的 `runs/rosette-model-comparison/V7.2.png`，不是 V8 的星云分支。

```powershell
huggingface-cli download stabilityai/stable-diffusion-xl-base-1.0 --revision 462165984030d82259a11f4367a4eed129e94a7b --local-dir runs/rosette-sr/weights/xl --include "scheduler/scheduler_config.json" "tokenizer*/*.json" "tokenizer*/merges.txt" "text_encoder*/config.json" "text_encoder*/model.fp16.safetensors" "unet/config.json" "unet/diffusion_pytorch_model.fp16.safetensors" "vae/config.json" "vae/diffusion_pytorch_model.fp16.safetensors"
huggingface-cli download diffusers/controlnet-canny-sdxl-1.0-small --revision edd85f64c5f87dfb6d73762949d9daca16389518 --local-dir runs/rosette-sr/weights/control --include "config.json" "diffusion_pytorch_model.fp16.safetensors"
```

</details>

**来源与许可**：[OSEDiff，Rongyuan Wu 等](https://github.com/cswry/OSEDiff/tree/cdd3b7b04850fa9bb7faf8f2187edd279cc96507) 的 `preset/models/osediff.pkl` 未修改，按上游 [Apache 2.0](runs/rosette-sr/weights/LICENSE-2.0.txt) 提供，不适用本项目 MIT 许可。SHA-256：`94821389ce33e2bd314e6e782547b26fcff248715993ad9c754c06f7e6c27804`。各底模和 ControlNet 的使用与分发另须遵守对应模型卡中的 OpenRAIL++ 条款。

### V7.2 · 内置 ISP

在 Studio 的「推理与超分」选择 **V7.2 内置 ISP**。不需要安装 Siril、配置 PATH 或编译 C 代码。`--siril-profile` 和 `siril-pairs` 是处理方案与候选图命令，不再调用 Siril。

[AstroPhoto ISP](astrophoto_isp/__main__.py) 也可以单独使用，只需要 Python、NumPy 和 OpenCV。它直接处理传入图像，不运行神经网络或去星，建议传入去星图，输出为新建的 16 位 RGB PNG：

```bash
python -m astrophoto_isp diffuse.png output/processed.png --profile balanced
```

```bash
astrophotonet denoise --task v7.2 --checkpoint models/v6-nebula-55-epoch8.pt --source light.png --output output/v72.png --siril-profile balanced
```

V7.2 复用 V6.5 或 V7.1 权重。输入为已拉伸 RGB（两边至少 64 像素）。先做 V7.1 恢复与调色，再将去星图以 16 位 PNG 交给独立的 ISP 进程，按蒙版合回弥散修正。可追加 `--upscale 2 --quality pro` 在合成后超分。`--overall 0` 返回原图。算法移植自 Siril 0.99.11 的相关滤镜，反卷积单独实现，不保证与 Siril 1.4 的输出逐像素一致。四种预设：

- `balanced`：亮度自适应 Asinh、小波和轻度增色。
- `detail`：手动高斯 PSF、两次 RL 反卷积和小波。不是实测 PSF，请放大检查噪点和振铃。
- `color`：较强的 Asinh 与饱和度调整。
- `gradient`：一次多项式背景拟合，局部混合；满幅星云有误减云气的风险。

**生成和筛选训练参考图**（输出目录须不存在）：

```bash
astrophotonet siril-pairs --pairs "res/NGC 2237 玫瑰星云" "res/M45 昴星团" --checkpoint models/v6-nebula-55-epoch8.pt --output runs/review72
astrophotonet siril-pairs --select runs/review72 --pick 0001=balanced --pick 0002=v7.1 --output runs/picks72
astrophotonet train-v7 --task v7.1 --checkpoint models/v6-nebula-55-epoch8.pt --train runs/picks72/0001/rosette_p1/RGB --val runs/picks72/0002/m45/RGB --run runs/fit72
```

先看各编号的 `contact.png` 和原尺寸候选，再按实际选择改写 `--pick`。`review.json` 给出曝光截断比例、暗区高频残差、局部对比度、相对 V7.1 的星点峰值误差及同图排序；评分不是测光或审美真值。仅明确选中的候选会复制到新目录，不覆盖原数据。示例仅演示流程。独立工具不参与反向传播，训练的是 V7.1 参数预测器；用 `--task v7.1` 查看学习结果，选择 `v7.2` 会再应用一次内置 ISP。验证时另用独立天区和真实参考图检查泛化。

### V7.1 · 场景自适应

在 Studio 选择 **V7.1 场景自适应**，或运行：

```bash
astrophotonet denoise --task v7.1 --checkpoint models/v6-nebula-55-epoch8.pt --source light.png --output output/v71.png
```

V7.1 依据去星图的亮度分布、颜色差异和主体形状，按区域混合暖色云气拉伸、蓝色反射云增强和星系明暗结构增强。亮场减弱拉伸，新增高光平滑压缩；星团和不确定区域尽量保留 V6.5 的星点亮度。场景判断是图像启发式，不查星表，也不是已训练的天体分类器。

使用 V6.5 权重即可推理。若要单独训练，在下方 `train-v7` 命令中加 `--task v7.1` 并指定新目录。`evaluate-png` 同样使用 `--task v7.1`。V7 与 V7.1 的专用 ISP 权重不能混用。

### V7 · 暖调星云（方案 B）

使用 V6.5 权重即可单次出图。Studio 的「推理与超分」中选择 V7，上传 RGB PNG；命令行也接受 RGB JPG。默认输出保持原尺寸的 16 位 PNG。

```bash
astrophotonet denoise --task v7 --checkpoint models/v6-nebula-55-epoch8.pt --source light.png --output output/v7.png
```

V7 在 V6.5 恢复后分离星点，依据去星图的红色信号和背景亮度选择暖调强度，再拉伸云气、增强多尺度对比度、保护高光并合回星点。适合暗背景发射星云，不会把整幅反射星云统一染红。`--overall 0` 返回原图；`--nebula`、`--contrast`、`--color`、`--shrink` 等在 0–1 之间调节。若只需要恢复，选择 `--task v6`。

**初始效果来自方案 B 的规则参数，不是已训练的新权重。** 用同源、配准的 `light.png` 与精修 `truth.png` 训练场景参数预测器。主干冻结，每张图只恢复一次。训练与验证按天区分开，验证天区不能出现在主干或祖先训练集中。下例目录替换为自己的配对目录：

```bash
astrophotonet train-v7 --checkpoint models/v6-nebula-55-epoch8.pt --train pairs/field-a pairs/field-b --val pairs/field-c --run runs/v7-warm
```

新目录中的 `best.pt` 按固定采样像素的验证 RGB MAE 选择，`last.pt` 对应最后一轮。两者均包含主干和 ISP，可直接替换推理命令中的权重。使用 `evaluate-png --task v7` 在未见天区做整图评估。

## 实测结果

### 从全图回到单个星点

[![三组原像素局部：暗尘带、亮星与云气、微弱星场](assets/v4/8567-details.png)](assets/v4/8567-details.png)

*每格为同一位置的 480 × 272 像素裁剪。自上而下：暗尘带、亮星与云气、微弱星场。左侧输入，右侧 V4。*

在 `IMG_8567.jpg`（1289 × 1072）中，暗尘带裁剪区的灰度中位数从 52 升至 60，微弱星场从 29 降至 20。原图中可测的 4,735 颗星有 4,569 颗在成片中匹配成功（**96.49%**）。灰度按 0–255 的显示值统计，不能解释为信噪比或绝对通量变化。[查看星点轮廓分析](v5_analysis.md)

### 留出天区上的全图误差

V4 由 V3 第 164 轮继续训练，使用 31 组配对图像，以 M78 验证损失选择第 191 轮。下表为当次实验未参与选模的四张原尺寸图，指标是相对 `truth.png` 的归一化 RGB 平均绝对误差（MAE，越低越好）。粗体为每行最低值。

| 留出图像 | 未处理 Light | V3 · 164 | V4 · 191 |
|---|---:|---:|---:|
| Seestar · M45 第一组 | 0.074708 | **0.046817** | 0.048544 |
| Seestar · M45 第二组 | 0.047299 | 0.011538 | **0.010462** |
| Moana · M45 RGB | **0.021526** | 0.042784 | 0.039904 |
| Moana · LBN 777 | **0.029385** | 0.056870 | 0.053218 |

V4 在四张图中的三张优于 V3，但在两张 Moana 图上，未经模型处理的 Light 反而更接近参考图。四张图只覆盖两个天区。选择权重时，建议同时看原图、整图误差、星点轮廓与暗部渐变，避免把风格差异当作恢复能力。

## 成像架构

V6.5 保留 V4 的 NAF 风格残差 U-Net，将跨视场的一致性和局部恢复分开建模。推理时全图只编码一次；局部网络预测修正量，再在整幅图的坐标系中合成。

```mermaid
flowchart LR
    I[RGB 叠加图] --> G[全图场景编码]
    I --> P[星点、天空与弥散结构先验]
    P --> U[分块残差 U-Net]
    G -->|空间调制| U
    G --> C[Asinh 色调与 OKLab 调色]
    I --> C
    U --> E[天空 / 星云 / 恒星专家]
    U --> W[小波、对比度与星点修正]
    E --> S[原尺寸拼接与投影]
    W --> S
    S --> R[有界残差合成]
    C --> R
    R --> O[16 位 RGB PNG]
```

- **全局颜色**：从整图缩略图估计色调，并在 OKLab 空间调节明度与色彩，避免每个裁块独立决定曝光。
- **局部结构**：19 通道输入由原图、软蒙版、场景上下文与信号先验组成。参考成片只用于监督，推理不依赖 `truth.png`。
- **星点与渐变**：区分星核、星翼和弥散结构。P0 实验可在弱信号区域抑制小波新增的亮度跳变，并在软限制前直接惩罚越界修正。

[网络实现](astrophotonet/v6/model.py) · [原尺寸推理](astrophotonet/v6/inference.py) · [损失函数](astrophotonet/v6/losses.py) · [V6 实验设计](v6_plan.md)

## 训练工作台

**AstroPhotoNet Studio** 在本机完成训练、推理、对比和超分重建，无需 Node.js。若使用仓库配对数据，先获取 Git LFS 对象；下列命令会下载 `res/` 下的训练素材。

```bash
git lfs install
git lfs pull --include="res/**"
astrophotonet web --config configs/v6_adapter.toml --port 8877
```

打开 [127.0.0.1:8877](http://127.0.0.1:8877/)。已有权重时可直接从第三步开始。

1. **训练配置**：在节点画布中核对训练与验证天区、采样、损失、初始化权重和实验名。
2. **训练监控**：跟踪训练、验证、EMA 和保存进度。选择轮次，对比原图、预测、参考和残差。已保存的 Joint 或 V6 RGB 实验可直接转入推理。
3. **推理与超分**：拖入或选择自己的 8/16 位 RGB PNG（最大 128 MiB、4000 万像素）。选择权重、设备、分块和 V6 风格参数，再选择原尺寸或 1.5×、2×、3×、4× 超分。只需放大时选择「仅超分」。处理前只显示原图，完成后自动对比原图和输出。
4. **检查与导出**：处理完成后可在单图、滑动对比和并排视图中切换结果，按需加载原尺寸细节，分别下载推理与超分的 16 位 PNG。V4 和 V6.5 自动融合各分支；手动融合对照仅在训练配置选择独立专家时显示。

训练、融合和渲染共用一个任务槽。关闭浏览器不会停止任务；退出服务会中断任务。导入与结果保留在实验目录的 `.web/uploads/` 和 `.web/renders/` 中。请留意高倍率输出的磁盘占用。

如需从头训练 V4，将配置换成 [`configs/joint.toml`](configs/joint.toml)。不指定配置时，工作台默认载入的是独立 RGB 降噪任务，而非 V4。

## 配对数据与训练

### 数据契约

每组样本是一个目录，其中 `light.png` 和 `truth.png` 必须同尺寸、同方向、已配准。两者都应为已拉伸的 RGB 图像。首次分析会在数据目录中生成 `masks/` 缓存，因此目录需可写。

| 数据角色 | 内容 | 使用原则 |
|---|---|---|
| `light.png` | 亮场叠加图或设备实时叠加图 | 保留推理时实际会遇到的噪声和背景 |
| `truth.png` | 同视场校准叠加图或人工成片 | 记录曝光、校准与后期差异，避免标签含义混淆 |
| 天区 | 同一天体的不同曝光、裁切或拍摄版本 | 作为一个整体分组，不跨训练、验证与测试集 |

默认清单见 [`configs/rgb.toml`](configs/rgb.toml)。V6 可按配对可信度分级：A 使用完整监督；B 依据局部结构一致性降权；C 仅保留粗尺度与色调监督；D 通过 `exclude` 排除。TOML 中的相对路径以配置文件所在目录为基准，命令行路径以当前工作目录为基准。

### V6.5 训练路线

| 配置 | 更新范围 | 峰值学习率 | 输出目录 |
|---|---|---:|---|
| [Adapter](configs/v6_adapter.toml) | 冻结 V4，训练场景、空间与细节分支 | `5e-5` | `runs/v6-adapter/` |
| [Decoder](configs/v6_decoder.toml) | 仅末级解码器 | `1e-6` | `runs/v6-decoder/` |
| [Decoder2](configs/v6_decoder2.toml) | 末两级解码器 | `3e-6` | `runs/v6-decoder2/` |
| [P0](configs/v6_p0.toml) | 末两级解码器，启用渐变保护与梯度平衡 | `3e-6` | `runs/v6-p0/` |

P0 的 `nebula_weight` 监督无星区域内 5 与 17 像素窗口的亮度差，保留微弱亮纹和暗尘带。`slope_preserve = 1` 在高置信度星云和星点附近只抑制局部新增的对比度，背景沿用原降噪策略。旧权重沿用原有渲染；改变损失后请用 `--init-from` 开启新实验，不要直接续训或跨配置比较总损失。

先训练 Adapter。后三个配置是**独立的对照实验**，都从 Adapter 的 `best_ema.pt` 初始化，不需要逐个串行训练。以 P0 为例：

```bash
astrophotonet train-png --config configs/v6_adapter.toml
astrophotonet train-png --config configs/v6_p0.toml
astrophotonet denoise --task v6 --checkpoint runs/v6-p0/best_ema.pt --source light.png --preset natural --output output/p0.png
```

P0 使用 2、4、8、16、32、64、128 像素的 RGB 坡度监督。`balance_ratio = 0.2` 表示以低频项加权梯度范数的 20% 为调整目标，不是固定损失占比。训练以 `train_optimized_loss` 反传，验证与 EMA 选模使用固定权重。`wavelet_guard` 影响推理且随检查点保存；P0 的 `initial_validation` 已启用该机制。

### 检查点与续训

| 文件 | 用途 |
|---|---|
| `best.pt` | 验证损失最低的普通权重 |
| `best_ema.pt` | 独立选出的指数滑动平均权重，用于推理或新实验初始化，不含可续训的优化器状态 |
| `last.pt` | 恢复最近完成的一轮、AdamW、EMA、调度器和启用的梯度平衡状态 |
| `metrics.jsonl` | 逐轮损失、各天区指标、学习率和采样梯度范数 |

```bash
astrophotonet train-png --config configs/v6_p0.toml --resume runs/v6-p0/last.pt --epochs 5
```

`--epochs 5` 表示追加 5 轮。续训保持同一数据划分和训练目标；已结束的余弦周期不会自动重启。改变训练阶段或损失配置时，应使用 `--init-from` 和新的 `--run`。不同损失定义下的总分不能直接排名。

## 图像诊断

### 先评估留出天区

Adapter 以 M78 验证；Decoder、Decoder2 和 P0 使用 M78 与 M45 两个天区等权选模。三张 M45 在后者中合计占一半，**不能再用于独立测试**。以下示例使用 LBN 777，输出目录须为新路径。

```bash
astrophotonet compare-png --pairs res/lbn777 --model V4 models/joint-asinh-v4-191.pt --model Adapter runs/v6-adapter/best_ema.pt --model P0 runs/v6-p0/best_ema.pt --output output/holdout
```

查看 `report.md`、`report.json`、原尺寸 PNG 与同位置裁剪。建议按三个问题阅读结果：

1. 背景噪声下降时，微弱星云结构是否也被抹掉？
2. 暗星匹配率、质心偏移和 FWHM 是否稳定？亮星周围是否出现新的暗环？
3. 平滑区域是否新增亮度跳变、重复色带或颜色截断？先与输入 Light 对照，再与参考图比较。

### 再定位变化发生在哪一步

```bash
astrophotonet diagnose-png --checkpoint runs/v6-adapter/best_ema.pt --pairs res/denoise/M78 --output output/trace-m78
```

`diagnose-png` 可检查训练或验证图。它使用 `natural` 预设，记录色调、调色、RGB 投影、小波和软限制前后的图像。`report.json` 包含逐阶段增减的跳变数量、高频 Tanh 饱和率与暗部压缩比例。

| 文件 | 解读 |
|---|---|
| `jumps.png` | 红：新增；蓝：消除；黄：保留。按位置与方向匹配，显示时略微膨胀 |
| `gradient.png` | 参考图平滑区域的最大 RGB 坡度误差，达到 0.02 显示为白色 |
| `tanh95.png` / `shoulder.png` / `deep.png` | 高频增益绝对值达到 0.95、进入软限制、残差响应导数降至 0.1 以下的位置 |
| `*.npy` | 未裁剪的 HWC RGB float32 中间值；残差 PNG 仅供预览，以中灰为零、放大四倍 |

> 单张 4656 × 3520 的完整诊断可能占用约 2 GB 磁盘。建议一次只分析一个天区。跳变计数是定位线索，不等同于肉眼可见的断层数量。

## 其他工作流

<details>
<summary>图层分解、独立 RGB 降噪与离线放大</summary>

```bash
astrophotonet decompose --source light.png --output output/layers
astrophotonet superres --source light.png --scale 2 --quality pro --output output/upscaled.png
```

两条命令均不需要神经网络权重。分解会导出星点、星云候选、天空、软蒙版及重建误差。三个图层直接相加即可重建，不要再次乘以蒙版。重建误差低不等于物理分离准确。AstroSR 也可通过 `denoise --upscale 2` 接在恢复之后。

[`configs/denoise.toml`](configs/denoise.toml) 用于独立 `full` 模型。需要研究分区处理时，可通过 `masks` 生成软蒙版，分别训练 `sky`、`nebula`、`stars` 专家，最后用 `fuse` 按强度合成。各命令参数可用 `astrophotonet <命令> --help` 查询。

</details>

### AstroFusion V5

V5 将恢复、风格与联合微调分成三个阶段，使用独立的 24 通道输入和恒星旁路。依次使用 [`v5_restore.toml`](configs/v5_restore.toml)、[`v5_style.toml`](configs/v5_style.toml)、[`v5_joint.toml`](configs/v5_joint.toml) 训练。该路线用于研究，不提供预训练权重。[V4 与 V5 实拍复盘](v5_analysis.md)

### 线性 FITS

已有线性叠加图时，用 `infer` 直接推理。随仓库提供的 M15 权重只在这个星团上训练与检查，不能视作通用的 Seestar 模型。

```bash
astrophotonet infer --source source.fits --checkpoint models/m15-soft-tone-v2.pt --baseline output/baseline.png --output output/m15.png
```

<details>
<summary>复现 M15 的校准、配准、训练与 ONNX 导出</summary>

按[下载清单](deep_sky_downloads.md)的 **044 M15** 准备两个 ZIP 和 `M15.jpg`，放入 `datasets/044_M15/`，ZIP 无需解压。以下示例使用缩小版数据验证整条处理链：

```bash
astrophotonet stack-rgb --lights datasets/044_M15/M15_60sec_1x1_RGB.zip --calibration datasets/044_M15/Calibration_Masters_G90.zip --output datasets/044_M15/source_bin8.fits --bin 8
astrophotonet prepare --source datasets/044_M15/source_bin8.fits --target datasets/044_M15/M15.jpg --field M15 --align --max-side 512 --output datasets/044_M15/pair_preview
astrophotonet train --config configs/train.toml
python -m pip install -e ".[onnx]"
astrophotonet export-onnx --checkpoint runs/m15_config/last.pt --output output/astrophotonet.onnx
```

`stack-rgb` 适用于分 R/G/B 滤镜拍摄的单色亮场，不处理 Bayer 单帧。已有线性叠加图可从 `prepare` 开始。原尺寸配对使用 `--bin 1` 并去掉 `--max-side`。正式训练应在 [FITS 配置](configs/train.toml) 中移除 `train_only`，另设独立验证天区。

ONNX 只包含固定图块的六通道网络，不包含全图操作。外部运行时需要复现[输入预处理](astrophotonet/images.py)和[拼接后的星点保护、覆盖渐隐](astrophotonet/postprocess.py)。

</details>

## 数据与许可

主项目使用 [MIT License](LICENSE)。独立工具 `astrophoto_isp/` 使用 [GPL-3.0-or-later](astrophoto_isp/LICENSE.md)，不适用 MIT。分发该工具时请保留许可、版权和修改说明并按 GPL 提供对应源码。第三方照片、校准帧与数据集按各自来源授权。以下配对图由 **Moana Project** 的原始曝光重新配准、叠加生成，原数据许可为 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。

| 天区与配对图 | 原始数据 | 配对方式 |
|---|---|---|
| [LBN 777 · 小鹰星云](res/lbn777/) | [Baby Eagle](https://erellaz.com/moana/open-datasets/baby-eagle/) | 131 张 RGB；同一批亮场，参考图增加 120 秒主暗场和 RGB 主平场校准 |
| [M8 · 礁湖星云](res/m8_t1p1/) | [Lagoon Nebula](https://erellaz.com/moana/open-datasets/lagoon-nebula/) | T1P1 单视场，54 张 RGB；参考图增加 120 秒主暗场和 RGB 主平场校准 |
| [玫瑰星云](res/rosette_p1/) | [Rosette Nebula](https://erellaz.com/moana/open-datasets/rosette-nebula/) | P1 单视场，61 × 300 秒 RGB；参考图增加主暗场和 RGB 主平场校准 |
| [NGC 7000 · 北美星云](res/ngc7000/) | [Cygnus Wall](https://erellaz.com/moana/open-datasets/ngc-7000/) | 45 分钟亮场对 23 小时 30 分钟校准叠加；SII / Hα / OIII，不混入自然色 RGB 训练 |

M15 的训练素材来自 [Moana Project · M15](https://erellaz.com/moana/open-datasets/m15/)，参见[项目数据条款](https://erellaz.com/moana/open-datasets/)。更多亮场与同源成片见[下载清单](deep_sky_downloads.md)和 [CSV 索引](deep_sky_pairs.csv)。

---

开发验证：`python -m unittest discover -s tests -v`。Windows 上创建目录符号链接的测试需要开发者模式或相应权限。请勿提交本地 `runs/`、`output/`、原始曝光或未经授权的素材。
