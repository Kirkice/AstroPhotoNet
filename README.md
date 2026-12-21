# SirliMax-ResNet

用配对图像训练深空摄影后期模型。**处理 Seestar 或其他已拉伸的 RGB 叠加图，推荐使用 `joint` V4**：训练时提供同尺寸、已配准的 `light.png` 和 `truth.png`；推理时只需一张输入 PNG 和联合模型权重，输出与原图同尺寸。

如果输入是线性叠加 FITS，请走 [M15 流程](#用-m15-跑通流程)，使用 `prepare`、`train` 和 `infer`。两条流程的权重不能互换。输出用于观看，不是测光数据，也不替代暗场、平场校准和亮场叠加。请保留原始线性数据。

## V4 实拍对比：星云、暗尘与星场

左侧为 `IMG_8567.jpg` 原图，右侧为 V4 第 191 轮模型的输出。**星云变亮的同时，上方天空变暗**，红色云气与背景的分界更清楚。两侧使用相同的显示尺度，没有分别调整黑场、对比度或饱和度。

![全图对照：左为原图，右为 V4，画面中下部的红色云气与上方暗背景分离更明显](assets/v4/8567-overview.png)

### 同一位置看细节

下图从上到下依次为中央偏左的暗尘带、右侧星群和云气、上方暗星场。每格直接截取 **480 × 272 像素**，点击图片可查看原尺寸。

[![三个区域逐行对比：原图在左，V4 在右](assets/v4/8567-details.png)](assets/v4/8567-details.png)

| 区域（左上角 x, y） | 原图亮度中位数 | V4 亮度中位数 | 观察重点 |
|---|---:|---:|---|
| 上排 · 暗尘带 (160, 365) | 52 | 60 | 暗带两侧的红色亮边更醒目，中央仍有清晰的暗区 |
| 中排 · 星群与云气 (585, 550) | 50 | 58 | 星群右侧的弧形云气更容易辨认，亮星周围仍有光晕 |
| 下排 · 暗星场 (385, 65) | 29 | 20 | 背景灰雾减轻，仍可见细颗粒；背景变暗不代表噪声等比例降低 |

原图和成片均为 1289 × 1072。全图仅等比缩小展示；局部图按原像素网格裁取，坐标从左上角 `(0, 0)` 起算。V4 的 16 位输出线性换算为 8 位展示值，表中数值用 OpenCV 灰度转换后统计，不是线性测光。该图的可测星点匹配率为 96.49%，不代表所有恒星都原样保留。详见[星点评估与版本对比](v5_analysis.md)。

## 使用已发布的 V4 模型

[`models/joint-asinh-v4-191.pt`](models/joint-asinh-v4-191.pt) 是第 191 轮的 RGB 联合模型，按 M78 验证损失选出。安装依赖后即可推理，无需下载训练集或准备参考图。把 `light.png` 换成自己的 8/16 位 RGB 叠加图：

```powershell
python -m sirlimax denoise --task joint --checkpoint models/joint-asinh-v4-191.pt --source light.png --output output/result.png
```

检查点保留 AdamW 状态、训练历史和原实验的绝对数据路径。推理不依赖这些路径；`train-png --resume` 会校验路径和训练配置。效果与限制见 [V4 与 V3 的实测对比](#v4-与-v3-的实测对比)。

## AstroBeauty V6 审美微调与 AstroSR 离线放大

`v6` 可从 V4 或先前迁移的 V6.0 RGB 权重起步。新增分支的初始修正为零；使用默认参数和相同裁块配置时，未训练的 V6 仍输出 V4 画质。仓库没有发布训练完成的 V6 审美权重。AstroSR 可独立放大 8/16 位 RGB PNG，无需检查点，输出 16 位 PNG。

```bash
python -m sirlimax superres --source light.png --scale 2 --quality pro --output output/sr.png
python -m sirlimax denoise --task v6 --checkpoint models/joint-asinh-v4-191.pt --source light.png --upscale 2 --output output/v6-2x.png
```

`joint`、`v5` 同样支持 `--upscale`；不指定时保留原尺寸。[实现计划、迁移命令与质量预设](v6_plan.md)。

准备好 `configs/rgb.toml` 中的 `light.png`、`truth.png` 后，按需分别运行适配器训练、末级解码器微调和推理。已有 Adapter EMA 时从第二条开始。

```bash
python -m sirlimax train-png --config configs/v6_adapter.toml
python -m sirlimax train-png --config configs/v6_decoder2.toml
python -m sirlimax denoise --task v6 --checkpoint runs/v6-decoder2/best.pt --source light.png --preset vivid --shrink 0.6 --star-color 0.8 --output output/v6.png
```

续训用同阶段、相同数据配置和 `--resume runs/v6-adapter/last.pt`；跨阶段使用 `--init-from` 和新目录，不继承优化器和验证排名。详见 [V6 训练分级和推理控制](v6_plan.md#3-审美网络逐项验证)。

### V6 渐变诊断

```bash
python -m sirlimax diagnose-png --checkpoint runs/v6-adapter/best_ema.pt --pairs res/denoise/M45/RGB res/denoise/M78 res/lbn777 --output output/v6-trace
```

使用新的输出目录。按 `--pairs` 顺序生成 `field-001` 等目录，`report.json` 记录来源、阶段指标、饱和率及阈值。此命令可检查验证图，不代表独立测试。`natural` 下软限制后就是最终结果。残差 PNG 以中灰为零、放大 4 倍；残差和可能越界的中间图另存未裁剪的 HWC RGB float32 `.npy`。热图红色为新增亮度跳变，蓝色为消失，黄色为保留；按方向逐边匹配，显示时略作膨胀。`gradient.png` 表示平滑参考区相邻像素 RGB 坡度误差的最大通道，0.02 及以上显示为白。警告并不等同于实际可见的色带。

### V6 训练与选模

P0 渐变保护实验：`python -m sirlimax train-png --config configs/v6_p0.toml`，或 `python -m sirlimax web --config configs/v6_p0.toml --port 8877`。从原 Adapter EMA 开始，保存到 `runs/v6-p0`，与双级 Decoder 使用相同分组。`wavelet_guard` 按小波新增的局部亮度跳变降低弱信号区增益，保护星点，强度随模型保存。`clipping_weight` 对软限制之前的 RGB 越界和暗亮端余量不足施加惩罚；只用可信参考区域。`continuity_max_scale=128` 逐倍比较 2–128 px 的 RGB 坡度，小裁块自动跳过不足两块的尺度；0 沿用原 2、8 px。

`balance_ratio=0.2` 以加权低频梯度范数的 20% 为渐变项目标，每 10 次更新采样一次，倍率平滑限制在 0.5–16 倍；无信号时保持原值。`train_optimized_loss` 是实际反传目标，`continuity_scale` 为当前倍率。`train_loss`、`val_loss` 和 EMA 排名保持固定权重。`--resume` 恢复倍率；不可直接用旧实验续训新目标。旧权重默认关闭小波保护。新配置的 `initial_validation` 已启用保护，比较原 Adapter 时要另看同图结果。

`configs/v6_decoder2.toml` 是双级微调实验，从同一 Adapter EMA 解冻末两级解码器，峰值学习率 `3e-6`，其余分支冻结。`continuity_weight=0.5` 比较星云和尘埃区域在 2、8 像素块之间的 RGB 坡度，排除星点与无可信监督区域，参考图任一通道块间差达到 2% 时跳过该边。看 `val_continuity` 时同时检查原图渐变、星点和 `initial_validation`。工作台：`python -m sirlimax web --config configs/v6_decoder2.toml --port 8877`。下方单级配置保留作对照。

`configs/v6_decoder.toml` 从 `runs/v6-adapter/best_ema.pt` 初始化，只训练最后一级解码器。全图色调、共享场景编码器、调色、专家头和其他适配器全部冻结。峰值学习率 `1e-6`，最低 `1e-7`，默认最多 10 轮，耐心 3 轮。低频权重从 0.5 提到 1，`sky_bias_weight` 约束可信背景的 64 像素块平均色差，`ring_weight` 惩罚相对于调色后输入新增的星点暗环。工作台启动命令：`python -m sirlimax web --config configs/v6_decoder.toml --port 8877`。

此配置复用 31 组训练对，`val` 替换原验证清单。M78 和 M45 按天区各占 50%，M45 含两张 Seestar 和一张 Moana。`metrics.jsonl` 中的 `initial_validation` 是用新损失与新验证集复评的初始权重；对照 `val_loss`、`ema_val_loss` 和 `val_field_*`，如未改善则保留原 Adapter。不要跨配置直接比较 Loss。**Decoder 已用 M45 选模，不得再拿任何 M45 图作独立测试**；下方含 M45 的对照命令仅适用于原 Adapter。评估 Decoder 请只传 `--pairs res/lbn777` 或新天区。

运行 `python -m sirlimax web --config configs/v6_adapter.toml` 打开 V6 工作台。默认冻结 V4 主干，训练场景、空间和细节分支。空间分支根据裁块在原图的位置调制局部特征，推理时共享全图编码。对同一检查点加 `--disable spatial` 可比较关闭空间分支后的效果。`--protect 0` 到 `--protect 1` 控制暗星保护，独立于 `--shrink`。

- 每轮 200 个微批，`accumulate = 4` 对应 50 次 AdamW 更新，不足 4 个的尾组按实际批数归一化。`warmup_epochs = 2` 线性预热到 `lr = 0.00005`，随后 `scheduler = "cosine"` 衰减至 `min_lr = 0.000001`。设 `"constant"` 可在预热后保持峰值。`grad_clip = 1.0` 在更新前限制总梯度范数。
- `ema_decay = 0.995` 每次更新后平滑权重。相同验证裁块分别选出 `best.pt` 和 `best_ema.pt`，两个版本都未改善才累计早停轮数。`metrics.jsonl` 中 `lr` 是该轮最后一次更新的学习率，`optimizer_updates` 是累计更新次数，`ema_val_*` 是独立验证结果。
- `grad_interval = 50` 从首次更新开始每 50 次更新抽取首个微批，记录各加权损失对可训练参数的梯度 L2 范数（`train_grad_*`），按轮平均；它不是损失占比。额外反向计算会减慢训练。`grad_interval`、`grad_clip`、`warmup_epochs`、`ema_decay` 分别设为 0 可关闭对应功能。
- `psf_weight` 约束星点形态，`faint_weight` 约束暗星的局部亮度，分别设 0 可关闭。`faint_floor = 0.75` 是相对色调映射后输入的软下限，不是星点检出率保证。
- `last.pt` 保留普通权重、AdamW、EMA 和调度进度。恢复时保持原始学习率与配置，`--epochs` 表示追加轮数，不会重置预热或延长原余弦周期。周期结束后维持最低学习率。要启动新周期，用 `--init-from` 与新的 `--run`。`best_ema.pt` 仅供推理或初始化，不可直接 `--resume`。

### 比较 V4、V6 与 EMA

安装更新的项目依赖后，选择从未参与训练或验证的配对目录，输出目录使用新路径。每个 `--model` 后依次填写标签和权重路径：

```powershell
python -m sirlimax compare-png --pairs res/denoise/M45/RGB res/lbn777 `
  --model V4 models/joint-asinh-v4-191.pt `
  --model V6 runs/v6-adapter/best.pt --model EMA runs/v6-adapter/best_ema.pt `
  --output output/v6-comparison
```

查看 `report.md`、`report.json`、原尺寸 PNG 与局部放大图。先与未处理的 Light 比较，再检查星点、暗尘和渐变。星点匹配、剪切和断层检测是显示图诊断，不代表线性测光或人工审美结论。新版训练的损失定义已变化，不要与 V4 的验证损失直接排名。

## AstroFusion V5（实验性，需自行训练）

首次训练的实拍结果、星点保真指标和后续验证计划见 [V4 与 V5 画质复盘](v5_analysis.md)。

V5 处理已拉伸的 8/16 位 RGB PNG。24 通道输入只来自原图。全图编码器控制局部网络、12 个调色参数和四张空间调节图。背景、星云、结构三个分支按像素混合，降噪独立门控。五层小波调整估计的无星底图；恒星残差旁路，分离不确定时限制星核及周围的修正。这不是无损星点保证。

先获取 `res/**` 的 Git LFS 数据，在仓库根目录依次运行：

```powershell
python -m sirlimax train-png --config configs/v5_restore.toml
python -m sirlimax train-png --config configs/v5_style.toml
python -m sirlimax train-png --config configs/v5_joint.toml
```

第一阶段用 7 组真实配对从头训练，M78 验证。第二阶段用 23 组 Seestar 做风格训练，IC 443 验证，冻结部分编码器、降噪头与小波头。第三阶段合并两类数据，保留上述两个验证天区。M45 和 LBN 777 留出测试。`style_pairs` 标记风格参考（含验证对）；只以粗尺度颜色和光影为目标，不将参考图的精细纹理当成真实信号。恒星轮廓、位置和相对亮度以 `light.png` 为准。训练裁块为 16 的倍数；`accumulate` 指每次更新前累积的批次数。

工作台用 `python -m sirlimax web --config configs/v5_restore.toml` 启动。切换阶段用 `--init-from` 加载同宽度 RGB V4 的兼容层或 V5 权重，重置优化器、轮次和选优；同阶段续训用 `--resume runs/v5-restore/last.pt`。不要用发布的 V4 权重开始上述三阶段流程：它已经训练过 IC 443。V5 会沿用上游训练天区的排除记录，拒绝受污染的验证和测试。

```powershell
python -m sirlimax denoise --task v5 --checkpoint runs/v5-joint/best.pt --source light.png --output output/v5.png --preset natural --detail 0.5
python -m sirlimax evaluate-png --task v5 --checkpoint runs/v5-joint/best.pt --pairs res/denoise/M45/RGB res/lbn777 --output output/v5.json
```

预设为 `natural`（默认）、`deep-sky`、`cinematic`、`denoise-only`、`full`。可单独覆盖 `--overall`、`--denoise`、`--nebula`、`--detail`、`--color`、`--background`，取值 0–1。`--overall 0` 保留原图像素值，输出仍为 16 位 PNG。分块和边缘上下文取 16 的倍数，默认 `--tile 512 --halo 176`，减小上下文可能产生接缝。

全图评估使用 `natural`。`stars_vs_light` 对输入和输出使用相同噪声阈值与星点先验，匹配两像素内可测的孤立未饱和星，报告匹配比例、质心位移 P95（像素）和二阶矩估计的 FWHM 相对变化 P95。无可测样本时为 `null`。检测变化不等于真实增删恒星；不能用这些统计替代双星、密集区和饱和星的人工检查。

## 本机训练工作台

按[安装与 GPU 加速](#安装与-gpu-加速)配置 Python 环境。使用仓库内的训练集时，先安装 Git LFS，激活虚拟环境后在仓库根目录运行：

```powershell
git lfs install
git lfs pull --include="res/**"
python -m sirlimax web --config configs/joint.toml
```

打开 <http://127.0.0.1:8765/>，在「模型与损失」中确认任务为 `joint`。不传 `--config` 时加载 `configs/denoise.toml`，默认任务是 `full`，不是 V4。工作台无需 Node.js，自动扫描 `res/denoise/` 和 `res/` 下的配对目录。可用 `--data-root`、`--runs`、`--port` 更换数据目录、实验目录或端口。添加数据后重启服务即可重新扫描。

在「工作流」中，点「配置数据集」选择训练与验证天体，点缩略图查看配对。筛选器只改变显示，不改变分组。在裁块、模型和训练节点直接编辑下一次实验的参数。连线表示固定训练流程，拖动节点标题可调整布局，拖动空白平移，滚轮缩放，按 F 适应画布。手机上按节点顺序显示。

右侧预览与损失来自已记录的实验，不会因修改参数而改变。每次只运行一个实验。训练监控显示实时步数、每轮损失与 MAE、可切换轮次的验证裁块和日志。关闭浏览器不影响训练；停止任务或用 Ctrl+C 退出服务会丢弃未完成的一轮。已保存 `last.pt` 的网页实验可从历史记录追加轮数。实验参数、状态和日志在输出目录的 `.web/` 中。

## 联合恢复：全图色调、星云渐变与星点

`joint` 在一个模型内联合训练背景、星云、星点三个残差分支。共享多尺度编码器使用 NAF 风格的门控卷积。网络可修正传统蒙版权重，按像素融合后再限制输出范围。不需要单独跑 `fuse`，不能用旧 `full`、单专家或 FITS 权重续训。

联合模型从 v2 起仅从 `light.png` 提取 15 通道输入：RGB、三张软蒙版、对应位置的全图缩略 RGB，以及背景 RGB × 置信度、置信度、局部亮度噪声和可信星点中心。背景只提供参考，不从图中直接扣除。整图估计一次，裁块、旋转和翻转时保持对齐，无需安装 Siril 或额外准备 FITS。这里的噪声和星点测量针对拉伸后的 PNG，并非传感器噪声或绝对测光。

从 v3 起在模型内对亮度做五层不降采样 B3 样条小波分解（采样间隔 1、2、4、8、16 像素），无需预生成小波图。各层细节最多增强或减弱 50%，大尺度增益做空间平滑，剩余低频仍由全图色调分支处理。分块推理建议保留默认 96 像素边缘上下文，过小可能出现接缝。

`wavelet_weight`（默认 0.25，CLI `--wavelet-weight`）控制与参考图的分尺度亮度误差。`val_fine` 是前两层，`val_diffuse` 是后三层，`val_base` 是低频残余，三者之和为 `val_wavelet`。设为 0 只关闭额外监督，仍保留小波分支。不同尺度不是天体类别。

v4 用整幅 `light.png` 的 16×16 缩略图预测一组共享参数：柔和黑场、曝光（±1 档）、Asinh 拉伸强度、饱和度以及红蓝色偏。曲线保留黑白端点，不用硬阈值截黑；先调整底图，再叠加局部修正。所有裁块和推理分区共享同一张图的参数，不需要 Final 成片。

`tone_weight`（默认 0.2，CLI `--tone-weight`）控制全图色调辅助监督。`val_tone` 是仅用曲线调整输入缩略图后与 `truth.png` 缩略图的 RGB 平均绝对误差，不是最终输出误差。设为 0 仅关闭这项监督，色调分支仍从最终图损失学习。参考图不参与参数预测。

```powershell
# 首次训练会生成蒙版缓存，数据目录需可写
python -m sirlimax train-png --config configs/joint.toml
# 可选：在上一轮基础上追加 10 轮
python -m sirlimax train-png --config configs/joint.toml --resume runs/joint-rgb/last.pt --epochs 10
# 用验证损失最低的权重出图，并在未参与训练或验证的天区上评估
python -m sirlimax denoise --task joint --checkpoint runs/joint-rgb/best.pt --source res/denoise/M45/RGB/light.png --output output/M45-joint.png
python -m sirlimax evaluate-png --task joint --checkpoint runs/joint-rgb/best.pt --pairs res/denoise/M45/RGB res/lbn777 --output output/joint-test.json
```

`configs/joint.toml` 使用宽度 32、512 像素裁块、batch 1。它与 `configs/denoise.toml` 共用 `configs/rgb.toml` 的 31 组训练对：原有 5 组 RGB、M8 和玫瑰星云的同曝光校准对、24 组 Seestar 8 位 RGB。M78 验证；三组 M45（含两组 Seestar）及小鹰星云留作独立测试。配对数不是独立天区数。同一目标的多次拍摄可以放在同一分组，不可跨训练和验证。更换训练清单后使用新实验目录，旧检查点续训要求原数据划分。

损失在融合结果上比较亮度、色度、星点对比度和 8/32/128 像素尺度的 RGB 均值与斜率（`low_freq_weight`）；另在压缩前惩罚相对参考图的暗部和亮部越界。`val_low_freq` 和 `val_clipping` 越小越好，后者是越界损失而非像素比例。不同损失定义的 `val_loss` 不宜直接比较。

`joint` 在原尺寸推理时先拼接网络预测的修正量，再整图计算平滑色调，避免不同区域独立压暗产生色块。细节修正受输入局部对比度限制，不对原图做模糊。`val_transition` 记录参考图平滑区域的 RGB 斜率误差，越小越好，与低频损失共同使用 `low_freq_weight`。

`star_weight` 控制星核局部形状（`val_star_shape`）、扣除周边背景后的亮度（`val_star_aperture`）和可信星点的局部轮廓矩误差（`val_psf`）。前两项保留弱星保护；后者在输入检测到的星点位置比较预测与参考，空白区没有该项监督。全图报告的 `star_contrast_mae` 仍是旧对照指标，不是真实恒星计数。

v1、v2、v3 权重可直接按各自原架构推理。首次续训到 v4 时，新增分支从零修正开始学习，保留旧轮次和优化器状态，从新目标的第一轮重新选优并计算早停。建议指定新的 `--run` 保留旧版最佳权重。

全图评估会拒绝训练或验证天区。对旧模型改用 `--task full` 和对应权重，同一批测试图分别比较输入和预测相对 `truth` 的 MAE、PSNR、低频色差、渐变误差、误剪切通道比例与星点对比度误差。PSNR 越高越好，其他误差越低越好。完全一致的 PSNR、无参考星点的星点误差及无相邻块的梯度误差记为 `null`。这些指标针对已拉伸 PNG，不是线性测光结果。

### V4 与 V3 的实测对比

从 V3 第 164 轮开始，使用 31 组训练对、学习率 `0.00005`、每轮 200 步，关闭早停追加 30 轮。按 V4 的同一损失函数复评，M78 验证损失从 `0.045880` 降到第 191 轮的 `0.041600`，第 194 轮回升到 `0.052017`。以下是**未参与选优**的全尺寸图片相对 `truth.png` 的 RGB MAE，越低越好。

| 留出图 | Light 原图 | V3 · 164 轮 | V4 · 191 轮 |
|---|---:|---:|---:|
| Seestar M45 第一组 | 0.074708 | 0.046817 | 0.048544 |
| Seestar M45 第二组 | 0.047299 | 0.011538 | 0.010462 |
| Moana M45 | 0.021526 | 0.042784 | 0.039904 |
| LBN 777 | 0.029385 | 0.056870 | 0.053218 |

V4 在四张图中有三张优于 V3，但第一组 Seestar 的星点轮廓误差上升，Moana M45 与 LBN 777 的原图仍比两个模型更接近参考图。验证集只有 M78，四张留出图也只覆盖两个天区。选用权重时请同时检查暗部渐变、星点和背景色，不要只看验证损失。

仓库仅发布这次实验的第 191 轮权重，不含第 164 或 194 轮权重。有对应 V3 检查点且数据路径与原实验一致时，可在新目录续训：

```powershell
python -m sirlimax train-png --config configs/joint.toml --resume runs/joint-wavelet-164/best.pt --run runs/joint-asinh-194 --epochs 30 --lr 0.00005 --patience 0 --device cuda
```

## 分层专家训练与融合

在工作台选择训练任务。默认 `full` 仍是三通道整图降噪；已有整图权重和实验可继续使用。另三种任务分别训练独立权重，输入为原始 RGB 加一张软蒙版，不是分解后的图层。一次训练一个任务，使用不同的实验名。先试 `sky` 即可，不必等齐三个模型。

| 任务 | 重点 |
|---|---|
| `sky` · SkyClean | 背景亮度与杂色，限制对非背景区域的改动 |
| `nebula` · NebulaRestore | 弥散区域的多尺度结构、梯度与颜色 |
| `stars` · StarRestore | 局部星点亮度、中心位置与对比度，不是缩星或反卷积 |

支持原生 BF16 的 CUDA 显卡在专家训练前向计算时自动用混合精度；损失、验证和推理使用 FP32。CPU、MPS 和整图训练保留原精度。`metrics.jsonl` 记录各项损失和蒙版覆盖率，星点亮度和位置约束仅为拉伸图像上的局部估计，不是测光结果。

仅 `light.png` 参与蒙版生成，`truth.png` 用作监督。首次训练会在每组数据下生成 `masks/`，三个任务共享；输入或蒙版版本变化后自动重建。数据目录需可写，缓存不进 Git。裁块、翻转和旋转与图像同步。RGB 与 SHO 分开训练，L 不用于训练。不要将 `res/ngc7000`（SHO）混入 RGB。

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

训练清单中的路径相对于清单文件，命令行路径相对于当前目录。也可用内联 `train` 和 `val` 替代 `split`。`目标/RGB`、`目标/SHO`、`目标/L` 以父目录名作为天体 ID，Seestar 目录以目录开头的星表编号分组，已知同名和重叠视场合并。不要混入窄带、灰度或未对齐的图像。大图裁块避开四边各 10%，以减轻配准黑边影响。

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

支持原生 BF16 的 CUDA 显卡在 `joint` 和单专家训练前向计算中自动使用混合精度，验证与推理使用 FP32。FITS 校准、配准、叠加和 ONNX 导出仍在 CPU 上。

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

## FITS 训练配置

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

## FITS 模型部署与项目测试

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
