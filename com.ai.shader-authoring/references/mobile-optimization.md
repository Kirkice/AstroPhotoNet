# 移动端优化与预算

目标包含移动平台或明确要求移动端分析时使用。编写任务在现有计划中按目标 API、质量档和场景记录下表，复用唯一结构基线、[语义图](rendering-semantic-graph.md)、[载体](render-carriers.md)及[资源依赖](render-resources.md)。独立性能请求只读现有 Shader，不要求补建图、派生资产或修改设置。未知项标注 `unknown`、缺口及影响，不用默认机型或经验阈值填空。

```text
MobileOptimizationPlan
  revision: 目标、基线及关联依赖版本
  targets[]: 平台、API、GPU、质量档、能力与依据
  scenarios[]: 分辨率、目标帧率、相机、眼数、动态缩放、MSAA、可见对象与覆盖假设
  passCosts[]: Pass、阶段、执行条件和次数、采样、插值器、循环上限及分支
  precision[]: 变量或表达式、值域、误差限、候选精度与对照点
  bandwidth[]: 资源、尺寸、格式、样本数、读写次数和生命周期
  overdraw[]: 渲染目标、覆盖率、重叠层数、深度与混合状态
  variants[]: Pass、关键字来源、互斥组、保留依据、理论上界与构建证据
  budgets[]: 指标、作用域、单位、上限、来源、状态及差值
  actions[]: 优先级、预期收益、语义风险、批准范围、验证与回退条件
  evidence[]: 源码位置、假设、静态结果、Mali 覆盖、Web 对照、实机数据或缺口
```

## 按路径核对

| 维度 | 核验与取舍 |
| --- | --- |
| 平台 | 从实际 Player、管线、质量与构建配置核对 Android GLES3 / Vulkan、iOS Metal 等目标；分别记录 Shader target、后端宏、纹理格式的采样/过滤/渲染/混合能力、MRT、采样器和插值器限制。检查真正在用的变体与降级路径，不从 OS 推断 GPU 或从 GLES3 推断其它后端。 |
| 精度 | 先跟踪输入→中间值→插值→输出的最大量级、最小增量和累积误差。世界坐标、长时间相位、大图 UV、深度重建、导数、SDF 距离/步进累计和小分母优先保留足够精度（通常 `float`）；有界颜色、权重等经验证才局部尝试 `half`。核对类型提升、混算转换、归一化与 HDR 溢出，不批量替换类型或改变材质/缓冲布局。`half` 不保证原生 FP16；核验实际后端及临界值、远近、细线、运动闪烁与分层。 |
| 片元与带宽 | 每条活跃路径分别列采样点、依赖读取、过滤/LOD、循环常见与最坏次数、提前退出和动态分歧；不把源码调用数当纹理事务数。跟踪颜色、深度/模板、MRT、拷贝、resolve、历史和中间 RT 的生产与消费。优先验证重复读取或不必要的往返；缩小尺寸、换格式、通道打包需复核色域、精度、过滤、mip 与其它消费者。分块 GPU 的片上驻留、压缩和 load/store 不能仅从 Pass 数推断。 |
| Overdraw | 分清几何覆盖、可见像素、片元调用和混合写入。按相机/眼/层统计透明堆叠、双面、全屏、遮罩、额外 Pass 与阴影目标；同一场景只累计实际共存路径。优先评估紧致几何或缩小无效覆盖。`clip`、写深度、排序和深度预通过可能改变早期剔除或增加额外绘制，不能假设一定省时，也不能改动既有透明、模板与遮挡语义。 |
| 变体 | 按 Pass 展开 pragma、Include 与管线注入组，标注全局/局部、阶段、API、`multi_compile` / `shader_feature`、隐含关闭项和运行时开关；动态分支另算，不计为编译组。核对材质、脚本、GUI、构建 stripping 与保留清单；局部化不自动减少组合，互斥组须证明互斥。保留唯一基线全部工作流及合法组合，不能仅凭当前场景未出现就裁剪。 |

## 假设计算器

[mobile-budget.py](../tools/mobile-budget.py) 仅用 Python 3.8+ 标准库，不读取工程、不调用 Mali、不写资产。在 Skill 根目录执行下例（PowerShell；纯演示数据，不是推荐配置），或将其中 JSON 单独保存后运行 `python tools/mobile-budget.py assumptions.json`。

```powershell
@'
{
  "width": 1000, "height": 1000, "fps": 60,
  "passes": [
    {"name": "A", "keywordGroups": [["_", "FOG"], ["_", "MODE_A", "MODE_B"]],
     "width": 1000, "height": 1000, "executions": 1, "coverage": 1, "layers": 1,
     "accesses": [{"width": 1000, "height": 1000, "format": "RGBA8", "samples": 1, "reads": 0, "writes": 1}]},
    {"name": "B", "keywordGroups": [],
     "width": 500, "height": 500, "executions": 2, "coverage": 0.5, "layers": 3,
     "accesses": [{"width": 500, "height": 500, "format": "RGBA16F", "samples": 1, "reads": 1, "writes": 1}]}
  ]
}
'@ | python tools/mobile-budget.py -
```

输入为单一场景的 UTF-8 JSON，字段如上，全部必填。`width`、`height`、目标 `fps`、每帧 `executions`、每像素 `samples` 为正整数。`passes` 非空，`name` 为唯一非空标识（同名 Pass 加索引）。按以下三个**相互独立**的口径读取 stdout JSON 的 `passes` 与 `total`（`source=assumptions_only`）：

1. **`variantUpperBound`**：同一 Pass 内每个非空数组是一组互斥选项，`_` 显式代表关闭，隐含关闭也须展开；关键字为不含空白的非空字符串，同一 Pass 不重复，`_` 每组至多一次。组大小相乘，`keywordGroups: []` 为 1；跨 Pass 求和，不乘执行次数。仅为所列组的理论组合上界，不是构建、去重、剥离或 Mali 覆盖数。不同平台或不同调度方案分开算。
2. **`logicalReadBytesPerFrame` / `logicalWriteBytesPerFrame`**：逐条 `accesses` 计算资源宽 × 高 × 每样本字节 × 样本数 × 单次执行的等效整面读或写次数 × 执行次数，再累加。`reads`、`writes` 为有限非负数，可按局部覆盖折算；已包含重叠、过滤或混合的假设，不再自动乘覆盖率与层数。拷贝两端和多采样读、单采样 resolve 写分列。`[]` 只表示明确无计入范围内的流量。支持 `R8` 1 B；`RG8/R16F/D16` 2 B；`RGBA8/BGRA8/RG16F/R32F/D24S8/D32F` 4 B；`RGBA16F` 8 B。不猜压缩块或实际硬件填充。读写之和为 `logicalBytesPerFrame`，乘目标帧率再除以 10⁹ 得 `logicalGBPerSecond`，不是外存带宽。
3. **`screenOverdraw`**：Σ(Pass 目标宽高乘积 × `coverage` × `layers` × `executions`) / 顶层参考屏幕像素数。`coverage` 为单次执行的几何覆盖并集比例 [0,1]，`layers` 为覆盖区域平均层数 ≥1，均须有限。非光栅操作显式填 0、1。跨目标相加仅表示等效满屏覆盖倍数，不含 MSAA 放大，不代表同一像素真实重绘或 FS 调用次数。

上例 A、B 上界分别为 6、1；合计 7，约 12 MB/帧、0.72 GB/s、1.75 倍屏幕覆盖。估算量在汇总后各自保留至多三位有效数字，不据此推算 GPU 毫秒或实际 FPS。成功退出 0；缺字段、未知字段、重复键、空组选项、非法格式或数值（如 `coverage: 1.2`、`samples: true`）均退出 2，stderr 给原因，无部分结果。未知不填零：缺假设时仅手工报告可核部分，或明确缩小统计范围并列缺口。

## 预算与验证

- 仅使用项目或用户已确认的同口径预算。按场景、API、Pass/阶段、变体或全帧分别记录基线值、候选值、增量、上限及超额；不拿全机带宽上限当 Shader 配额，不把理论组合与构建数比较。没有预算或 `collect_only` 只展示量级和变化；缺数据不判达标，舍入临界值回到原假设核算。预警分档、独立 GLES3 编译、MaliOC 与归档沿用[性能验收](performance-acceptance.md)。本计算器不是 Mali 前置条件或替代入口。
- 先按证据列高风险路径和单变量候选，明确代价、获批差异与回退点。性能结果只提示，不阻断、不自动改工程；真实能力不支持、破坏基线或必需证据缺失仍按原功能门禁处理。变更后按新 revision 重算并复做[等价检查](shader-parity.md)和[Web 视觉验收](web-visual-validation.md)，固定相同输入检查中性、极值、组合及关闭恢复。Web 不能证明移动精度或性能。
- 实测另列设备、系统、API、构建、分辨率、相机与负载、预热、温控、采样窗口、工具和可用计数器；同条件 A/B 比较 GPU 时间分布、片元调用和外存读写，无法隔离时说明干扰。无实机记录写「未实测」，不把静态假设、Mali 或桌面结果当作真机结论。
