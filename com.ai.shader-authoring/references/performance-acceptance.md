# Shader Performance Acceptance

## 适用范围

对当前 Shader revision 提供静态分析与 Mali 离线估算。本流程只出报告，不修改 Shader、材质、场景或项目设置，也不替代 Unity 编译、Console、[WebGL2 视觉验收](web-visual-validation.md) 或真机测量。

Mali 离线分析与 Unity 编译/Console 是两条相互独立的验收链路。执行 Mali 的直接前置条件仅为：目标 `.shader` 文件存在、revision 已记录，并能由本流程的 `shader_compiler.exe` 独立编译 GLES3；独立编译成功的 Pass/变体立即送入 `malioc.exe`。不得因 Unity 编译、Console 或视觉验收尚未完成而跳过或阻塞 Mali 分析。反之，独立编译和 MaliOC 成功也不得表述为 Unity 编译通过。

完整生成链路在 Shader 写入并固定当前 revision 后即可启动本流程，可与 Unity 编译、Console 和视觉验收并行或先后执行。独立性能请求只执行本流程，不自动进入材质生成、Review、Unity 编译或视觉验收。

## 输入与策略

提供 `shaderPath`（目标工程中的现有 `.shader`）、`runId`、当前 Shader revision 和策略。首次执行如无已确认策略，询问用户；在完整链路中应与 Step 6.5 一并确认，禁止写完后才以“策略未确认”为由静默跳过。用户明确不配置性能策略时，标记未配置，不阻断其他验收。Profile 为 `auto_if_available` 时，只要工具可用且 Profile 声明默认策略，就自动执行该策略；没有默认策略则必须在写入前询问。

| 策略 | Mali 目标 |
| --- | --- |
| `low_android` | Mali-G31 |
| `medium_android` | Mali-G52 |
| `high_android` | Mali-G78 |
| `all_android` | Mali-G31、Mali-G52、Mali-G78 |
| `custom` | 用户确认的目标与预算 |
| `collect_only` | 用户确认的目标；采集但不评级 |

`custom` 收集 `maxFragmentEstimatedCost`、`maxTextureSamples`、`maxBranches`；可选 `maxLongestPathCycles`、`maxWorkRegisters`。不得猜测设备、预算或用零代替缺失指标。

## 移动端补充分析

涉及移动平台时按[移动端优化与预算](mobile-optimization.md)记录 `MobileOptimizationPlan`，针对当前 revision 分开核对各 API、精度、带宽、overdraw 和变体。已知场景假设可用 [mobile-budget.py](../tools/mobile-budget.py) 估算；假设缺失或输入无效时标注缺口，继续静态检查和原策略下的 Mali 分析。两种 CLI 互不依赖。

- 按 Pass 对照源码声明的理论组合、Unity 构建保留数与独立编译器发现数，分列口径、来源和缺口。按阶段核对精度风险与 Mali 的 FP16、寄存器和 spilling；纹理管线周期不能换算为外存流量，逻辑带宽和等效满屏覆盖也不能反推周期。
- 仅在同平台、场景、统计范围和单位下比较已确认上限，移动静态预算沿用下文预警规则，单列基线与候选差值。不将 Mali GLES3 样本外推为 Vulkan、Metal 或其它 GPU 的结果。没有真机证据明确写「未实测」；分析未配置、不可用或超预算均不改变原有功能及 Web 验收门禁。

## 唯一 Mali 执行路径：本地 CLI

在具备 Python 3 的 Windows x64 主机上，解析 Skill 根目录下固定入口 [`tools/mali_offline_compiler/analyze_shader.py`](../tools/mali_offline_compiler/analyze_shader.py)，把已核验的 Shader 绝对路径和策略对应的 GPU 传给脚本。工具运行与分发须符合随附 Arm 许可。

```powershell
python "<SkillRoot>/tools/mali_offline_compiler/analyze_shader.py" `
  "<UnityProject>/Assets/Shaders/Example.shader" `
  --gpu Mali-G31 --gpu Mali-G52 --gpu Mali-G78 --top-k 5 `
  --raw-output "<AuthorizedRunDir>/mali-raw.json"
```

`--gpu` 可重复；`--timeout` 可设置单次子进程超时（秒）。脚本统一负责调用同目录 `shader_compiler.exe` 独立编译 GLES3、按 Pass 和关键字提取 VS/FS、逐阶段调用 `malioc.exe`。能够独立编译的结果直接进入 MaliOC；失败项保留编译诊断，不等待 Unity。不得再调用 Unity 导出 GLES、不启动 Editor 做 Mali 专用编译、不点击 Inspector 的 Compile and show code，也不手工提取阶段作为回退。普通 Unity 编译和 Console 门禁仍由原后端独立完成。

## 结果处理

1. 分开保留 stdout、stderr 和退出码；stdout 为摘要 JSON（`coverage`、`groups`、`failureReasons`、`rating`）；原始 `stageResults` 仅通过 `--raw-output` 写入已授权目录下的新文件。即使退出码非零，也读取结构化报告，保留 `partial` 的成功项和失败诊断。进程无法启动、超时、JSON 无效、零变体或编译器不支持目标时，报告不可用或覆盖不完整；继续能做的静态分析及原计划的视觉验收，不回退到旧的 Unity 导出流程。
2. 校验 `shaderPath`、`revision` 与当前目标一致；读取 `variantCount` 和按 GPU、VS/FS 分组的 `requested` / `succeeded`，需要明细时查阅原始报告。只统计经过核验的 Mali 条目：报告应含对应 GPU、阶段及非空的变体数据。数量只代表独立编译器发现的变体，不证明覆盖 Unity 构建变体；没有阶段结果时不得报告 100% 覆盖。
3. 标记来源为 `standalone_gles3_malioc`。保留 Pass、全局/局部关键字、GPU、阶段、工具版本，以及 `removedExplicitUnityUboBindings`（GLES 3.0 绑定宏调整）。从结果按名称读寄存器、Stack、spilling、FP16 比例、路径周期及瓶颈；`cycle_count` 必须与对应 `performance.pipelines` 配对，不按固定下标取值。
4. 静态分析单独记录纹理采样、高代价数学、动态控制流、透明/裁剪、视差/步进、关键字指令及源码证据。Mali 预算由 CLI 对所有已核验项计算，不只看 Top K；按策略传入 `--max-longest-path-cycles`、`--max-work-registers` 或 `--collect-only`。源码静态预算单独评估，不由 Mali CLI 计算。静态指标、最长路径最大管线周期或工作寄存器超过已配置预算为预警，超过预算的 150% 为高风险；任意 Stack spilling 为高风险。`collect_only` 为未评级。不完整覆盖或缺失指标下可报告已知违规，不得宣称整体满足预算。
5. 将可选的原始报告与 CLI 摘要归档到 `Artifacts/ShaderRuns/<runId>/performance/`（仅写授权报告目录），记录 Shader revision、已核验依赖版本和覆盖缺口。摘要按 GPU 和阶段展示估算成本最高的已测样本及其 Pass、关键字、周期、瓶颈、寄存器和 spilling，不把原始数组整份塞进最终回复。Inspector 不展示与当前 revision 不符或已知依赖已变化的报告。

## 对外报告：三档 GPU 的 VS / FS

用户要求低、中、高三档报告时，使用 `all_android` 运行三款 GPU。若本轮只授权或完成部分目标，保留六行并标记「未请求」「失败」或「无可用数据」，不要用零代替。先注明 Shader revision、已识别变体数、覆盖缺口和报告路径，再输出下表：

| 档位 / GPU | 阶段 | 成功 / 请求 | 最高开销样本（Pass / 变体编号） | MaliOC Bound（管线与周期） | 最长路径最大管线周期 | 工作寄存器 / Spilling |
| --- | --- | --- | --- | --- | --- | --- |
| 低 / Mali-G31 | VS | — | — | — | — | — |
| 低 / Mali-G31 | FS | — | — | — | — | — |
| 中 / Mali-G52 | VS | — | — | — | — | — |
| 中 / Mali-G52 | FS | — | — | — | — | — |
| 高 / Mali-G78 | VS | — | — | — | — | — |
| 高 / Mali-G78 | FS | — | — | — | — | — |

- 每行取对应 `groups[].top` 的首项。Bound 使用 MaliOC 的 `bottlenecks`，从同条结果的 `longestPathCycles` 查各管线的周期，保留并列 Bound；不把多个管线周期相加，也不把 VS 和 FS 合并排序。
- 另列「高开销 Pass / 变体」：从各 GPU × 阶段的 Top K 取样，列出 GPU、阶段、Pass、变体编号、完整全局/局部关键字（空集合标「无」）、周期和 Bound。已发现的 spilling 或超预算项即使不在 Top K，也应从完整报告中单独指出；没有预算时，「高开销」仅表示相对排名，不等于超标。
- 另列「性能问题与依据」：把瓶颈、寄存器压力、spilling 或预算超限关联到具体 GPU / 阶段 / Pass / 变体。能验证源码时附函数或 `文件:行号`，例如用具体纹理采样点支持 Texture Bound 的解释；只有离线指标时标注「疑似，需实机验证」，不把 Bound 直接当成已证实的源码根因。最后给出优先验证或优化的方向，不直接改 Shader。

每份报告必须附注：**以上是 Mali Offline Compiler 离线估算，仅供性能参考；具体表现以目标实机测量为准。** 失败、未配置或高风险均不影响视觉验收是否执行或通过，视觉验收仍按当前 Profile 与 Shader 载体的原计划执行。
