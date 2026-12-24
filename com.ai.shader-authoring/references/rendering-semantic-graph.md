# 通用渲染语义图

适用于所有 Shader 编写任务，不要求独立预览、建库或 Review 先建图。这是从需求到代码计划的计算契约，不是 Unity Shader Graph 资产。只记录语义、输入输出及约束；具体函数、路径、宏、属性名和源码 revision 由解析结果映射。图不能授予文件权限、扩展工程能力或改变唯一结构基线。

## G1. 从意图与基线建图

- 参考路线在 [R2](reference-authoring.md) 核验后，用 `ShaderTaskIntent.taskId` 和 `ReferenceShaderProfile` 建图。先复原现有计算路径，再标记新增或调制节点。既有库实现可作为具有明确输入、输出和验证条件的复合节点，不复制内部算法；保留其所有工作流、互斥分支及关联 Pass。
- 明确选择 PBR 时，在[专项](pbr-authoring.md)完成意图和效果排序确认后，用 `MaterialIntent.identity.requestId` 建同一种图，按专项约束扩充节点。专项 Step 4 核验真实基线后补齐继承分支，再做能力解析。一个任务只有一张生效图，不维护另一套并行效果顺序。
- 用途（角色、场景、特效、UI、2D 精灵）、载体（网格、粒子等）、着色模型与合成方式是不同维度。按实际路径选择模型，允许同一材质有不同模型的分支。参考基线使用物理光照不等于申请 PBR 专项。无光照的特效不推导出 BRDF、世界法线或主光要求。

```text
RenderingSemanticGraph
  graphId
  sourceIntentId
  route: reference | pbr
  domain
  carriers[]: CarrierContract 的 carrierId
  resourceEdges[]: resourceId、生产阶段、消费者节点与分支
  scheduleId: 对应 PassSchedule，按 drawId 关联节点与真实执行条件
  shadingModels[]: unlit | baked | empirical | npr | pbr | custom
  workflow: 基线工作流或专项工作流
  nodes[]
  edges[]: producer.output → consumer.input，分支条件、类型、空间及通道
  effectComposition[]: featureId、目标槽、操作、顺序、中性值
  outputContract[]: 每个 Pass 角色与分支的输出、混合、深度、裁剪和剔除语义
  unresolvedSemantics[]
  debugContract[]: 节点、观测方法、受控输入、预期与容差
```

```text
GraphNode
  id
  kind
  phase: 计算生命周期
  stage: vertex | fragment | raster | external
  passRoles[]
  condition: 生效的工作流、开关或恒真
  origin: inherited | added | modulated
  inputs[]
  outputs[]
  dependsOn[]
  reads[]
  writes[]
  preconditions[]
  requiredCapabilities[]
  fallbackBehavior
  debugChannels[]
  validationStage
  sourceIntentFields[]
  sourceEffectLayerId: 对应 featureId，纯基线节点为空
```

为每个输出从后向前追踪输入来源，再正向检查变化如何传播。最小 Unlit 可只含常量颜色与输出；不要为了填表制造空的光照、法线或自发光阶段。以下是可组合的语义，不是每条路径都要执行的固定栈：

| 计算域 | 示例节点与槽位 | 约束 |
| --- | --- | --- |
| 输入与几何 | 几何、时间、顶点流 → `geometry.position`、`geometry.normal` | 标明空间与单位；形变后追踪法线、深度、投影及轮廓 |
| 坐标与采样 | UV 变换、投影、噪声、通道解包 → `sample.base`、`mask.coverage` | 标明 UV 集、通道、颜色空间和采样阶段；不同坐标不可混读 |
| 材质与着色 | 常量着色、烘焙解码、经验反射、分段映射、库光照 → `surface.*`、`shading.color` | 只要求所选分支实际消费的能力；保留基线光照入口 |
| 效果与覆盖 | 遮罩、溶解、边缘光、透明度 → `emission.*`、`alpha.coverage` | 接入位置由依赖决定，裁剪可先于光照，不把所有效果追加到最终颜色 |
| 合成与输出 | 雾、预乘、颜色、深度、阴影、描边 → `output.*` | 分清片元写值与硬件混合。仅深度路径无需虚构 RGB；不强加透明公式 |

## G2. 依赖、分支与冲突

1. 节点 ID 在图内唯一。为每个输入指定常量、外部输入或生产节点；`edges` 是连线依据，`dependsOn` 由入边推导。绑定时核对类型、维度、坐标空间、线性/显示空间和通道语义；转换必须显式建节点。顶点到片元的值经插值接口传递，禁止反向读或把另一 Pass 的临时量当成本 Pass 输入。
2. 按可达分支做拓扑排序。检验每个消费者被启用时上游都可用，互斥生产者必须有明确选择条件及关闭路径。每个分支的必需输出可追溯到合法输入。无来源、非法跨阶段读取、依赖环或同时写同一版本一律阻断；外部历史纹理需真实生产者证据，不凭空拆环。
3. 同槽连续修改用版本化槽位和显式合成节点，例如 `color@0 → tint → color@1 → rim → color@2`。记录混合因子、操作顺序与关闭行为；可交换性没有证据时不重排。需求与基线不能确定且结果有差异时先澄清。PBR 的排序门禁及生命周期限制仅约束其专项路径。
4. 共享形变或覆盖语义在所有相关 Pass 分别核验；不能因颜色 Pass 可见就推断深度、描边或阴影正确。新增节点需有可观察的下游输出，保留契约中的关闭分支不等于未使用代码。缺少必要语义不得仅靠空节点或恒等替代放行。

## G3. 按节点解析工程能力

两条路线都按[载体契约](render-carriers.md)与[资源依赖](render-resources.md)核对每条输入边的生产条件与生存期；UI、精灵或相关混合路径追加 [UI / 2D 契约](ui-2d.md)。分开记录工程绑定与 Web 替代，逐组合生成验证项。

参考路线用 `ReferenceShaderProfile`，PBR 用 `ProjectShaderProfile` 和专项必需项。按节点、Pass、工作流核验能力并把实现证据放在图外：

```text
ResolvedSemanticGraph
  graphId
  status: resolved | degraded | blocked
  selectedNodes[]
  omittedNodes[]: 可选项及原因，不删除继承契约
  fallbackNodes[]: 替代语义、视觉影响、批准依据
  resolvedRenderState[]
  requiredProjectAnchors[]: nodeId、Pass、变体、文件 revision、结构与读写位置
  unresolvedCapabilities[]
  evidence[]
  validationPlan[]: 阶段、nodeIds、受控变量、期望、证据类型及覆盖限制
```

- `not_required` 只用于本路径从未要求的能力。必需能力未知、无可用锚点、硬规则冲突或 G2 不成立 → `blocked`。仅允许有证据且不破坏基线的可选替代；列明损失，重新检查下游依赖，按 Step 6.5 明确批准后方可写入。禁止用降级绕过必需功能。
- 区分工程实现能力与 Web 复现能力。工程支持但预览不提供的输入标明验证缺口，不删节点、不换算法；未完成的必需验证阻断最终 PASS。
- 把已解析节点投影到[效果设计](effect-design.md)，每项计划关联节点 ID、具体锚点与验证项。若算法设计改变语义、输入、顺序或分支，回到 G1 更新同一任务的图版本，重做 G2–G3 和受影响的确认。源码或配置 revision 漂移使相应解析与证据失效。

## G4. 从图导出验证阶段

先核验[绘制调度](pass-scheduling.md)。依赖真实附件的序列验证前缀和最终合成，语义阶段不等同于绘制次数。按[程序化与 SDF](procedural-sdf.md)补充坐标、符号、空间误差、未命中与终止边界样本；按[移动平台规范](mobile-optimization.md)检查目标精度和质量分支。数值或颜色探针只证明实际观测量。

按拓扑依赖合并可共同观察的节点，先基线，再一次改变一个假设，最后检查组合与关闭恢复。每阶段列出所选节点及分支、固定输入、扫描变量、预期变化区域、禁止变化项和可用证据。无需每节点都新增调试开关；可用源码、编译诊断、数值或图像，但静态证据不能替代视觉目标。以下为条件示例，不是项目规范：

| 示例路径 | 图与验证顺序 | 专项判据 |
| --- | --- | --- |
| Unlit 网格 | UV → 采样 → 颜色调制 → 输出 | 固定非黑纹理扫描颜色，关闭调制恢复基线；无主光也可执行 |
| 透明特效 | 时间与 UV → 扭曲 → 遮罩 × 顶点色 → 颜色及覆盖 → 混合 | 固定时间对照，扫描遮罩，再换背景核对预乘或加法；不得重复乘 Alpha |
| 烘焙场景 | 次级 UV 与缩放偏移 → 光照贴图采样及解码 → 与底色合成 | 分别核验坐标、解码和曝光；缺少真实烘焙输入不能声称验证通过 |
| 经验材质 | 法线与光向 → 漫反射；按需加入视向与高光 → 合成 | 分开扫描光向和高光指数；MatCap 改用视空间法线与查表，不强制主光 |
| NPR | 光照或遮罩 → 阶梯/Ramp → 色带；可选独立轮廓路径 | 扫描阈值两侧、色带与轮廓宽度；轮廓 Pass 单独留证 |
| 顶点形变 | 时间与权重 → 顶点偏移 → 裁剪空间 → 各关联输出 | 零振幅恢复、固定时刻极值、受影响的深度及投影一致性 |
| 明确 PBR | 按专项节点、读写槽位和 Stage 0–10 展开 | 仅此路线执行专项固定阶段；其余模型按实际分支取证 |

输出简明的模型、主要依赖链、未决项和阶段结果；内部保留完整图与证据。`PASS`、`REVISE`、`BLOCKED` 仍按[主流程](../SKILL.md)判定。
