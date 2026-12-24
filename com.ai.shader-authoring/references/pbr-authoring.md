# PBR 专项：意图、语义图与能力解析

仅在用户明确选择 PBR 后执行。Step 1 已确定用途与工程约束；Step 4 按[参考协议](reference-authoring.md)的 ReferenceSet 规则核验唯一结构基线、适用规范与局部参考，不运行参考路线的意图或计划。Step 5 后按[效果设计](effect-design.md)映射已解析节点，再返回[主流程](../SKILL.md) Step 6。此处的阶段顺序仅在 Step 8 执行。

## Step 2：构建 Material Intent（仅 PBR 路线）

创建以下字段。结构化字段是机器真值；受控自然语言摘要只是其可读投影。

```text
MaterialIntent
  identity
    requestId
    originalRequirement
    controlledSummary
  scope
    category: material
    workflow: metallic_roughness
    targetDescription
  surface
    baseColor
    metallic
    roughness
    normal
    ambientOcclusion
    emission
  effects
    orderedLayers
      id
      kind: dissolve | pulse_emission | fresnel_rim
      enabled
      inputs
      modulationTargets
      compositionOrder
      timeDependency
      requiredCapabilities
      unsupportedReason
  alpha
    blendMode: opaque | alpha_blend
    alphaClipEnabled: true | false
    alphaSource
    alphaClipThreshold
  textures
    semantic
    source
    channel
    requiredness
  assumptions
    value
    source: explicit | default | inferred
    rationale
    confidence
  constraints
    supported
    excluded
    projectDependent
  acceptanceIntent
    visibleTargets
    testMatrixOverrides
    expectedDebugChannels
```

### 受控自然语言摘要模板

```text
为 {对象描述} 生成 {不透明或透明} 的标准金属度-粗糙度 PBR 材质。
基础色为 {颜色或纹理来源}；金属度为 {值或贴图来源}；粗糙度为 {值或贴图来源}。
法线为 {关闭或来源与强度}；AO 为 {关闭或来源与强度}；自发光为 {关闭或颜色与强度}。
Alpha 使用 {来源}；Alpha Clip 为 {关闭或阈值}；透明混合为 {关闭或 SrcAlpha OneMinusSrcAlpha}。
默认项：{按字段列举默认值和理由}。
不支持或未实现项：{按字段列举}。
验收目标：{可观察视觉目标}。
```

### 宽松补全策略

自动补全，但必须在 `assumptions` 中记录：

- 未指定金属度：`0`。
- 未指定粗糙度：采用项目可配置的中等粗糙默认值。
- 未指定透明：不透明。
- 未指定法线、AO、自发光：关闭，除非项目 Profile 或已提供资产明确要求启用。
- 未提供贴图：使用材质常量参数，不生成虚构资产路径。
- 描述了细节但未提供贴图：记录为资产需求，不擅自生成程序噪声或额外算法。

### 必须澄清的情况

- 同时出现互相矛盾的 Alpha 来源、贴图语义或渲染路径描述。
- 同一纹理被要求作为互不兼容的贴图类型，且没有明确通道规则。
- 用户要求首期不支持的折射、透明排序修正、透明阴影或深度预通道，并且它是视觉目标的必要条件。
- 无法判定需求是材质、特效还是后处理。

## Step 3：套用 PBR 节点与约束

按下文的排序门禁先确认启用效果的顺序，再按[通用渲染语义图](rendering-semantic-graph.md) G1–G2 构建唯一的 `RenderingSemanticGraph`。本路线 `route=pbr`，基础模型为 `pbr`，`workflow=metallic_roughness`，额外保留真实基线的工作流与分支。以下节点、阶段编号、公式和槽位只用于本专项，不能作为其他模型的最低能力要求。

### 基础节点词表

```text
GeometryInput
  Position
  WorldNormal
  ViewDirection
  UV
  TangentBasis

MaterialInput
  BaseColor
  Metallic
  Roughness
  Normal
  AmbientOcclusion
  Emission
  Alpha

SurfaceBuild
  SurfaceParameters

Lighting
  DirectDiffuse
  DirectSpecular
  IndirectDiffuse
  IndirectSpecular
  EmissionContribution
  LitColor

OutputControl
  AlphaClip
  OpaqueOutput
  AlphaBlendOutput
```

### 效果节点词表

每个 `MaterialIntent.effects.orderedLayers` 中启用的层均展开为一个或多个带 `sourceEffectLayerId` 的节点；图不得凭空加入用户未请求的效果。

```text
EffectInput
  EffectMask
  EffectParameter
  TimeSignal

Dissolve
  DissolveMask
  DissolveThreshold
  DissolveCoverage
  DissolveEdgeBand
  DissolveEdgeEmission

PulseEmission
  PulseWave
  PulseIntensity
  PulseEmission

FresnelRim
  FresnelFactor
  FresnelRimEmission

EffectCompose
  EffectAlphaCompose
  EffectSurfaceCompose
  EffectEmissionCompose
```

节点语义：

- `DissolveMask` 从显式遮罩、贴图通道或常量取得连续遮罩值。
- `DissolveThreshold` 根据阈值和可选时间变化生成裁剪边界；它不直接决定最终输出。
- `DissolveCoverage` 生成 `alpha.coverage` 的候选修改；只有其被后续组合节点消费时，才会影响 Alpha Clip 或透明 Alpha。
- `DissolveEdgeBand` 生成溶解边缘带；`DissolveEdgeEmission` 将该边缘带转换为可组合的发光贡献。
- `PulseWave` 仅表达时间函数的归一化输出；`PulseIntensity` 将其转换为强度或调制因子；`PulseEmission` 产生可组合发光贡献。
- `FresnelFactor` 只表示法线与视线方向得到的艺术化边缘因子，不能替代物理 BRDF 中的 Fresnel 项；`FresnelRimEmission` 产生可组合发光贡献。
- `EffectAlphaCompose`、`EffectSurfaceCompose`、`EffectEmissionCompose` 是显式的冲突消解节点：所有对同一语义槽位的多效果写入必须经过相应 Compose 节点。

### 语义槽位与生命周期阶段

```text
Phase 0  input
  geometry.*
  material.*
  effect.*

Phase 1  surface
  surface.baseColor
  surface.metallic
  surface.roughness
  surface.normal
  surface.ambientOcclusion

Phase 2  lighting
  lighting.directDiffuse
  lighting.directSpecular
  lighting.indirectDiffuse
  lighting.indirectSpecular
  lighting.litColor

Phase 3  emission
  emission.base
  emission.additive
  emission.composed

Phase 4  alpha
  alpha.base
  alpha.coverage
  alpha.clipThreshold
  alpha.composed

Phase 5  output
  output.color
  output.alpha
  output.renderState
```

- 允许 `MaterialIntent.compositionOrder` 在同一目标槽位的多个效果层之间定义顺序。
- 不允许任意跨阶段重排：节点只能读取本阶段及更早阶段的槽位；只能写本阶段或更晚阶段中已被该节点类型授权的槽位。
- 效果层必须声明 `modulationTargets` 与合成模式。`compositionOrder` 未由用户指定时，按下文默认方案预填，并且必须先向用户展示并询问是否调整。

### 默认效果排序确认门禁

只要请求包含两个及以上启用的效果层，且用户尚未明确给出效果排序，主 Skill 必须在生成 `RenderingSemanticGraph` 前展示默认排序并询问用户是否调整。不得把默认值静默写入 `MaterialIntent`。

默认方案：

```text
1. Dissolve 掩码与裁剪优先
   DissolveMask
     -> DissolveThreshold
     -> DissolveCoverage
     -> EffectAlphaCompose
     -> AlphaClip 或最终 Alpha

2. Dissolve 边缘发光
   DissolveEdgeBand
     -> DissolveEdgeEmission
     -> EffectEmissionCompose

3. Pulse 发光
   PulseWave
     -> PulseIntensity
     -> PulseEmission
     -> EffectEmissionCompose

4. Fresnel 边缘光
   FresnelFactor
     -> FresnelRimEmission
     -> EffectEmissionCompose

5. 最终合成
   emission.base
     -> DissolveEdgeEmission
     -> PulseEmission
     -> FresnelRimEmission
     -> EmissionContribution
     -> Final Color
```

对应的默认局部顺序为：

```text
alpha.coverage / alpha.clipThreshold
  dissolve: order 10

emission.additive
  dissolve edge: order 20
  pulse emission: order 30
  fresnel rim emission: order 40
```

对外确认格式：

```text
检测到多个材质效果。默认按以下顺序合成：
1. 溶解掩码与裁剪优先；
2. 溶解边缘发光；
3. 呼吸光以加法叠加至 Emission；
4. 菲涅尔边缘光以加法叠加至 Emission。

是否需要调整效果顺序、某个效果的叠加方式，或指定一个效果调制另一个效果？
```

- 用户确认“不需要调整”时，主 Skill 将上述顺序与操作显式写入 `MaterialIntent.effects.orderedLayers` 和各目标的 `EffectCompositionRequest`，其 `source` 标记为 `default_confirmed`。
- 用户提出调整时，按用户的局部目标顺序生成 `EffectCompositionRequest`；允许例如 `Pulse` 调制 `Fresnel` 强度，但必须明确目标、操作和依赖关系。
- 仅一个启用效果层时，不弹出排序确认；仍记录其默认操作和 `source = default_single_layer`。
- 用户描述已经包含顺序语义时，例如“先溶解再出现边缘光”，视为显式排序；仅回显解析结果供确认，不再询问是否采用默认。
- 用户拒绝确认且未提供排序时，返回 `BLOCKED`，不得进入代码计划。

### 可排序效果层与冲突规则

`compositionOrder` 不是简单整数列表，而是效果层对一个或多个目标槽位提出的有序写入请求：

```text
EffectCompositionRequest
  effectLayerId
  target: surface.baseColor | emission.additive | alpha.coverage | alpha.clipThreshold
  operation: add | multiply | replace | min | max | lerp
  order: integer
  requiresBefore: effectLayerId[]
  requiresAfter: effectLayerId[]
  condition: always | surviving_fragments_only | clipped_edge_only
```

解析规则：

1. 先按 `target` 分组，再将 `order`、`requiresBefore` 与 `requiresAfter` 解析为局部有向图。
2. `order` 相同且无显式依赖的两个 `replace` 操作构成冲突，返回 `BLOCKED`；不得依赖模型的隐式顺序。
3. 同序 `add` 可交换；同序 `multiply` 可交换；`add` 与 `multiply` 不可交换，必须由显式顺序或合成节点表达。
4. `min`、`max` 仅可用于 `alpha.coverage`、`alpha.clipThreshold` 或明确标注的标量效果参数；不允许用于最终 LitColor。
5. `lerp` 必须声明权重来源、输入 A/B 和覆盖对象；缺失时返回 `BLOCKED`。
6. 解析后的每个目标必须生成唯一 Compose 节点，Compose 节点的输入顺序就是该目标的最终效果顺序。
7. 层的全局 `compositionOrder` 仅是默认局部顺序；当同一层写多个目标时，各目标可有不同的实际位置。

### 首期效果层的合法读写范围

| 效果层 | 必需读取 | 可写目标 | 禁止写入 |
|---|---|---|---|
| dissolve | `material`、可选 `effect.time` | `alpha.coverage`、`alpha.clipThreshold`、`emission.additive` | `lighting.*`、`output.renderState` |
| pulse_emission | `effect.time`、层参数 | `emission.additive`、显式声明时 `emission.base` | `alpha.*`、`lighting.*`、`output.renderState` |
| fresnel_rim | `geometry.worldNormal`、`geometry.viewDirection`、层参数 | `emission.additive`、显式声明时 `surface.baseColor` | `alpha.clipThreshold`、`lighting.*`、`output.renderState` |

- `dissolve` 可以参与透明 Alpha 与 Alpha Clip，但它不能改变 `blendMode`、`ZWrite` 或 Render Queue。
- `pulse_emission` 和 `fresnel_rim` 默认以 `add` 贡献 `emission.additive`；若用户要求调制其他效果，必须在对应 `EffectCompositionRequest` 中显式指向目标与操作。
- “仅保留的片元才发光”通过 `condition = surviving_fragments_only` 表达。实现上由效果发光链依赖 Alpha Clip 判定语义，但图仍保持无循环：裁剪判定读取已组合覆盖值，最终输出只消费仍存活片元的颜色。

### 必须遵守的基础组合与输出规则

1. 统一从 `MaterialInput` 构建 `SurfaceParameters`；任何 `surface.*` 效果修改都必须在该节点之前或通过明确的 `EffectSurfaceCompose` 回写。
2. `LitColor = DirectDiffuse + DirectSpecular + IndirectDiffuse + IndirectSpecular`；效果发光不混入直接或间接光计算。
3. `EmissionContribution = emission.composed`，其中 `emission.composed = emission.base + 按顺序组合的 emission.additive`，除非具体 Compose 节点明确了乘法或替换语义。
4. 最终颜色为 `output.color = lighting.litColor + EmissionContribution`。
5. AO 只能作用于图明确允许的间接光路径，不能成为任意全局乘法。
6. Alpha 从指定常量、Base Color Alpha 或独立遮罩通道读取，形成 `alpha.base`；效果仅可通过 `EffectAlphaCompose` 影响 `alpha.coverage` 或 `alpha.clipThreshold`。
7. 启用 Alpha Clip 时，使用 `alpha.composed` 与最终 `alpha.clipThreshold` 执行片元裁剪。启用效果不自动开启 Alpha Clip；`MaterialIntent.alpha.alphaClipEnabled` 必须为真或效果层显式声明其为必需前置条件。
8. `blendMode = opaque` 时，采用 `OpaqueOutput`；`blendMode = alpha_blend` 时，采用 `AlphaBlendOutput`，渲染状态固定为 `Blend SrcAlpha OneMinusSrcAlpha` 与 `ZWrite Off`。
9. Alpha Blend 与 Alpha Clip 同时开启时，阈值以下完全丢弃，阈值以上使用最终连续 Alpha 混合。
10. 折射、透明阴影、排序修正、深度预通道不得被加入图；任何效果层也不得间接引入这些能力。

### 默认图与效果图的关系

无效果层时，基础图为：

```text
GeometryInput + MaterialInput
  -> SurfaceParameters
  -> DirectDiffuse + DirectSpecular + IndirectDiffuse + IndirectSpecular
  -> LitColor
MaterialInput.Emission
  -> EmissionContribution
LitColor + EmissionContribution
  -> OutputControl
```

效果层被插入为显式子图，而不是直接覆盖基础节点。例如：

```text
DissolveMask -> DissolveCoverage -> EffectAlphaCompose -> AlphaClip
DissolveEdgeBand -> DissolveEdgeEmission -> EffectEmissionCompose
PulseWave -> PulseIntensity -> PulseEmission -> EffectEmissionCompose
WorldNormal + ViewDirection -> FresnelFactor -> FresnelRimEmission -> EffectEmissionCompose
EffectEmissionCompose -> EmissionContribution -> Final Color
```

### 节点元数据与验证要求

每个节点使用通用 `GraphNode` 契约；专项 `phase` 对应上述生命周期，`stage` 标明实际执行位置。每个效果子图至少提供一个可观察 Debug 通道：

```text
dissolve
  dissolve_mask
  dissolve_coverage
  dissolve_edge_band

pulse_emission
  pulse_wave
  pulse_emission

fresnel_rim
  fresnel_factor
  fresnel_rim_emission
```

能力不足、非法跨阶段读写、目标槽位冲突、效果顺序循环或缺少必要 Compose 语义时，图构建必须返回 `BLOCKED`；不得静默重排或删除用户请求的效果。

## Step 4：基于知识库确认当前任务的 Shader 锚点与实时能力

本步骤不是重新扫描全项目或构建知识库；项目级环境、Shader Library、样本语料、工程风格和能力目录由 [`shader-knowledge-base-builder`](knowledge-base.md) 维护。

输入为已通过门禁的 `knowledgeBaseVersion`、当前 `MaterialIntent` 与 `RenderingSemanticGraph`。在任何代码计划之前，使用已解析后端的 `editorStateRead` 确认连接、项目根与编辑器状态，再通过 `assetRead`、`assetRevisionRead`、`shaderStructureInspect` 或等价只读能力实时核验知识库检索得到的目标资产与实现锚点。

输出为任务级 `ProjectShaderProfile`：它回答本次材质任务应复用哪个 Shader、Pass、函数、属性、渲染状态和 Library 函数卡片，以及它们在当前 revision 下是否依然存在和可用。

```text
ProjectShaderProfile
  knowledgeBaseVersion
  taskId
  projectStateFingerprint

  selectedBaseline
    shaderAsset
    shaderRevision
    sourceExamples
    selectionReason

  targetAnchors
    passesAndLightModes
    vertexAndFragmentEntries
    propertiesAndKeywords
    dataStructures
    includeAnchors
    renderStateAnchors

  taskInputs
    targetRenderer
    targetMaterial
    providedTextures
    missingAssets

  resolvedInterfaces
    worldPositionNormalTangentViewDirectionSources
    mainLightInterface
    additionalLightsInterface
    shadowInterface
    indirectDiffuseInterface
    indirectSpecularInterface
    reflectionProbeInterface
    brdfLutInterface
    timeInterface

  alphaAndOutput
    alphaClipConvention
    transparentPassConvention
    blendConvention
    zWriteConvention
    renderQueueConvention

  capabilityEvidence
  capabilityConfidence
  unknowns
  incrementalEvidence
```

### 本步骤的任务级核验

1. 从知识库检索基础 PBR、Alpha 路径和每个请求效果的相似 Shader 样本与 Library 函数卡片。
2. 核验候选 Shader、Include、Pass、函数、Properties、Keywords 和材质资产仍存在，记录当前 revision。
3. 为当前语义图确认精确锚点：可修改的 Forward Pass、片元入口、数据结构、材质属性块和渲染状态位置。
4. 核验任务依赖的实时能力：UV、世界法线、视线方向、主光、时间、贴图、Alpha Clip、透明混合及所需阴影路径。
5. 核验用户提供或计划引用的贴图、目标 Material、Renderer 是否存在且类型可用；缺失资产列入 `missingAssets`。
6. 将知识库结论与当前项目状态不一致、新发现的 Shader/Include 或配置变化写入 `incrementalEvidence`，请求后续知识库增量刷新；本步骤不得静默刷新知识库。
7. 未知能力必须保持 `unknown`；不得把知识库中未确认或本轮未核验的功能作为可用能力。
8. 建立风格基线：从工程样本中提取目标 Pass 的完整关键字矩阵、`Attributes`/`Varyings` 布局、渲染状态与命名约定，写入 `targetAnchors.propertiesAndKeywords`、`targetAnchors.dataStructures` 和 `targetAnchors.renderStateAnchors`，作为纪律 11 的对齐依据。
9. 工程样本同时包含工程资产与包内资产；样本语料缺少 `Packages/` 覆盖时，不得据此断言工程关键字矩阵。

### 明确不属于本步骤的工作

- 全量索引 Unity/URP/HDRP Library；
- 全工程枚举和分类 Shader 样本；
- 归纳项目编码或渲染风格；
- 发布或刷新 `ProjectShaderKnowledgeBase`；
- 写入 Shader、材质、场景或项目配置。

## Step 5：Capability Resolver

按[通用渲染语义图](rendering-semantic-graph.md) G3 将图与 `ProjectShaderProfile` 对齐，输出 `ResolvedSemanticGraph`。G4 验证计划按下文专项阶段展开，保留额外的工作流与 Pass 覆盖项。

### 处理原则

- 基础 PBR 输入、世界法线、视线方向和主光源是必需能力；缺失则 `blocked`。
- 间接漫反射、间接镜面、AO 可在明确记录的条件下做降级；不得伪造完整 IBL。
- 透明路径必须确认可以声明 `Blend SrcAlpha OneMinusSrcAlpha`、`ZWrite Off` 和透明 Render Queue；否则 `blocked`。
- Alpha Clip 必须确认属性、阈值与需要的 Pass 约定；若 ShadowCaster 约定未知，报告为能力风险，不能假定透明或裁剪阴影正确。
- 首期明确排除的功能被请求时，返回 `blocked` 或不支持说明，不进行隐式替代。

### PBR 阶段顺序

```text
Stage 0  工程与参考基线
Stage 1  几何与材质输入
Stage 2  直接漫反射
Stage 3  直接镜面反射
Stage 4  直接光组合
Stage 5  间接漫反射
Stage 6  间接镜面反射
Stage 7  间接光组合
Stage 8  自发光
Stage 9  最终颜色合成
Stage 10 法线、Alpha Clip、透明等首期扩展
```

每轮只推进一个阶段。视觉证据按 [WebGL2 视觉验证](web-visual-validation.md) 采集，明确灯光、探针、阴影、环境贴图等输入的实际来源与替代限制。若当前请求不需要某节点，记录跳过理由；必需节点缺少可比输入时不得标记通过。

## 首次执行的推荐基线

PBR 路线首个端到端用例优先选择不透明 PBR 材质，仅验证基础色、金属度、粗糙度、主光、间接光能力和低强度自发光。Alpha Clip 与透明必须作为独立扩展轮次加入，避免首次闭环同时引入材质输入、光照、裁剪、混合和排序问题。
