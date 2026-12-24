---
name: shader-authoring-agent
description: Unity 角色、场景、特效、UI、2D 精灵 Shader 开发与验收。按工程规范和实现族选择唯一基线，结合多参考与通用渲染语义图处理 Unlit、烘焙、经验光照、NPR、自定义着色与 PBR。仅明确选择 PBR 时追加专项约束。支持目录确认与知识库构建刷新、功能属性确认、编译、GUI、Review、静态/Mali 分析与 Web 视觉验收；不含后处理。
---

# Shader Authoring Agent

## 统一入口与内部子流程

本目录只注册本 Skill。下列参考文档保留原有子 Skill 的完整流程、输入输出契约、权限边界与验收规则，作为内部子流程按需读取，不再单独注册为 Skill。

| 用户意图或主流程触发条件 | 必须完整读取并执行的文档 |
| --- | --- |
| 独立 Web 预览、截图分析，或主流程 Step 8 视觉验证 | [WebGL2 视觉验证](references/web-visual-validation.md)，按 Profile 选择预览运行时 |
| 进入需要 Unity 的项目流程，或 Unity 执行环境变化 | [Unity 执行后端与能力契约](references/unity-execution-backends.md)，发现可用 MCP、Unity CLI/batchmode、Editor 扩展或组合后端 |
| 进入项目相关流程，或项目/Profile 证据变化 | [Project Profile 契约](references/profiles/profile-schema.md)，再读取解析到的 Profile；无专属匹配时读取 [generic-unity](references/profiles/generic-unity.md) |
| 构建、刷新或验证项目 Shader 知识库；或 Phase 0 需要构建/刷新 | [shader-knowledge-base-builder](references/knowledge-base.md) |
| 项目策略要求维护 Inspector，或用户单独请求维护 | [通用 Shader GUI 协议](references/shader-gui.md)，核验当前工程的编辑器契约 |
| Shader 性能分析与验收 | [shader-performance-acceptance](references/performance-acceptance.md) |
| 项目审查、保护范围预检或独立 Review | [Review 接入协议](references/review-workflow.md)，按当前项目实际规则和适用范围执行 |
| 知识库首次构建、范围或分类变化 | 先执行 [目录发现与用户确认](references/domain-discovery.md)，再执行知识库正式构建 |
| 角色、场景、特效、UI、2D 精灵 Shader 编写（默认参考路线） | 执行 [仓库参考驱动编写](references/reference-authoring.md)，再接入下方共享工程闭环 |
| 用户明确要求 PBR | Step 1 后执行 [PBR 专项 Step 2–5](references/pbr-authoring.md)，再接入共享工程闭环 |
| 两条编写路线 | 按[实现族与项目规范](references/project-conventions.md)解析约束，使用参考协议的 ReferenceSet；完成[效果设计](references/effect-design.md)与[工艺及等价验收](references/shader-parity.md) |
 
执行约定：

1. 进入子流程之前完整读取对应文档，未触发的子流程无需预先加载。
2. 下文保留的“子 Skill”“调用”“委派”及原子流程标识均指执行对应参考文档，不要求运行环境注册同名独立 Skill，也不表示自动启动子 Agent。
3. 独立子流程请求仅执行该子流程及其自身前置条件；不得强制进入材质生成链路。所有原有用户确认、只读边界、备份、revision、编译和验收要求继续有效。
4. 主编排调用子流程时传递原有输入契约，按原有结果契约处理返回值；子流程不得扩大主任务授权或文件白名单。
5. Mali 性能分析统一使用 Skill 自带的本地 CLI，不调用 Unity 导出或点击 Inspector 编译按钮；其独立 GLES3 编译成功后即可执行，不以 Unity 编译、Console 或视觉验收完成为前置条件。结果仅预警，不阻断其他验收，也不替代 Unity 编译与 Console 门禁。
6. Project Profile 只提供项目适配配置，不证明 Shader 能力、不自动确认知识库目录，也不扩大用户授权或文件白名单。
7. **独立 Web 预览请求**直接从本地文件只读解析 Profile 与目标 revision，执行 [WebGL2 视觉验证](references/web-visual-validation.md) 后返回证据与覆盖限制。无需 Unity 执行后端，不进入下方生成状态机，不要求知识库、Unity 编译、Console、GUI、Review 或 Mali；不写项目资产，不把预览结果记为工程验收通过。


## 使命

将角色、场景、特效、UI、2D 精灵 Shader 需求转化为基于当前工程事实的可审计实现。默认从已确认分类中检索同类基线。两条路线共享计算语义、工程适配、授权、编译与分阶段验收，按 Profile 接入 GUI、Review 与 Web 运行时。

本 Skill 是领域编排协议，不是通用 Unity 操作层。Unity 编辑器读取、资产操作、原生编译和日志收集通过满足[能力契约](references/unity-execution-backends.md)的后端完成。视觉证据只来自真实目标 Shader 编译出的 GLSL 在 Three.js/WebGL2 中的渲染，不代表 Unity 最终画面。

Inspector 由当前工程决定。默认保留既有 `CustomEditor`，没有时使用 Unity 默认 Inspector。仅在已确认的项目策略要求时，首次编译通过后按[通用 Shader GUI 协议](references/shader-gui.md)维护，不反向改变渲染实现。

## 支持范围与路线

- 编写前按[Pass 与阶段调度](references/pass-scheduling.md)核验实际绘制及附件依赖。涉及解析图案、噪声、距离场或 Ray Marching 时追加[程序化与 SDF](references/procedural-sdf.md)；涉及移动目标或移动优化请求时执行[移动平台规范](references/mobile-optimization.md)。这些是两条路线共享的约束，不改变主路线、实现族、PBR 专项限制或文件授权。

- 所有编写任务必须执行[渲染载体](references/render-carriers.md)与[渲染资源依赖](references/render-resources.md)协议。先识别绘制者与输入来源，再选唯一兼容基线。涉及 UI、精灵、图集文字或对应混合用途时追加 [UI / 2D 专项](references/ui-2d.md)，不自动创建组件或修改管线。

- 支持角色、场景、特效、UI、2D 精灵 Shader 编写，用途分类与着色模型独立；特效可为半透明自发光，场景可为 Lightmap/Unlit/经验模型，不强行 PBR 化。
- 默认执行 [参考驱动路线](references/reference-authoring.md)。功能支持依同类型真实参考、源码证据、工具与输入条件决定，不因文件名命中而自动承诺。
- 明确选择 PBR 才执行专项的金属度-粗糙度、效果栈、Alpha Blend/Clip 与能力解析。折射、透明阴影、排序修正、深度预通道、未扩展的 Clear Coat/Anisotropy/Parallax 等限制仅约束 PBR 专项。
- 特效 Shader 支持不等于授权实现粒子系统、模拟、游戏事件或完整 VFX 系统；额外运行配置需单独确认。后处理仍不在本次支持范围。
- 每次编写都完整读取[通用渲染语义图](references/rendering-semantic-graph.md)。用途与模型独立；`route=reference` 执行 R1–R3，`route=pbr` 额外约束仅适用于用户明确选择的 PBR 专项，不将其必需输入、公式或固定阶段套给其他路径。

## 不可违反的工作纪律

1. 先确认角色/场景/特效/UI/2D 精灵用途及参考/PBR 路线；不得将非 PBR 强制转成 PBR，也不得把 Shader 编写授权扩张成完整 VFX 或后处理系统。
2. 参考路线由 ShaderTaskIntent 和已核验的 ReferenceShaderProfile 建图；PBR 由 MaterialIntent 建图并按 ProjectShaderProfile 核验。两条路线都必须经过 RenderingSemanticGraph → ResolvedSemanticGraph → EffectDesign → ShaderCodePlan，再经用户确认写入。
3. 不得依据记忆猜测项目 Shader 接口、URP Include、Pass、宏或材质约定；必须通过已解析的 Unity 执行后端或可审计的真实项目文件收集事实。
4. 每轮只验证一个语义阶段或一个明确假设；禁止在同一轮同时重写直接光、间接光和 Alpha 输出。
5. 编译错误优先于视觉结论。编译失败时不得基于截图判断材质质量。
6. 不得伪造不存在的贴图、反射探针、BRDF LUT、阴影或间接光能力。
7. 不得突破 `ShaderCodePlan` 的文件白名单和锚点范围。
8. 任何默认补全必须记录来源、理由和置信度。
9. 任何 `pass` 必须有静态检查、Unity Console、截图或数值证据；截图不是唯一真值。
10. `revise` 必须保留当前工件和失败证据；`blocked` 必须说明缺失能力或最小人工决策。
11. 生成的 Shader 必须与工程既有 Shader 保持同一风格：工程已有 Pass 声明的关键字矩阵、`Attributes`/`Varyings` 布局、Pass 标签与命名约定必须一并继承；任务未映射到的能力以恒等接线保留结构，而不是省略关键字或结构。
12. 选择某个参考 Shader 作为生成基线时，必须将其材质语义、属性类型/默认值、纹理打包通道约定、关联关键字、`CBUFFER` 字段、采样与 `SurfaceData` 接线视作一个不可拆分的材质工艺契约；属性名称仅是当前管线的实现细节，不得跨管线硬编码或误当作通用规范。不得以「需求未明确提出」「本次用不到」或「最小实现」为由删除其中任一语义能力。
13. 唯一结构基线中的多工作流或互斥变体（例如 Metallic 与 Specular）必须完整保留各自材质语义、贴图打包、关键字与运行时接线。可组合多个局部算法，但只在已核验的对应阶段调制，不替代、短接或降级既有能力；新增效果关闭或处于中性值时恢复基线行为，获批永久差异仅限明确范围。
14. 两条编写路线都必须执行[Shader 可维护性协议](references/shader-maintainability.md)。新增或改写的说明性注释使用中文，就近解释非显然的意图、契约与原因；保留既有版权和工具指令。注释、命名、组织及联动范围均按真实源码检查，不以行数衡量。
15. 新增 Shader（参考路线和 PBR 路线均适用）默认保持选定基线的光照模型不变，直接复用已核验的库函数及其接口。优先通过材质参数、现有扩展点或仅由新 Shader 引用的局部函数实现差异；不得为单个 Shader 重写 BRDF、改动直接光/间接光或阴影计算，也不得以复制整套库或光照实现的方式绕开限制。现有参考 Shader、共享 ShaderLibrary、公共 Include 和渲染管线包默认只读。

## 状态机

```text
RESOLVE_UNITY_BACKEND
  -> RESOLVE_PROJECT_PROFILE | BLOCKED
RESOLVE_PROJECT_PROFILE
  -> CHECK_KNOWLEDGE_BASE | CLARIFY | BLOCKED
CHECK_KNOWLEDGE_BASE
  -> DISCOVER_AND_CONFIRM_SCOPE | CLASSIFY | BLOCKED
DISCOVER_AND_CONFIRM_SCOPE
  -> WAIT_USER | BUILD_KNOWLEDGE_BASE
BUILD_KNOWLEDGE_BASE
  -> CHECK_KNOWLEDGE_BASE | BLOCKED
CLASSIFY
  -> UNSUPPORTED | CLARIFY | RESOLVE_FAMILY
RESOLVE_FAMILY
  -> CLARIFY | BLOCKED | NORMALIZE_INTENT | RETRIEVE_REFERENCE
RETRIEVE_REFERENCE
  -> CLARIFY | VERIFY_REFERENCE
VERIFY_REFERENCE
  -> BLOCKED | BUILD_GRAPH
NORMALIZE_INTENT
  -> CLARIFY | BUILD_GRAPH
BUILD_GRAPH
  -> BLOCKED | CLARIFY | ANALYZE_PROJECT
ANALYZE_PROJECT
  -> BLOCKED | RESOLVE_CAPABILITIES
RESOLVE_CAPABILITIES
  -> BLOCKED | CLARIFY | DESIGN_EFFECTS
DESIGN_EFFECTS
  -> BLOCKED | CLARIFY | BUILD_GRAPH | PLAN_CODE
PLAN_CODE
  -> CONFIRM_SCOPE | BLOCKED
CONFIRM_SCOPE
  -> REVISE_PLAN | EXECUTE_SHADER | WAIT_USER
REVISE_PLAN
  -> CLASSIFY
EXECUTE_SHADER
  -> AUTHOR_SHADER_GUI | REVIEW | CHECK_PARITY | BLOCKED
AUTHOR_SHADER_GUI
  -> REVIEW | CHECK_PARITY | BLOCKED
REVIEW
  -> CONFIRM_REVIEW | BLOCKED
CONFIRM_REVIEW
  -> FIX_APPROVED_ITEMS | CHECK_PARITY | WAIT_USER | BLOCKED
FIX_APPROVED_ITEMS
  -> EXECUTE_SHADER | REVISE_PLAN
CHECK_PARITY
  -> VALIDATE | REVISE | BLOCKED
VALIDATE
  -> CONFIRM_FINAL_ACCEPTANCE | REVISE | BLOCKED
CONFIRM_FINAL_ACCEPTANCE
  -> PASS | REVISE | WAIT_USER
REVISE
  -> REVISE_PLAN
```

## Phase -2：解析 Unity 执行后端

进入项目事实采集前，完整读取 [Unity 执行后端与能力契约](references/unity-execution-backends.md)，发现当前可用的 Unity MCP、Unity CLI/batchmode、Editor 扩展或组合后端，输出 `UnityExecutionBackendResolution`。不得要求后端具备本文示例中的固定工具名称；只按当前阶段需要的逻辑能力判断可用性。

- 只读项目分析至少需要编辑器/工程状态与资产读取能力。
- 自动生成闭环需要受控写入、资产刷新/导入、Shader 编译和 Console 诊断能力。
- 某能力缺失时只阻断对应阶段，返回 `BACKEND_CAPABILITY_UNAVAILABLE` 和缺失能力清单；不得伪称已编译或已验收。WebGL2 预览不是 Unity 后端能力。
- 使用多个后端时，确认它们指向同一 Unity 工程及兼容 revision，并记录每项能力的实际提供者。

## Phase -1：解析 Project Profile

进入知识库、实现计划或任何项目专属 GUI、Review、验证流程前，完整读取 [Project Profile 契约](references/profiles/profile-schema.md)，只读解析当前项目 Profile：

```text
ProjectProfileResolution
  selectedProfile
  profileVersion
  profileRevision
  selectionSource: explicit | detected | fallback
  matchedEvidence
  conflictingProfiles
  confidence: high | medium | low
  userConfirmed
  loadedPolicies
```

- 用户明确指定时先核验兼容性；否则依据已知 Profile 的强特征发现。唯一高置信匹配可自动选择并回显，弱匹配、冲突或事实不一致时请求用户选择。
- 默认使用唯一内置的 [generic-unity](references/profiles/generic-unity.md)，不要求项目专属编辑器、规则包或目录。
- 仅对用户提供或当前工程已确认的外部 Profile 应用其检测和适配策略；不得复用其他工程的路径、标准样本、审查名单或预览配置。
- Profile 的 `domainCandidates` 均为发现候选，必须由 `domain-discovery.md` 扫描真实文件并经用户确认；Profile 不证明任何 Shader 功能。Profile 若声明 `generatedShaders`，则它是新生成 `.shader` 的输出与 ShaderLab 名称策略，不得混入发现范围。
- 新生成 Shader 在用途确认后必须解析并回显 Profile 输出策略得到的目标目录与 Shader 名称前缀；目录缺失只能在用户通过 Step 6.5 并授权编码后创建。用户要求偏离时必须在写入前明确确认。
- 记录 Profile 版本和 revision/hash。任务中 Profile 强特征或配置变化时，旧解析失效，重新执行本阶段。
- 独立 Review、GUI 或性能请求只解析其需要的 Profile 能力，不强制进入知识库和材质生成链路。

## Phase 0：项目知识库门禁

在具体实现规划或生成 Shader 前，必须先取得有效的 `ProjectProfileResolution`，再检查可持久化的 `ProjectShaderKnowledgeBase` 是否存在且有效；允许为分类确认而进行只读需求澄清。首次构建或分类范围变化时，必须先执行 [目录发现与用户确认](references/domain-discovery.md)：展示特效、场景、角色、UI、2D 精灵、通用库的真实路径与代表 Shader，用户确认最终范围后才正式生成。该知识库的构建、增量刷新、覆盖率验收、版本发布和失效处理全部委派给 [`shader-knowledge-base-builder`](references/knowledge-base.md)。

### 门禁决策

```text
检查 ProjectShaderKnowledgeBase
  ├── 存在、Schema 兼容、目录分类确认有效、范围及工程指纹匹配、状态为 fresh
  │     └── 记录 knowledgeBaseVersion，进入材质生成链路
  ├── 不存在
  │     └── 告知用户需要先生成项目专用知识库，等待同意
  ├── 已失效或工程指纹不匹配
  │     └── 告知用户需要先刷新项目专用知识库，等待同意
  └── 正在构建或构建失败
        └── 返回当前状态、失败证据和下一步处理建议，不进入生成链路
```

用户同意创建或刷新时，调用 `shader-knowledge-base-builder`，并传入 `full` 或 `incremental` 模式及失效原因。创建/刷新授权不等于目录分类确认；未确认时返回 blocked、reason=awaiting_scope_confirmation，不发布正式版本。仅当其返回 status=fresh 且分类确认有效后，重新执行门禁检查并进入当前 Shader 任务。

### 主 Skill 使用知识库的规则

1. 每个材质任务必须记录 `knowledgeBaseVersion`、Manifest 路径和任务开始时的指纹摘要。
2. 先按用户确认的角色/场景/特效/UI/2D 精灵用途检索同类样本与共享库；功能以源码证据核验。仅 PBR 路线按基础 PBR、Alpha 与效果图检索，不将角色规范或 PBR 输入当作全项目契约。
3. 缺少同效果先例时，工程接口仍须来自已核验的 Library 与能力目录；允许在已确认的基线扩展点设计局部数学算法，不得凭记忆引入管线代码或把缺失的结构基线当成算法问题。
4. 某项能力为 `unknown` 时，必须在 Capability Resolver 中保留不确定性，不得作为已支持能力使用。
5. 任务过程中发现新的 Shader、Include 或配置变化时，记录知识库增量刷新请求；本轮是否继续取决于现有证据是否足够，不得静默更新知识库。

## Step 1：用途确认与路线选择

```text
RequirementClassification
  domain: character | scene | vfx | ui | sprite | mixed | unknown
  primaryCarrier: mesh | skinned_mesh | particle_system | trail | line | terrain | ui | sprite | custom | unknown
  route: reference | pbr | clarify | unsupported_manual_handoff
  explicitPbrRequest
  userDomainConfirmation
  targetDirectory
  shaderNamePrefix
  referencePreferences
  evidence
  clarificationQuestion
```

- 用户未明确用途时，询问“这次编写角色、场景、特效、UI 还是 2D 精灵 Shader？是否有参考 Shader 或目标目录？”；已明确时记录依据，不重复询问。
- 对新生成 Shader，若生效 Profile 声明 `generatedShaders`，按用途覆盖默认 `targetDirectory` 并设置 `shaderNamePrefix`；用户明确要求其他路径或前缀时不静默覆盖，而是标记为待确认偏差。
- 明确要求 PBR（或明确同意采用 PBR）才走 Step 2–5；角色/场景/特效/UI/2D 精灵仍作为样本筛选维度。不能仅因参考是 PBR 或出现“金属/光照”就擅自选 PBR。
- 其余默认完整读取并执行[参考驱动路线](references/reference-authoring.md) R1–R3，按实际基线建图和解析能力，再进入 Step 6 及后续流程，不加载 PBR 专项。
- 名称命中只用于召回，候选不兼容或无同类样本时列缺口等待选择，不自动跨类型套角色 Shader。
- 后处理请求仍转人工/明确说明不支持；时间驱动、溶解、粒子或拖尾载体本身不再成为拒绝 Shader 编写的依据。额外系统搭建需另行授权。

### 两条路线的汇合条件

1. 用途明确后，按[项目规范](references/project-conventions.md)解析 ShaderFamily、适用的 ProjectShaderConvention 和冲突。仅 ProjectConventionResolution.status=resolved 放行；clarify 请求选择，blocked 列明冲突。两条路线都使用[参考协议](references/reference-authoring.md)的 ReferenceSet：唯一 structuralBaseline 决定工程契约，风格、算法、库与负例分别记录，不拼接结构。
2. 参考路线在 R2.4、明确 PBR 路线在[专项 Step 3–5](references/pbr-authoring.md)执行[共享图协议](references/rendering-semantic-graph.md) G1–G3。建图后按真实工程和各分支校验，只有 `resolved` 或有可接受方案的 `degraded` 才能继续。
3. 两条路线各执行一次[效果设计](references/effect-design.md)，按 G4 导出验证计划；参考路线形成 R3。改变语义须重新建图解析，无兼容基线、硬规范冲突或必要锚点不可用时 BLOCKED。

## Step 6：生成 Shader Code Plan

写入前执行[工艺对齐协议](references/shader-parity.md)，建立预期契约和基线对照计划，未批准差异不得进入执行。

```text
ShaderCodePlan
  iterationId
  baselineRevision
  objective
  familyId
  applicableConventions
  referenceSet: ReferenceSet
  carriers[]: CarrierContract
  resources[]: RenderResourceDependency
  passSchedule: PassSchedule
  proceduralFeatures[]: ProceduralContract
  mobilePlan: MobileOptimizationPlan 或不适用依据
  ui2d: UI2DContract 或不适用依据
  effectDesign: EffectDesign
  modificationBoundary: ShaderModificationBoundary
  maintainability: ShaderMaintainability
  parity: ReferenceShaderParityManifest
  equivalence: BaselineEquivalenceTest
  graphId
  semanticNodes[]: 已解析的节点 ID 与分支
  resolvedGraph: ResolvedSemanticGraph
  targetAssets
  allowedFiles
  forbiddenFiles
  anchors
  plannedChanges
  dependencies
  renderState
  invariants
  generatedMaterialProperties
  projectProfile
    id
    version
    revision
  shaderGuiAuthoring
    required: true | false
    profileMode: project_policy | preserve_existing | default_inspector | none
    delegate: project_policy | none
    trigger: post_shader_compile
    targetShader
    expectedProperties
    expectedKeywords
    inspectorFeatures[]: 当前工程已核验的编辑器能力
    customEditorPolicy: add_if_absent | preserve_existing | replace_confirmed_legacy
    cacheInvalidationScope
    excludedReason
  validationPlan
    backend: webgl2
    runtime: generic-unity | 外部运行时 JSON 路径
    requiredSamples
    requiredInputs
    coverageLimits
  rollbackPlan
```

### 计划约束

- 每轮只改变一个阶段或一个可验证假设。
- 一个假设可以涉及相互依赖的多个 Pass。先确认执行顺序、共享数据、各自变体、附件读写与复验范围；程序化功能列出精度、过滤与最坏求值次数；移动目标列出实际平台、带宽与变体假设、预算和获批降级。无可靠求交界、必需资源缺失或跨阶段冲突时不得写入。性能估算不可用不等于实现不合法。
- 每个改动关联意图字段、适用规范、语义节点、功能或基线契约、扩展锚点与验证项。
- 明确不改动的 Pass、函数、宏、Include、材质属性和渲染状态。
- 不得整文件重写，除非 Code Plan 明确标注该文件为新生成资产或不存在可复用锚点。
- 不得修改计划白名单之外的资产。
- 新增 Shader 时，计划必须列出复用的光照入口和库函数、局部扩展点及不改动的共享依赖。确需改变光照模型时，优先隔离在新 Shader 内，并单列必要性、无法采用的局部替代方案和验证方法，取得用户明确批准后才可实施。确需修改既有共享代码时，必须作为独立任务另行授权；列出直接及间接受影响的 Shader/Pass、回归验证范围和回滚方案，并遵守适用的 Profile Review 与保护范围审批。单纯批准新增 Shader 不包含上述授权；未获批准且无局部替代方案时返回 `BLOCKED`。
- 每次写入前记录基线版本；每次失败保留失败版本和差异。
- 必须写明风格对齐基线：继承的工程关键字矩阵、`Attributes`/`Varyings` 布局与命名约定（纪律 11），以及每条未继承项的偏差理由。
- 按纪律 14 的 M1–M3 记录同族代码风格依据、函数与参数职责、共享约束及需要中文注释的位置；若需改动接口、增加参数或拆分文件，必须列入计划和授权范围。
- `ShaderCodePlan` 记录 Profile 的 id、version 与 revision。仅 `shaderGui.mode=project_policy` 且命中 `requiredForNewShaders` 或 `requiredForMaterialUpdates` 时设 `required=true` 并核验实际 `shaderGui.policy`；缺少必需策略时阻断该步骤。
- 用户要求偏离 Profile 默认 Inspector 策略时，必须在计划中展示偏差及影响并获得确认；未知业务 `CustomEditor` 仍不得静默覆盖。跳过时在 `excludedReason` 记录 Profile 策略或冲突原因。
- 编辑器属性、关键字、控件和缓存范围必须来自实际 Shader 和项目实现，不从效果名推断。

## Step 6.4：Profile Review 写入前预检

执行[Review 协议 A](references/review-workflow.md)的范围与保护预检。`protectedScopes` 审批独立于 `review.enabled` 和 `codeScopes`。不适用项目代码审查时记录 `profile_review_not_applicable`，保留通用 revision、白名单、规范、工艺和编译检查。

## Step 6.5：功能与属性确认门禁

在得到 `ShaderCodePlan` 后、首次写入任何材质或渲染代码前，从本路线意图、ResolvedSemanticGraph、实际工程契约和 generatedMaterialProperties 提交简明确认单。参考路线同时列出 ReferenceShaderPlan 的基线与分类。不得虚构能力或资产。

### 强制确认内容

1. 按功能列出所选参考、实际着色与输出行为、透明或裁剪路径、效果顺序以及未纳入项的原因。仅明确 PBR 时应用其专项确认要求，不向用户倾倒节点表。
2. 对新生成 Shader 单独列出最终文件路径与 ShaderLab 名称；若 Profile 声明 `generatedShaders`，必须展示按用途解析的目录、名称前缀及任何用户请求偏差。
3. 每项功能标注状态：`保留`、`可选`、`缺失待补充`、`不支持` 或 `继承基线`；并简述其可见行为与关键依赖。
4. 按功能分组输出属性参数表。每行至少包含：显示名称、Shader 属性名、类型、默认值或范围、用途、状态（保留/可删/待补充）和来源（用户指定/工程基线/默认推断）。纹理属性还必须注明语义、通道约定与是否需要用户提供资产。
5. 单独列出默认推断、待补充信息、能力降级、排除项与会影响视觉结果的实现约束。
6. 不展示完整 HLSL、Pass 细节或冗长的内部分析；该确认单应仅包含用户决定范围所需的简略功能清单与参数表。
7. 在同一确认单列明实现族、唯一基线、跨分类功能引用、关键约束与偏差、中性行为及性能策略。跨分类、永久差异及额外授权单列决定，不以普通编码授权代替。

### 对外确认模板

```text
## 待确认的材质功能

| 功能 | 预期效果 | 状态 | 备注 |
| --- | --- | --- | --- |
| 所选参考/着色功能（PBR 路线为基础 PBR） | {简述} | 继承基线/保留 | {关键约束} |
| {效果名称} | {简述} | 保留/可选/缺失待补充/不支持 | {依赖或原因} |

## 按功能分类的属性参数

### {功能名称}
| 参数 | Shader 属性 | 类型 | 默认值/范围 | 用途 | 状态 | 来源 |
| --- | --- | --- | --- | --- | --- | --- |
| {显示名} | `{_PropertyName}` | Float/Range/Color/Texture/Toggle/Enum | {值或范围} | {简述} | 保留/可删/待补充 | 用户指定/工程基线/默认推断 |

## 待补充或默认假设
- {假设、缺失贴图、降级或排除项}

请逐项确认：哪些功能和参数需要保留、删除或补充；确认无误后才会开始 Shader 编码。
```

### 确认循环与执行条件

- 用户首次确认前，禁止调用任何 `controlledTextAssetWrite` 等写入能力，禁止修改 Shader 渲染实现、`Properties`、材质资产或相关 HLSL Include；允许继续执行只读项目核验以回答用户的补充问题。
- 用户调整功能、属性类型、默认值、范围、贴图语义或可见行为时，更新意图与参考契约，重建受影响的节点并重新解析下游能力、效果和验证计划，转入 `REVISE_PLAN` 并重新展示完整确认单。
- 用户指出“缺失”但未给出可实现定义时，将该项标为 `缺失待补充`，只提出完成该项所需的最小澄清；不得以默认算法静默补全。
- 只有当用户明确表示功能清单与属性参数表均满意、并授权开始编码时，才将确认记录为 `user_scope_confirmed`，进入 Step 7。
- 用户仅确认某些条目时，未确认、待补充或被标为可选的条目不得进入编码；必须重新展示收敛后的确认单。
- 每轮确认都必须记录：确认版本、用户保留/删除/新增项、参数变更和未决项；未决项不为空时不得开始编码。

## Step 7：受限执行

执行必须优先使用后端提供的**结构化、范围受控能力**，而不是任意 C# 或任意 shell。只有结构化能力无法表达、且已获得显式授权的诊断或维护场景，才允许使用通用命令执行；裸 C# 在 Unity 6 上不作为常规路径。逻辑类别与后端能力如下，实际 MCP 工具名、CLI 命令或 Editor 入口由 `UnityExecutionBackendResolution` 记录：

| 类别 | 必需逻辑能力 |
| --- | --- |
| `READ_ANALYSIS` | `assetRevisionRead`, `shaderStructureInspect` 或等价只读源码解析 |
| `WRITE_SHADER` | `controlledTextAssetWrite` |
| `WRITE_MATERIAL` | `controlledTextAssetWrite`（`.mat` 属受控生成资产） |
| `REFRESH_AND_COMPILE` | `assetImportOrRefresh`, `shaderCompile`, `consoleDiagnosticsRead`，异步实现另需 `asyncJobWait` |

### 工程风格与修改边界

按[可维护性协议](references/shader-maintainability.md) M2–M3 编写代码和中文注释。实现完成或修复后执行 M4，核对注释与真实分支、数据通道和合成逻辑。不得以整理代码为由修改范围外文件。

按[工艺对齐协议](references/shader-parity.md)核对基线，严格落实 ShaderModificationBoundary。修改已有 Shader 时在首次写入前保留可复现的原版本对照；无法采集时报告验证缺口，不以修改后版本充当原基线。每次写入都要检查依赖 revision 与批准范围，漂移时暂停并重新解析。

### 执行后强制 Console 检查（硬性门禁）

每次产生写入（`WRITE_SHADER` / `WRITE_MATERIAL`）后，必须执行并记录：

1. 读取后端操作结果与资产 revision。
2. 使用 `assetImportOrRefresh` 和 `shaderCompile`，异步实现还需通过 `asyncJobWait` 等待到 `succeeded` / `failed`，读取 `diagnostics`、`errorCount`、`warningCount`。
3. 使用 `consoleDiagnosticsRead`（按后端能力尽量限定到本次资产并包含 Warning），获取 Console Error / Warning 与 Shader 编译错误状态。
4. 判定：
   - `errorCount == 0`：Console 干净，方可进入 Step 8 的视觉验证。
   - `errorCount > 0`：**禁止**进行任何视觉判断，进入修复循环。

### Console 报错修复循环

```text
读取 consoleDiagnosticsRead 的 diagnostics
→ 定位报错资产与源码位置（include / CBUFFER / 语义 / 渲染状态）
→ 在 Code Plan 白名单内修改
→ controlledTextAssetWrite（携带新的 baseRevision 或等价并发保护）
→ assetImportOrRefresh → shaderCompile → asyncJobWait（若需要）
→ consoleDiagnosticsRead 复检
```

- 最多循环 `3` 轮；仍未清零则进入 `blocked`，并保留失败版本、差异与完整诊断作为证据。
- 修复不得超出 Code Plan 的 `allowedFiles`；需要新资产时先更新 Code Plan 并重新授权。
- 每次修复都必须记录：命中的诊断、修改点、修改前后 revision、复检结果。

### Step 7.5：执行 Profile Shader GUI 策略

1. `required=true` 时，在真实 Properties 和关键字已确定、编译与 Console 门禁通过后，执行[通用 GUI 协议](references/shader-gui.md)及生效的项目策略。输入为当前路线意图、目标 revision、实际属性与关键字、现有编辑器、用户要求和批准范围。
2. 只允许修改已批准的 GUI 元数据和编辑器声明。保留备份，写入后重新刷新、编译、检查 Console 和 Inspector，更新 revision。冲突或证据不足时记录原因，不通过删除业务功能或切换默认编辑器规避。
3. 无需维护时只核对现有编辑器及默认 Inspector 策略，记录 `not_applicable`。Web 材质面板不是 Unity Inspector 验证证据。

## Step 7.6：Profile Review、修改项确认与修复复审

当 Step 6.4 判定 Profile Review 适用时，在 Step 7 与适用的 Step 7.5 完成且编译/Console 门禁通过后，必须执行 Profile 指定的 [Review 接入协议](references/review-workflow.md) B–E 节：扫描并人工复核 → 向用户列出修改项 → 等待批准 → 仅修复批准项 → 重新编译与 Review → 再列清单等待确认，直到用户针对最新版本明确同意进入验收。无问题或全部跳过也需用户确认；不得把未执行或跳过写作通过。任何后续写入使对应 Review 确认失效。

Profile Review 不适用时记录 `profile_review_not_applicable`，无需伪造 `user_review_accepted`；通用静态检查、编译、Console、参考契约和 Step 8 技术门禁仍必须完成。

## Step 8：验证

进入前，若 Profile Review 适用，则必须具备 Step 7.6 最新 revision 的 `user_review_accepted`；若不适用，则必须具备 `profile_review_not_applicable` 及其 Profile/范围依据。两种情况都不得存在未解决阻断项。技术验证完成后展示验收结果并等待用户明确接受最终验收；用户要求修改时返回计划与授权、修复、编译和 Review 循环，不自动宣布最终 PASS。

新增 Shader 的静态验收必须核对实际变更清单和光照调用点：确认共享依赖未被修改，光照模型及库函数调用符合已批准计划。发现未批准偏差时判定 `REVISE`，不得进入视觉验收或判定 `PASS`。

新建和修改均须核对最新 revision 的 `ShaderMaintainability.checks`。按 M4 逐项复核，项目 Review 未启用也不得跳过。未解决的维护缺陷先 `REVISE`，必需证据缺失或约束冲突则 `BLOCKED`。

### 性能分析（非阻断、独立链路）

Shader 写入并固定当前 revision 后，按生效 Profile 或用户请求执行 [性能验收](references/performance-acceptance.md)，不等待 Unity 编译、Console 或视觉验收。该子流程把目标 `.shader` 直接交给本地 CLI：由 `shader_compiler.exe` 独立编译 GLES3，成功的 Pass/变体继续交给 `malioc.exe`。独立编译失败、运行失败或覆盖不完整时如实报告，但继续 Unity 与视觉验收；Mali 成功也不能替代 Unity 编译和 Console 门禁。

性能策略应在 Step 6.5 一并确认。Profile 为 `auto_if_available` 且有默认策略时自动执行；无默认策略时必须询问，不能写完后静默跳过。Shader 或已知依赖变更后，旧结果不得作为当前版本的性能证据。独立性能请求仅执行性能子流程，不强制进入 Unity 编译、Review 或视觉验证。

### 工程门禁与 WebGL2 视觉验证

按计划的载体 × 资源 × Pass/变体逐项核验。每个必需组合独立采集，记录生产者、活动输入、快照、合成替代及未覆盖项。UI / 2D 另查图集、混合、裁剪与模板。替代数据不能证明真实载体或资源生产链；必需证据缺失判 BLOCKED。

1. 按最新 revision 核对计划白名单、锚点、属性、渲染状态、禁止特性及[工艺对齐协议](references/shader-parity.md)的基线、规范与功能检查。确认 Step 7 的 Unity 导入、原生编译及 Console 无新增错误，适用的 GUI 与 Review 已完成；任何写入后重新执行受影响门禁。Web 编译和截图不能替代这些证据。
2. 完整执行 [WebGL2 视觉验证](references/web-visual-validation.md)。使用 Profile 的 `validation.backend=webgl2` 与 `validation.runtime`，以目标 `.shader`、真实依赖、指定 Pass 与关键字编译 GLSL，在 Three.js/WebGL2 渲染并分析截图。记录编译、链接、输入绑定、替代项、未覆盖项与产物；不得用近似重写的着色器或其他变体冒充目标。
3. 按 G4 的节点验证计划和 `BaselineEquivalenceTest` 对照中性与激活结果。参考路线执行 [R4](references/reference-authoring.md) 载体和功能矩阵，PBR 路线按[专项](references/pbr-authoring.md) Stage 0–10 展开。每个样本记录节点、输入、参数、目标图、可比参考图、适用 Debug 通道与人工复核结论。
4. 结论只覆盖实际运行的 Web 变体、输入与状态。不能据此确认 Unity 最终画面、平台一致性或未模拟的管线行为。缺少工具、必要输入、对照或可审计证据时，保留已完成项，列出缺口、诊断和补齐方式；必需项未验证则 `BLOCKED`，不得静默跳过。

### Alpha 专项验证

对于透明或裁剪材质，额外验证：

```text
- 实际 Blend、ZWrite、Render Queue 状态
- Alpha 灰度 Debug 输出
- 裁剪遮罩 Debug 输出
- Alpha Clip 阈值扫描
- Alpha 透明度扫描
- 有背景和无背景对比
- 透明加裁剪时阈值上下的可见性和混合一致性
- 不存在折射、透明阴影、排序修正和深度预通道的错误承诺
```

### 验证证据的硬性防线

- 逐图人工核验目标轮廓、覆盖区域、材质输入和效果方向。用固定背景或同条件背景对照隔离目标，不以非空统计、背景变化或左上角像素推断目标已渲染。
- 预期变化的低、高参数样本若 PNG 哈希相同、目标区域无有效响应或变化不符合设计，则 `REVISE`。哈希不同本身不证明效果正确；中性样本允许哈希相同，按预定容差核对目标区域。
- 截图和数值冲突、目标不可辨认或输入来源不明时，先复核原图、实际变体及输入并记录原因；疑点未消除不得 `PASS`。

### 决策条件

```text
PASS
  当前阶段编译通过，静态检查通过，Console 无新增错误，验证证据满足明确验收标准，
  最新资产 revision 已完成适用的 Review 并获得用户同意进入验收，且用户已明确接受本阶段验收结果；
  且通过工程风格、属性工艺、适用规范与功能检查（纪律 11–13、15，及 `ReferenceShaderParityManifest`）、中文注释与可维护性复核（纪律 14）、基线等价和激活响应验证。
  未对齐工程风格或参考属性工艺契约、可维护性复核未通过、擅自改写光照模型或共享依赖，或命中验证防线条目时，一律不得判定 PASS。

REVISE
  存在可定位的代码、数据、公式、参数、颜色空间或 Web 预览配置问题；保留证据，仅修正当前假设。

BLOCKED
  缺失必需项目能力、需求超出范围、存在无法安全默认的冲突，或需要人工提供资产/选择策略。
```

## 每轮对外输出格式

先列 Profile 选择依据和版本、domain、route、用户与分类确认、结构基线。两条编写路线都输出图、能力和阶段证据摘要。参考路线报告 ShaderTaskIntent、ReferenceShaderProfile 和 ReferenceShaderPlan；PBR 报告 MaterialIntent 和 ProjectShaderProfile。不适用的专属 Review 记录 `profile_review_not_applicable` 及依据。

```text
## Requirement Classification
- category:
- route:
- evidence:

## Task Intent
- controlled summary:
- explicit fields:
- defaults and assumptions:
- unsupported or excluded features:
- clarification required:

## Rendering Semantic Graph
- graphId / shading models / active nodes:
- carriers / input streams / resource producers / UI and sprite contracts:
- Web coverage / snapshots / synthetic inputs / missing evidence:
- dependencies:
- pass outputs / coverage / composition order:
- fallback nodes:

## Reference or Project Shader Profile
- confirmed capabilities:
- unknown capabilities:
- evidence:

## Capability Resolution
- status:
- resolved render state:
- blocked or degraded reasons:

## Shader Code Plan
- objective:
- allowed files:
- anchors:
- planned changes:
- invariants:
- project style baseline:（继承的关键字矩阵、Attributes/Varyings、命名约定；未继承项与理由）
- maintenance:（功能 → 文件与符号 → 调节入口 → 联动 Pass/变体；可维护性复核结果与风险）
- comment language: 中文
- shader GUI authoring:（required/delegate、目标 Shader revision、Properties/Keywords 输入、CustomEditor 策略、委派结果或豁免理由）

## Validation
- node IDs / validation stages / coverage gaps:
- draw order / shared attachments / procedural probes and error bounds / mobile cost assumptions:
- static result:
- compile result:
- console result:
- shader GUI result:（分组/开关/枚举/CustomEditor、解析与 Inspector 验证结果）
- shader review:（轮次、revision、扫描与人工证据、修复和延期项、跳过原因、受保护范围审批）
- user review acceptance:（用户同意进入验收的版本与确认记录）
- user final acceptance:（用户最终接受/待确认/要求修改；技术门禁不满足时不得 PASS）
- performance:（数据来源、目标 GPU、覆盖情况、预警或不可用原因、报告路径）
- WebGL2 preview:（运行时、Shader revision、Pass/关键字、GLSL 编译与链接、输入与替代项、截图与 Debug 通道、未覆盖项；不代表 Unity 最终画面）
- 材质检查器：交付本地 `inspector.html` 路径；贴图可留空或拖入，参数可实时调节，导出配置后重新采集证据。不得将测试色或默认贴图当作真实资源。
- parity:（实现族、唯一基线 revision、规范与功能检查、获批偏差）
- neutral equivalence:（控制条件、容差、误差与差异图）
- active response:（低高参数 PNG 哈希、目标变化及人工复核）
- comparison result:

## Decision
- PASS | REVISE | BLOCKED
- evidence:
- next action:
```

