
# Shader Knowledge Base Builder

## 使命

构建可持久化、可追溯、可增量刷新、可被材质生成流程复用的 `ProjectShaderKnowledgeBase`。

知识库记录该 Unity 项目的真实渲染事实、可调用的 Shader Library 接口、现有 Shader 实现模式与工程约定。它不是通用 PBR 教程，不是原始源码镜像，也不应将整份 Unity Shader Library 直接堆入 LLM 上下文。

本流程通过主 Skill 已解析的 Unity 执行后端进行只读分析。后端可以是任意 Unity MCP、Unity CLI/batchmode、Editor 扩展或组合实现，必须满足 [Unity 执行后端与能力契约](unity-execution-backends.md)；不得绑定固定工具名。

## 调用契约

### 调用方

通常由 [`shader-authoring-agent`](../SKILL.md) 在以下情况委派：

- 项目不存在知识库；
- 已有知识库的 Schema 不兼容；
- 工程指纹与知识库 Manifest 不匹配；
- 用户明确要求刷新；
- 先前构建状态为 `building` 或 `failed`，且用户要求继续处理。

### 前提

1. 已按 [Project Profile 契约](profiles/profile-schema.md) 得到有效 `ProjectProfileResolution`；Profile 只提供目录和策略候选，不替代工程扫描与用户确认。
2. 用户已明确同意创建或刷新项目专用知识库；该授权不等于确认扫描分类。必须先完整执行 [目录发现与用户确认协议](domain-discovery.md)，用户确认路径、代表 Shader、混合/排除项后才正式构建。
3. 已解析的 Unity 执行后端至少提供 `editorStateRead` 与 `assetRead`，且目标 Unity 工程可响应只读操作。
4. 调用方提供构建模式：`full` 或 `incremental`，以及已知失效原因。
5. 完整读取[实现族与项目规范协议](project-conventions.md)，按其契约建立实现族、标准/历史参考及规范索引。验证现有版本时先执行 Phase A 的只读检查；仅在需创建或刷新时请求授权，不为检查而改写工件。

### 返回

```text
KnowledgeBaseBuildResult
  status: fresh | partial | failed | blocked
  knowledgeBaseVersion
  buildMode: full | incremental
  manifestPath
  refreshedPartitions
  coverageReport
  unresolvedItems
  evidenceSummary
  projectProfileId
  projectProfileVersion
  projectProfileRevision
  scopeConfirmationStatus: confirmed | awaiting_confirmation | invalidated
  scopeVersion
  domainCoverage
  familyCoverage
  conventionCoverage
  unresolvedConflicts
  failureReason
  recommendedNextAction
```

目录尚未确认时返回 status=blocked、failureReason=awaiting_scope_confirmation，可附发现草稿，但不得发布正式知识库。只有 status=fresh 且 scopeConfirmationStatus=confirmed、范围指纹有效的结果可以放行 Shader Authoring 主链路。`partial` 可供人工查看，但不得被视为生成 Shader 的可靠依据。

## 目录与工件原则

知识库应保存到项目内一个明确、可版本化、默认不被运行时代码加载的工件位置。推荐位置：`<UnityProject>/Artifacts/ShaderKnowledgeBase`。工程路径以已核验的目标项目根目录为准，与 Skill 安装位置无关。

每一个发布版本至少包含：

```text
Artifacts/ShaderKnowledgeBase/
  current.json
  versions/
    <knowledge-base-version>/
      manifest.json
      environment.json
      domain-map.json
      discovery-confirmation.json
      library-index.json
      function-cards.json
      shader-corpus.json
      shader-families.json
      project-conventions.json
      capability-catalog.json
      retrieval-index.json
      coverage-report.json
      evidence/
        source-fingerprints.json
        sampled-source-locations.json
        build-log.json
```

- `current.json` 只指向最后一个成功的 `fresh` 版本。
- 失败构建不得覆盖 `current.json`。
- 原始 Shader 与 Library 文本不复制到知识库；仅保存可追溯的路径、revision/hash、结构化提取结果和必要的小型证据片段。

## 不可违反的纪律

1. 先收集工程事实，后做归纳；不得按记忆猜测当前项目的 Pipeline、函数或实现习惯。
2. 所有归纳结论必须有来源文件、位置、revision/hash 与置信度。
3. 找不到的能力必须标记 `unknown`，不能视为 `unsupported` 或 `supported`。
4. 不得把 Built-in、URP、HDRP 或不同版本库的函数混为当前可调用能力。
5. 不得仅凭单个 Shader 样本宣布其为项目规范。
6. 不得修改 Shader、材质、场景、Render Pipeline Asset 或 Project Settings。
7. 不得把完整外部 Library 源码塞入知识库或 LLM 上下文；应提取函数卡片和结构索引。
8. 构建失败、证据不足或环境不稳定时，返回 `failed`、`partial` 或 `blocked`，不得发布 `fresh`。

## Phase A0：只读发现、分类确认门禁

正式索引之前完整执行 [目录发现与用户确认协议](domain-discovery.md)。只读枚举 Assets/ 和 Packages/，按目录名、文件名及实际 Shader 名称进行大小写不敏感包含召回：Effect/Particle/Fx/VFX 为特效候选，Scene 为场景候选，Character/Hero/Role 为角色候选，UI、Canvas、UGUI、TMP 为 UI 候选，Sprite、Tilemap、Renderer2D 为 2D 候选，ShaderLibrary 及 Include 关系为共享库候选。展示每类真实目录、文件数量、代表文件完整路径与 Shader 名称、判断依据、歧义和排除项；用户确认最终合并范围后才执行 Phase B–G。

确认前允许读取环境及发现所需的小范围证据，但不创建正式语料、函数卡片、能力目录或版本发布。无候选的分类需要用户确认 absent 或指定路径；混合/未知项不静默归类。后续范围变化按协议重新确认受影响项。

## Phase A：检查现有知识库与确定构建模式

`carrier_aware_v3` 按[目录确认迁移规则](domain-discovery.md)处理旧版。按[载体](render-carriers.md)、[渲染资源](render-resources.md)和适用的 [UI / 2D 契约](ui-2d.md)建立生产者到消费节点的反向依赖。组件绑定、流布局、相机、渲染器、图集、资源生产阶段或变体变化时重算关联族和索引。未能静态证明的绑定标记 unknown，任务时实时核验，不以默认预览输入填充。发布时逐分区检查契约覆盖与缺口。

### A1. 查找与验证

读取 `current.json` 和目标版本 Manifest，验证：

```text
schemaVersion: carrier_aware_v3
projectIdentity
knowledgeBaseVersion
partitionHashes
partitionDependencies
familyFingerprint
conventionFingerprint
projectProfileId
projectProfileVersion
projectProfileRevision
scopeVersion
scopeFingerprint
confirmedScopeFingerprint
userConfirmation
shaderDomainMap
freshnessStatus
unityVersion
packageLockFingerprint
projectAssetFingerprint
sourceRevisions
renderPipeline fingerprint
rendererData fingerprint
colorSpace fingerprint
```

核对版本目录、指针、Manifest 与各分区 hash 一致，按 `partitionDependencies` 核验源文件、规则及确认记录的当前 revision。`familyFingerprint` 覆盖成员分支、接口、依赖、参考地位及认定依据；`conventionFingerprint` 覆盖适用规则、证据、条件、例外、冲突和校验要求。未实际读取或不在适用范围的策略不得声称已检查；任务命中新策略时须读取原文核验，影响索引则申请刷新。

### A2. 决策

```text
当前构建为 building 或 failed
  -> 报告状态，不覆盖；等待调用方或用户决定是否重试

缺少分类确认、出现新目录/包来源、目录删除/移动、范围或分类改变
  -> 获得建库/刷新授权后按 Phase A0 展示受影响项及完整合并范围，等待确认；不能凭旧 fresh 放行

无 current.json 或目标版本不存在
  -> full

Schema 不兼容（含 domain_aware_v1）、缺少实现族/结构化规范分区、版本混用或依赖无法追溯
  -> 旧 fresh 失效，征得同意后 full；不得补空数组或只改版本号

实现族、标准/历史认定、项目或适用 Review 规则来源变化
  -> incremental，重算相关族、规范、冲突、能力与检索关系

Project Profile id/version/revision 或其强特征变化
  -> 重新解析 Profile；刷新目录候选、项目策略及受影响分区，必要时重走分类确认

Unity / Pipeline / Renderer / Color Space / Rendering Path 指纹变化
  -> full environment refresh + dependent partition refresh

仅 Shader / HLSL / Include / Material 约定发生变化
  -> incremental corpus/library/convention refresh

无相关变化，且 freshnessStatus = fresh、目录分类确认和范围指纹有效
  -> 返回 fresh，复用当前版本
```

## Phase B：收集渲染环境

通过已解析后端的 `editorStateRead`、`assetRead` 及必要的等价只读能力，建立环境事实：

```text
environment
  unityVersion
  renderPipeline: builtin | urp | hdrp | custom_srp
  renderPipelineVersion
  activeRenderPipelineAsset
  activeRendererData
  renderingPath: forward | deferred | forward_plus | unknown
  colorSpace: gamma | linear
  hdrEnabled
  graphicsApis
  targetPlatforms
  qualityLevel
  qualityAndPlatformNotes
```

### 证据要求

- 每一项值均记录来源 API、资产路径或配置文件位置。
- 无法从可用 API 可靠判断的字段使用 `unknown`。
- 仅凭 `<UnityProject>/Packages/manifest.json` 出现某包，不能推断它是实际启用的 RP Asset 或 Renderer。

## Phase C：建立 Shader Library 索引

### C1. 根据环境选择 Library 范围

```text
Built-in
  -> UnityCG 与项目本地 CG/HLSL 为主

URP
  -> Core RP、URP ShaderLibrary 与项目本地 HLSL 为主
  -> UnityCG 仅作为遗留兼容参考，不自动标为当前推荐实现

HDRP
  -> Core RP、HDRP ShaderLibrary 与项目本地 HLSL 为主

Custom SRP
  -> 项目本地 SRP 库为主，外部 Library 仅作为候选参考
```

### C2. 文件级索引

对用户确认库范围（含明确批准的包依赖）内每个可访问的 `.hlsl`、`.cginc`、`.shader` Library 文件提取；遇到未批准依赖先提出范围补充请求，不静默递归扩范围：

```text
path
owner: package | project
sourceRevision
includeDependencies
guardsAndKeywords
structs
macros
texturesAndSamplers
exportedFunctions
coordinateSpaceConventions
precisionConventions
```

### C3. 函数卡片

将高价值可调用符号提炼为函数卡片：

```text
symbol
signature
purpose
inputsOutputs
preconditions
coordinateSpace
precision
includeDependencies
sourceLocation
compatiblePipeline
relatedCapabilities
```

优先覆盖：

- 顶点对象空间、世界空间、切线空间与裁剪空间转换；
- 世界法线、视线方向、切线基；
- 主光、附加光、阴影和衰减；
- PBR BRDF、直接光、间接漫反射与间接镜面；
- 反射探针、BRDF LUT、环境采样；
- 贴图采样、颜色空间、HDR 编解码；
- 时间输入、Alpha Clip、透明相关宏与函数。

## Phase D：建立项目 Shader 样本语料

### D1. 枚举候选资产

候选发现必须同时覆盖工程资产与包内资产，二者不得互为省略；正式索引仅处理用户确认的目录与明确依赖/排除规则，不得以“覆盖 Packages”绕过范围确认：

```text
Assets/          工程 Shader 与材质（owner: project）
Packages/        包内 Shader 与材质（owner: package）
```

候选扩展名：

```text
.shader
.hlsl
.cginc
.shadergraph
.mat
```

同时记录引用关系、同目录资产、材质引用的 Shader 和资产修改 revision。

按 `owner` 分区标注来源：`Assets/` 记为 `project`，`Packages/` 记为 `package`。不得只凭 `<UnityProject>/Packages/manifest.json` 中出现某包就推断其 Shader 可用；必须实际枚举到文件并按 revision 记录。

渲染管线包内的 Shader Library（例如 URP/HDRP Shader 目录）既是工程风格的对照基线，也是风格对齐类需求的样本来源；不纳入 `Packages/` 会导致样本语料与工程实际使用的关键字矩阵、`Attributes`/`Varyings` 约定脱节。

### D2. 提取每个 Shader 的结构卡片

```text
path
shaderName
sourceRevision
domainTags: character | scene | vfx | ui | sprite | mixed | unknown
domainClassificationEvidence
confirmedScopeVersion
featureTagsAndSourceEvidence
carrierAndVertexInputContract
carrierContracts[]
renderResourceDependencies[]
passScheduleEvidence[]
proceduralDomainAndDistanceGuarantees[]
mobilePrecisionAndVariantEvidence[]
ui2dContract
lightingAndColorComposition
alphaOutputContract
validationRequirements
materialPropertySchema
keywords
renderStates
passes
lightModes
vertexProgramStyle
fragmentProgramStyle
attributesVaryingsStyle
pipelineAndSubShaderBranches
cbufferLayout
includeUsage
resolvedEntryPointsAndCalls
guiAndMaterialBindings
familyId
referenceStatus
referenceEvidence
lightingAndAlphaConventions
categoryTags
similarityTags
```

重点观察：

- `Properties` 的命名、类型、默认值与贴图槽；
- `Blend`、`ZWrite`、`ZTest`、`Cull`、Render Queue；
- Pass 和 `LightMode`；
- 顶点与片元入口、数据结构、CBuffer；
- 主光、阴影、GI、反射与颜色合成；
- Alpha Clip、透明与 ShadowCaster 的实现关系；
- 时间、溶解、Emission、Fresnel Rim 的数据和函数链。

### D3. 实现族与代表性样本选择

按[实现族与项目规范协议](project-conventions.md)第 1–2 节逐分支建立 `ShaderFamily`，写入 `shader-families.json`，把 `familyId` 与 `referenceStatus` 关联回语料卡。记录族间不兼容原因、标准与历史判据、未归族项和证据缺口。发现阶段代表样本不自动升级为标准；不得把确认目录直接用作族表。

先按用户确认的 character / scene / vfx / ui / sprite 用途分区，再依据实际源码功能、载体、颜色与 Alpha 输出契约选择多个高相关代表样本；共享样本显式标记，unknown 不自动当作任一分类先例。名称提示与源码确认分开记录。Unlit、Lightmap、经验模型等只按实际实现记录，不预设必须 PBR。

以下是 PBR 路线保留的效果子标签，不是全库强制分类或发布前提；其他功能标签从实际源码提取：

```text
pbrOpaque
alphaClip
transparent
alphaClipTransparent
dissolve
pulseEmission
fresnelRim
```

对每个类别记录：

```text
selectedExamples
selectionReason
coverage: sufficient | limited | absent
implementationPatterns
sourceLocations
confidence
```

本地无样本时，记录 `absent`；不得将外部通用代码伪装成项目先例。

## Phase E：归纳项目约定与能力目录

### E1. 项目约定

按[规范提取协议](project-conventions.md)第 3 节将适用明文及样本归纳逐条写为 `ProjectShaderConvention`，保存到 `project-conventions.json`，回填族与规范 id 的关联。区分 `mandatory`、`recommended`、`optional`、`forbidden`，记录来源、作用域、置信度、例外、冲突与可执行校验。共享归纳需要跨族证据，不能把 Character 命名强加场景/特效。至少检查以下维度是否有适用依据：

```text
propertyNaming
textureSlotNaming
cbufferLayout
attributesAndVaryingsStyle
vertexFragmentEntryStyle
includeStyle
precisionStyle
keywordStyle
alphaClipStyle
transparentStyle
materialAssetLayout
passAndRenderState
lightingAndLibraryReuse
functionOrganization
propertyGroupingAndGui
commentStyle
```

不得按频率产生硬规则。记录独立支持样本、反例及无法确定的类别；无证据不造规则。保留不相容要求及其影响范围供任务阻断，不能用多数票消除冲突。

### E2. 能力目录

```text
capability
familyId
pipelineAndConditions
status: supported | unsupported | unknown
evidence
sourceLocations
confidence
fallbackPolicy
```

以下能力保留为按实现族评估的候选表，不是所有 Shader 必需项。另从已确认样本提取顶点色、粒子流/Custom Data、Lightmap/解码、UV 动画、混合/预乘等实际接口与证据。任务未使用项可为 not_required；证据不足仍为 unknown：

```text
worldPosition
worldNormal
viewDirection
tangentBasis
uvSampling
mainLight
additionalLights
shadowSampling
indirectDiffuse
indirectSpecular
reflectionProbe
brdfLut
timeInput
alphaClip
alphaClipShadowCaster
transparentAlphaBlend
transparentDepthWriteOff
```

`unsupported` 只能在工程明确不具备或明确禁止时使用；缺少证据一律为 `unknown`。

## Phase F：构建检索索引

建立从用途分类与自然语言功能到工程证据的检索关系，支持名称召回、源码确认、同类优先和显式跨类关联。参考路线先召回基线再建图；两条路线均可按图中所需语义、Pass、分支和载体查找证据，不因建库而强制构造任务图：

```text
domainTags
confirmedScopeVersion
familyId
pipelineAndCarrier
referenceStatus
standardReferences
negativeReferences
applicableConventionIds
shaderNameAndPathTokens
sourceVerifiedFeatures
referenceCompatibility
queryTags
semanticFeatures
implementationPatterns
relatedShaderExamples
relatedLibraryFunctions
requiredCapabilities
```

例如：

```text
query: 透明加溶解边缘发光
  -> alpha_blend
  -> alpha_clip
  -> dissolve
  -> edge_emission
  -> transparent Alpha Blend 样本
  -> alpha clip 样本
  -> dissolve 样本
  -> Alpha Clip 和时间函数卡片
```

上述映射仅召回候选，不默认启用 Alpha Clip 等功能。任务按[任务解析协议](project-conventions.md)第 4 节生成 `ProjectConventionResolution`，先过滤不兼容族与负例，再以规范约束唯一结构基线和局部参考。索引命中不能替代源码核验、用户确认或授权。

## Phase G：覆盖率校验、发布与报告

### G1. 最低 `fresh` 条件

| 分类 | 最低条件 |
|---|---|
| 环境 | Unity、Pipeline、RP Asset、Renderer、颜色空间有证据；无法确认的字段明确为 `unknown` |
| 扫描分类 | carrier_aware_v3 Schema、用户范围确认、目录快照及指纹有效；混合/排除/未知项明确 |
| 实现族 | 每个语料分支可追溯到有契约证据的族或带原因的 unknown；成员、标准/历史认定及负例可追溯，未认定标准时明确为空，不伪造标准 |
| 实现证据 | 已确认代表样本的属性、输入、Pass、颜色/光照、Alpha 输出契约均有来源；不要求所有模型有法线、主光或 BRDF |
| Library | 按实际范围有相关采样、变换、解码/光照等可用接口卡片；缺失和不适用明确记录 |
| 样本 | 每个已确认非空用途分区有真实可追溯样本；用户确认缺失的分类标记 absent；不强制必须有 PBR 样本 |
| Alpha | 不透明、Alpha Clip、透明分别具有 supported、unsupported 或 unknown 结论和证据 |
| 约定 | 每条规则作用域、等级、来源、置信度、例外/冲突和校验完整；硬规则有明文依据；空集有检查范围与理由；未解冲突可按范围检索并阻断受影响任务 |
| 追溯 | 所有分区有 source revision/hash、Manifest 和构建日志；族、成员、规则、参考及索引关联有效，无悬空引用或跨版本拼接 |

### G2. 发布规则

```text
候选版本在独立目录构建，复核范围、依赖指纹及全部最低条件
  -> 范围变化返回 blocked，重新确认；源或依赖已变化则停止发布，重算受影响分区
  -> 全部满足且当前指针未被其他构建改变时，固化完整版本目录
  -> freshnessStatus = fresh
  -> 原子更新 current.json
  -> 返回 fresh

核心环境、已确认非空分区的代表实现证据缺失，或其他最低条件未满足
  -> freshnessStatus = partial 或 failed
  -> 不更新 current.json
  -> 返回原因和最小修复建议
```

指针冲突、校验或发布失败均不覆盖最后成功版本；返回原因并重新检查门禁。`fresh` 表示索引有效，不表示未解项已通过、所有任务可选基线或可免除实时核验。

### G3. 报告格式

```text
## Knowledge Base Build
- mode:
- result: fresh | partial | failed | blocked
- knowledge base version:
- manifest:
- scope confirmation/version/fingerprint:
- domain directories, representative shaders and exclusions:
- per-domain coverage and unsupported task capabilities:

## Environment
- confirmed facts:
- unknowns:

## Library Index
- library families:
- function-card coverage:

## Project Shader Corpus
- candidate count:
- representative examples by category:
- family coverage, unassigned branches and reasons:
- standard references, historical examples and negative evidence:
- absent categories:

## Conventions and Capabilities
- convention coverage by scope and level, sources and checks:
- unknown or conflicting conventions:
- capability summary:

## Evidence and Freshness
- fingerprints:
- refreshed partitions:
- source revisions:

## Decision
- publish status:
- caller may enter shader-generation chain: yes | no
- recommended next action:
```

## 增量刷新规则

- 新增目录/包来源、目录移动/删除、分类、混合归属或排除项变化：先按 domain-discovery.md 提交受影响项及完整合并范围给用户确认，之后才刷新；旧 Schema 无确认记录时不得直接复用。
- 已确认目录清单内普通源码变化：在已获同意的刷新请求中增量更新；若出现分类冲突则先确认。目录确认不等于源码能力验收。

- Unity、Render Pipeline 包、RP Asset、Renderer Data、颜色空间或渲染路径变化：刷新环境、Library 可用范围、能力目录及其依赖分区。
- Shader、ShaderGraph、Library、Include、材质或 GUI 接口增删改：沿反向依赖更新卡片和调用方，重算原族及候选新族的成员、契约、标准/负例、归纳规范、能力和检索；删除失效引用，不能只追加新样本。
- 标准认定、历史标记、适用项目/Review 规则、例外或用户决定变化：按新旧作用域并集重算参考地位、规则及冲突，更新相关族和检索项。单次任务选择不构成项目认定。
- 仅源及依赖指纹均未变的分区可复用。重建依赖闭包和版本指纹，无法界定影响范围时转 full；两种模式均执行 Phase G。旧任务引用的族或规范失效时重新解析，不沿用旧结论。
- 无相关指纹变化：返回现有 `fresh` 知识库，不做全量扫描。
