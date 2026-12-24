# Shader 实现族与项目规范

[知识库](knowledge-base.md) 在扫描范围确认后执行第 1–3 节。参考与 PBR 路线都在用途确定后执行第 4 节，以任务实际命中的规范约束基线选择、效果设计、代码计划及验收。**用途回答“用在哪里”，实现族回答“沿用哪套工程接口”，功能回答“要增加什么”。** 三者不能互相推导。

## 1. 从实现证据识别 ShaderFamily

```text
ShaderFamily
  familyId
  domain
  pipelineContract
  carrierContract
  members[]
  standardReferences[]
  negativeReferences[]
  sharedIncludes[]
  lightingContract
  materialContract
  passContract
  keywordContract
  guiContract
  extensionPoints[]
  conventions[]
  exceptions[]
  evidence[]
  confidence: high | medium | low | unknown
```

- 以已确认用途内的结构卡片为输入，按实际 Pipeline/版本、Renderer/渲染路径、可用 SubShader、载体和顶点输入先隔离不兼容实现。核对 Mesh、蒙皮、粒子流、Custom Data、UV 与顶点色语义；同名语义不代表来源或分量相同。多管线文件分支分别记录，不能合成不存在的接口。
- 逐项对照 Include 依赖及实际调用链、光照入口或无光照合成、Properties 类型/默认值/通道、CBUFFER 布局、Attributes/Varyings、Pass/LightMode/入口、Queue 与渲染状态、Alpha 输出、关键字互斥与工作流、CustomEditor 及材质联动。记录共同契约、允许的变体及成员差异，附路径、位置、分支条件和 revision/hash。扩展点记录阶段、锚点、输入输出及影响的 Pass，仅是候选，不是写权限。
- 仅合并可证明共享核心契约的成员。相同目录、名称、单个 Include、局部效果或相似度分数只能召回；不能靠传递相似性合并互斥光照、混合或输入契约。不同目录可同族，同目录可多族；跨用途共享代码只建立显式关联，不传播分类、规范或授权。混合用途须有明确任务归属；证据不足留 `familyId=unknown` 并列缺口，不建通用兜底族。独立单例可建有证据的窄族，不代表项目标准。
- `familyId` 是项目内稳定标识，不是目录名或预设枚举。成员引用定位到资产及分支；`conventions[]` 引用规范 id。族拆分、合并或核心契约不兼容时记录旧标识的失效与替代关系，不把旧任务的选择自动迁移到新族。

## 2. 区分标准、普通和历史实现

为每个成员记录 `referenceStatus: standard | candidate | historical | deprecated | unknown`、判据、适用范围、来源位置、revision/hash、已知问题及替代项（如有）。一份文件的不同分支或局部写法可有不同判定。

- `standard` 需要有效项目规范、适用 Review 规则或用户明确指定其为该范围的标准实现，并核验当前源码与环境。仅在匹配范围列入 `standardReferences[]`。目录确认单的代表、用户指定的本次参考、被引用次数、最近修改时间或文件名中的 Standard 均不等于标准认定。
- 兼容且可核验但未经标准认定的是 `candidate`。没有标准时明确报告，不虚构标准；按[参考协议](reference-authoring.md)比较候选。标准不兼容时列差异，不为追随标准而拼接多套结构。
- 依据明确弃用声明、迁移记录、项目确认的旧版边界、已核验的 Review 反例等识别 `historical`、`deprecated` 或局部负例，写入 `negativeReferences[]`，说明不要继承什么及原因。负例只用于避错，不参与正向归纳或自动派生。历史不等于项目禁令；单纯旧日期、命名或缺少引用不能证明废弃。证据冲突或过期时标 `unknown`，停止自动采用，列出需核实的事实。

## 3. 提取 ProjectShaderConvention

按[可维护性协议](shader-maintainability.md) M1 同步提取局部变量与空间后缀、函数职责、常量与精度、宏组织、注释语言和放置位置。区分说明性注释、版权与机器解析标记。样本缺少注释不等于禁止注释；不得把 Skill 的交付要求反写成工程明文规则。

```text
ProjectShaderConvention
  id
  category
  scope
    domain
    familyId
    pipeline
    carrier
    pass
    conditions
  requirement
    description
    level: mandatory | recommended | optional | forbidden
  evidence
    source: project_rule | review_rule | confirmed_standard | sample_consensus | single_sample
    references[]
    confidence: high | medium | low | unknown
  exceptions[]
  conflicts[]
  verification
    method
    target
    expected
    requiredEvidence
```

每条只描述一个可检验要求。`scope` 各维度取交集，条件可限定平台、路径、变体、资产范围或新增代码；`all` 须有明确全范围依据，`unknown` 不作通配。`references[]` 记录规则编号/条款或源码符号、路径与行段、revision/hash；用户确认记录决定原文定位、时间、对象及范围。例外必须列出触发条件、批准来源和有效边界；冲突记录对方 id 或证据、重叠范围、差异、处理结论及依据。无例外或冲突用空数组。

| 来源 | 可得结论 |
|---|---|
| 生效项目明文规定、命中范围的 Review 规则 | 按原文强度提取；明确必须或禁止才可定为 `mandatory` 或 `forbidden`。保留原有适用条件、审批和例外，不把其他 Profile 的规则带入。 |
| 用户确认的标准实现 | 优先作为匹配范围的开发基线；未明文要求的写法不自动成为硬规则。选定后基线完整性另由继承协议强制保证。 |
| 多个独立、兼容、当前有效的样本 | 一致时最多 `recommended`；派生副本、同一公共 Include 的重复引用不算独立证据。包内范例不能单独证明项目偏好。 |
| 单个样本 | 至多 `optional`，仅作局部参考，不外推为族或项目共识。 |

`mandatory` 必须满足；`forbidden` 必须证明未触犯；`recommended` 默认遵循，偏离记录理由、影响和替代；`optional` 按需采用。**置信度不是约束等级，频率再高也不能产生硬规则。** 直接有效的明文或覆盖充分、无反例的独立证据可为 high；覆盖有限为 medium，孤例为 low；无法确定或证据相斥为 unknown，保留待解项，不生成无依据的默认值。模型常识只能辅助局部算法设计，不能作为规范来源、项目接口或验证证据。

校验方法必须能落到实际对象。例如对限定 Pass 的光照入口，检查目标 Pass 和对应关键字分支的真实调用、输入和返回值接线，保存符号与行段；仅命中 Include 或注释不算通过。涉及 GUI、材质联动或视觉行为时增加对应的 Inspector、运行时状态或对照证据，不能只查文本。

## 4. 任务解析与交接

```text
ProjectConventionResolution
  status: resolved | clarify | blocked
  knowledgeBaseVersion
  scopeFingerprint
  familyId
  familyEvidence[]
  standardReferences[]
  negativeReferences[]
  applicableConventions[]
  conflicts[]
  approvedExceptions[]
  verificationPlan[]
  sourceRevisions[]
```

1. 只使用通过主门禁的同版工件。按已确认用途、当前管线、载体、目标材质与输出契约筛族，再比较结构与接口。功能词只用于检索局部能力。例如“头发带流光”先找匹配头发材质与光照接口的族，不因其他样本已有流光就选其结构。唯一兼容且证据充分时回显依据；多解、无兼容族或关键输入不明时列差异和最小问题，`clarify`，不自动跨用途、跨族或另起架构。用户指定仍须核验；范围外先回到[发现确认](domain-discovery.md)。
2. 选基线前合并全局及命中的用途、族、管线、载体规则；按候选逐一展开 Pass 和条件。选定唯一 `structuralBaseline`、确定目标路径、效果、变体及 GUI 后再核对实际适用范围和原始条款。未确定的条件不能当作不适用；不命中项记录排除依据。无可归纳建议允许空集，不能省去对显式规则、Profile 和基线契约的检查。
3. 先按作用域拆开表面冲突，再核对明文例外、废止或替代依据。硬规则优先于偏好；软规则相斥时优先适用明文及已确认标准，其次同族独立共识，再次局部参考，记录取舍。硬规则互斥、基线不可变契约与要求不兼容、必要条款无法核实或例外未获授权时 `blocked`，列来源、影响和可选兼容方案，等待澄清或按原协议审批。不得以更具体、更新、更常见、用户选择参考或普通编码确认覆盖硬门禁。
4. 仅 `resolved` 可交接。`applicableConventions[]` 按 id 绑定本版规则及实际命中条件，`verificationPlan[]` 逐条关联 id、检查对象、方法、期望与必需证据。传给参考/PBR 计划、[效果设计](effect-design.md)、ShaderCodePlan、适用 Review 及[对齐验收](shader-parity.md)。计划中列明偏离、理由与审批；验收记录实测、证据位置与结论，硬规则失败须修复复审，证据缺失不得判通过。任务例外不回写为项目通则。
5. 任务中族、基线、规则来源、适用条件或依赖 revision 变化，失效受影响的解析、计划与检查结果；涉及知识库失效先重走主门禁，不静默刷新。变更影响已确认范围、属性、行为或权限时重走对应确认；本解析不授予写入或跨类引用权限。
