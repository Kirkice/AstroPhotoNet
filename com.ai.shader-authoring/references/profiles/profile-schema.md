# Shader Project Profile 契约

Project Profile 是主 Skill 的项目适配配置，不是独立 Skill，也不替代知识库、用户授权或源码证据。它只定义项目专属的目录候选、新生成 Shader 的落盘与命名策略、Shader GUI、Review、受保护范围、Web 预览运行时和性能策略。

## 解析结果

```text
ProjectProfileResolution
  selectedProfile
  profileVersion
  profileRevision
  selectionSource: explicit | detected | fallback
  matchedEvidence[]
  conflictingProfiles[]
  confidence: high | medium | low
  userConfirmed
  loadedPolicies[]
```

## 解析顺序

1. 用户明确指定 Profile 时，先只读核验其与当前工程是否兼容；事实冲突时不得静默套用。
2. 否则检查已知 Profile 声明的 Detection 强特征。唯一高置信匹配可自动选择，但必须向用户回显。
3. 仅有弱特征、多个 Profile 同时匹配或配置与工程事实不一致时，列出证据并请求用户选择。
4. 无专属 Profile 匹配时使用 `generic-unity`，不得因缺少专属配置阻断通用 Shader 工作流。
5. 选择后记录 Profile 版本、内容 revision/hash、匹配证据和实际加载的策略。

覆盖优先级：用户本次明确选择 > 当前工程已确认配置 > 唯一高置信自动匹配 > `generic-unity`。用户选择不能绕过受保护路径审批、文件白名单、revision、编译和其他硬性安全门禁。

## Profile 字段

```text
ShaderProjectProfile
  id
  version
  engine
  detection
    requiredAll[]
    requiredAny[]
    supportingEvidence[]
  domainCandidates
    character[]
    scene[]
    vfx[]
    ui[]
    sprite[]
    sharedLibrary[]
  generatedShaders
    root
    domainDirectories
      character
      scene
      vfx
      ui
      sprite
    shaderNamePrefix
    createDomainDirectoryWhenMissing
  shaderGui
    mode: project_policy | preserve_existing | default_inspector | none
    requiredForNewShaders
    requiredForMaterialUpdates
    policy
  review
    enabled
    policy
    codeScopes[]
    protectedScopes[]
  validation
    backend: webgl2
    runtime: generic-unity | 外部运行时 JSON 路径
  performance
    mode: off | static | auto_if_available
    defaultStrategy: low_android | medium_android | high_android | all_android | collect_only | custom
    policy
```

## 使用边界

- `domainCandidates` 只用于只读候选发现；不能自动成为已确认知识库范围。最终分类仍执行 `domain-discovery.md` 并由用户确认。
- `generatedShaders` 只约束**新生成的 `.shader` 资产**，不改变知识库发现范围、参考 Shader 路径，也不触发既有 Shader 的移动或重命名。生成前必须先确定 `character | scene | vfx | ui | sprite`；目标目录按 `root/domainDirectories[domain]` 解析，并纳入 `ShaderCodePlan.allowedFiles`。仅当 `createDomainDirectoryWhenMissing=true` 且用户已确认 Shader 编码时，才可随目标文件创建缺失目录；这不等于授权创建材质、贴图、场景或其他资产。`shaderNamePrefix` 必须作为 ShaderLab `Shader "..."` 名称前缀，具体名称不得用绝对路径或反斜杠拼接。
- Profile 未声明 `generatedShaders` 时，不应用专属落盘或名称前缀规则，继续使用用户确认的目标路径与工程证据。用户要求偏离已声明策略时，必须在功能与属性确认单中单列偏差、目标路径和 Shader 名称，并获得明确确认；不得静默偏离。
- 旧外部 Profile 未声明 `ui` 或 `sprite` 候选时仍执行正常发现。已配置输出策略但缺少当前用途的目录时，不借用其它分类路径；需明确补充目录或批准偏差。混合用途先确认唯一落盘用途。
- Profile 配置不能证明某项 Shader 能力存在。Properties、Pass、Include、关键字、函数和输入能力仍须读取真实源码核验。
- Skill 只内置 `generic-unity`。外部项目策略由用户指定或工程明确确认；相对路径以该 Profile 文件所在目录解析。`shaderGui.mode=project_policy`、启用 Review 或声明保护范围时，按实际配置核验各自的策略及授权，不执行来源不明的脚本。
- `validation.runtime` 默认 `generic-unity`，也可指向已核验的本地 JSON 文件。按 [WebGL2 视觉验证](../web-visual-validation.md)将解析后的路径传给 `--profile`；不需要 Unity 后端，缺失或错误的显式配置不得静默回退。
- Profile 未配置的 GUI、Review 或性能能力标记为 `not_configured` 或 `not_applicable`，不得伪称已执行。`performance.mode=auto_if_available` 且声明 `defaultStrategy` 时，本地工具可用即按默认策略执行；Mali 独立编译链路不依赖 Unity 编译或 Console 状态。
- Profile 指向的策略文档只在对应能力适用时完整读取。专属 Review 跳过不等于代码通过，仍保留通用静态检查、编译、Console 和参考契约检查。
- Profile 不扩大用户授权、Code Plan 白名单或可写文件范围。
