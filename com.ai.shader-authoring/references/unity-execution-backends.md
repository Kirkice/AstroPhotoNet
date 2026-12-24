# Unity 执行后端与能力契约

Shader 生成闭环依赖可操作目标 Unity 工程的执行后端，但不绑定某个 MCP、服务器、插件或命令名称。后端可以是任意 Unity MCP、Unity CLI/batchmode、Editor 扩展、CI 驱动器，或这些方式的组合；只要它能提供当前阶段要求的逻辑能力和可审计结果。独立 [WebGL2 预览](web-visual-validation.md) 只读本地项目文件，不要求解析此后端。

## 后端解析结果

```text
UnityExecutionBackendResolution
  backendId
  backendKind: mcp | unity_cli | editor_extension | hybrid
  unityProjectRoot
  unityVersion
  capabilities
  limitations[]
  evidence[]
```

## 逻辑能力

```text
UnityExecutionCapabilities
  editorStateRead
  assetRead
  assetRevisionRead
  shaderStructureInspect
  controlledTextAssetWrite
  assetImportOrRefresh
  shaderCompile
  asyncJobWait
  consoleDiagnosticsRead
```

每项状态为 `available | unavailable | unknown`，并记录提供该能力的实际工具/命令、输入限制与证据。工具名称不构成协议；例如 `shaderCompile` 可以由某个 MCP 工具、Unity batchmode 方法或 Editor 扩展实现。

## 解析与使用规则

1. 进入项目事实采集前，发现当前可用的 Unity 后端及能力；不得仅因工具名称不同就判定不可用。
2. 每个阶段按逻辑能力检查前置条件。缺少能力时只阻断依赖该能力的阶段，并报告 `BACKEND_CAPABILITY_UNAVAILABLE`、缺失能力和可接受的后端类型。
3. Unity 只读分析至少需要 `editorStateRead`、`assetRead`；生成闭环还需要受控写入、刷新或导入、Shader 编译和 Console 诊断。
4. 优先使用结构化、范围受控、可返回 revision 与诊断的操作。任意 C#、任意 shell 或无范围写入只能在结构化能力无法表达且用户明确授权时使用。
5. 后端返回值必须能证明操作对象、项目根、资产路径、revision、成功状态和诊断；只有进程退出码而无 Unity 导入/编译证据时，不得标记编译或验收通过。
6. Unity CLI/batchmode 必须调用项目内已存在且经核验的 Editor 入口，或由当前任务明确授权加入的适配入口；不得凭空假定某个 `-executeMethod` 存在。
7. 多后端组合时，必须确认它们操作同一工程和兼容的资产 revision；切换后端后重新核验项目根与目标 revision。

## 阶段能力映射

| 阶段 | 必需逻辑能力 |
| --- | --- |
| Profile/知识库环境发现 | `editorStateRead`, `assetRead` |
| 参考与锚点核验 | `assetRead`, `assetRevisionRead`, `shaderStructureInspect`（或等价只读源码解析） |
| Shader 写入 | `controlledTextAssetWrite`, `assetRevisionRead` |
| 编译门禁 | `assetImportOrRefresh`, `shaderCompile`, `consoleDiagnosticsRead`；异步实现另需 `asyncJobWait` |

[WebGL2 视觉验证](web-visual-validation.md) 与 [Mali 性能分析](performance-acceptance.md) 各自独立于 Unity 后端，均不能替代生成闭环的 Unity 原生编译和 Console 门禁。

## 通用结果约束

后端操作统一投影为：

```text
UnityOperationResult
  capability
  backendId
  projectRoot
  status: succeeded | failed | unavailable
  targetAssets[]
  beforeRevisions[]
  afterRevisions[]
  diagnostics[]
  artifacts[]
  rawEvidenceReference
```

Skill 文档中出现的示例工具名只能作为可能的适配映射，不得被解释为唯一实现。
