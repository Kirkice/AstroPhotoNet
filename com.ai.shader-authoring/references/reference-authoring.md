# 仓库参考驱动的 Shader 编写路线

## 适用范围与路线边界

主 Skill 支持角色、场景、特效、UI 和 2D 精灵 Shader 的编写；用途不是光照模型。默认使用本路线，不强制转换为 PBR。只有用户明确要求 PBR、物理材质或明确同意采用 PBR 时，进入 [PBR 专项 Step 2–5](pbr-authoring.md)；含糊的“金属”“受光”不能自动当作明确选择，应最小澄清。

特效 Shader 编写不等于授权搭建粒子系统、游戏逻辑、模拟或完整 VFX 资产；若这些配置是依赖，记录所需输入并请求用户授权/提供。后处理仍不在本次支持范围。

## R1. 类型确认与检索

1. 确保 Project Profile 已解析、知识库 fresh 且目录分类经过用户确认。Profile 的目录只用于候选发现，不替代用户确认或源码核验。用户已明确“特效/场景/角色/UI/2D 精灵”时记录原文，无需重复询问；未明确则询问类型，可同时询问参考 Shader 与目标目录。PBR 用户也需确定用途类型或明确允许跨分类搜索。
2. 创建 ShaderTaskIntent：taskId、originalRequirement、domain（character/scene/vfx/ui/sprite/明确的 mixed）、carrier、route（reference/pbr）、targetDirectory、shaderNamePrefix、providedAssets、requestedFeatures、referencePreferences、unknowns、userDomainConfirmation。若是新生成 Shader 且 Profile 声明 `generatedShaders`，按 domain 解析默认输出目录和 ShaderLab 名称前缀；目录不存在只记录待创建，不在只读阶段落盘。用户指定值与 Profile 冲突时记录偏差并等待写入前确认。
3. 在已确认对应分类内检索名称、功能标签、实现模式和关联材质；优先当前工程、当前管线与实际载体兼容的样本，包内资产作为明确标记的候选。通用库依适用性补充，不混淆库与材质模板。
4. 展示少量候选的路径、Shader 名称、功能证据、匹配点、缺口及选择理由，在编码前的功能确认中让用户确认最终参考。跨分类参考必须显式说明理由与差异，并获用户确认；没有匹配项时列缺口并澄清，不擅自回退角色 PBR。
5. 任务内不全仓库重扫，不静默改变目录分类；新发现记录增量请求。

### ReferenceSet：两条路线共享的参考选择规则

```text
ReferenceSet
  structuralBaseline: 唯一的 path、shaderName、revision、familyId、选择依据
  styleReferences[]: 同族风格证据及适用范围
  featureReferences[]: featureId、局部算法、输入依赖与适配差异
  libraryReferences[]: 真实可调用函数、签名与 Include
  negativeReferences[]: 历史错误、废弃写法、禁用依据
```

- 先按[项目规范](project-conventions.md)解析实现族与适用规则。筛掉管线版本、载体输入、输出状态、材质工作流或必需 Pass 不兼容的候选。修改已有 Shader 以其原 revision 为结构基线；新建优先兼容的用户指定基线、项目认可的同族标准实现，再考虑已核验的同族样本。多解且影响材质兼容时列差异请用户选择。不得从名称、出现频率或效果相似度推断标准；没有兼容基线时停止，不合并多个残缺模板。
- 每条参考记录路径、revision、源码位置、用途及适用限制。只有 structuralBaseline 提供整体结构、材质工艺、Pass、关键字、光照与 GUI 契约；其他参考不能覆盖基线。负例仅用于检查，不能直接复制。硬规则与基线冲突按 Review 协议阻断并列证据，无专属 Review 时同样处理。
- 功能样本可来自不同实现族。仅提取已核实的算法与数据依赖；逐一映射到目标的坐标系、精度、属性、渲染阶段与输出约定，不带入其 Tags、混合状态、Pass 或命名。跨分类先说明差异并获明确确认。缺少功能参考时按效果设计判断是否可局部实现，不放宽基线选择。

## R2. 实时核验与实现契约

按[载体](render-carriers.md)逐分支核对生产者、顶点流和变换；按[资源](render-resources.md)确认生产时间、格式、坐标和绑定。UI 与精灵另执行[专项](ui-2d.md)。记录到 ReferenceShaderProfile，必需输入不明不得以 Web 合成值补齐。

完整读取候选源文件及必要 Include，通过 Unity 状态、资产结构与 revision 核验实际接口。名称仅用于发现，功能必须读源码确认。

```text
ReferenceShaderProfile
  knowledgeBaseVersion
  confirmedScopeVersion
  taskIntent
  referenceSet: ReferenceSet
  applicableConventions
  materialPropertiesAndTextureChannels
  keywordsAndIncludes
  passesAndRenderStates
  vertexInputsAndVaryings
  vertexAndFragmentAnchors
  lightingAndColorComposition
  alphaOutputContract
  customEditorAndGuiContract
  requiredCapabilities
  verifiedCapabilities
  missingAssets
  unknownsAndConflicts
  validationRequirements
```

能力要求由实际需求和基线推导：不受光特效不要求主光、BRDF、世界法线；烘焙材质依其实现核验 UV/Lightmap 采样解码；粒子依其实现核验顶点色、顶点流与 Custom Data。未用能力标记 not_required，不能伪称降级。任何模型都不凭记忆编造项目接口。

## R2.4. 构建并解析渲染语义图

完整执行[通用渲染语义图](rendering-semantic-graph.md) G1–G3，以 ShaderTaskIntent 和已核验的基线建立 `RenderingSemanticGraph`，按实际模型、Pass 与分支解析为 `ResolvedSemanticGraph`。禁止为非 PBR 路径生成伪物理输入或跳过建图。仅 `resolved` 或有可接受替代方案的 `degraded` 进入设计，偏差须在写入前明确批准。

## R2.5. 视觉效果分析与实现设计

完整执行[效果设计与修改边界](effect-design.md)。将已解析节点映射到 EffectDesign 和 ShaderModificationBoundary，核验具体锚点及关联 Pass，按 G4 导出验证计划，再进入 R3。

## R3. 参考派生计划与共享流程接入

建立 ReferenceShaderPlan：intent、referenceSet、baselineRevision、适用规范、effectDesign、modificationBoundary、保留契约、requestedChanges、allowedFiles、forbiddenFiles、anchors、plannedChanges、dependencies、renderState、invariants、generatedMaterialProperties、shaderGuiAuthoring、validationPlan、rollbackPlan，以及[工艺对齐协议](shader-parity.md)的 ReferenceShaderParityManifest 与 BaselineEquivalenceTest。

- 参考 Shader 确实存在的属性、通道、关键字、工作流、Pass、颜色/Alpha 契约和迁移语义完整保留；未存在的 PBR 输入不添加。
- 每个差异列出需求来源、精确修改锚点与风险。删除或替换已有能力必须用户明确批准，不得静默精简。
- 新生成 Shader 的 `allowedFiles` 和 ShaderLab 名称必须符合生效 Profile 的 `generatedShaders` 策略；缺失用途目录作为执行时随目标文件创建的依赖记录。用户批准的偏差必须写入计划，不能默认为 Profile 合规。
- 输出契约整体记录 RGB/Alpha 含义、是否预乘、Blend、ZWrite/ZTest/Cull、Queue 与裁剪语义，不能把全部特效改成固定 SrcAlpha 混合。
- 已知历史错误按 Review 处理：不能因参考继承而复制到新文件，也不能回头修改白名单原件。契约与规则冲突先报告并等待方案确认。
- 本计划映射到主文档 ShaderCodePlan 的通用字段后，接入 Step 6.4 → 6.5 → 7 → 7.5 → 7.6 → 8。Step 6 中单阶段、白名单、revision、回滚、GUI 约束继续有效。
- ReferenceShaderPlan 记录 graphId、节点 ID 和 ResolvedSemanticGraph 的能力、锚点及验证映射。Step 6.5 从任务意图、解析结果与参考契约提取确认清单，展示所选参考、功能和属性表，全部确认后编码。
- 按生效 Profile 的 `shaderGui` 和[通用 GUI 协议](shader-gui.md)处理。项目要求维护时传入 ShaderTaskIntent、真实属性和关键字，不构造伪 PBR 图；未启用时核验既有 Inspector 契约并记录 not_applicable。
- 输出任务意图、通用图与能力解析摘要、Reference Profile / Reference Plan；保留授权、编译、Review、证据和用户验收记录。

## R4. 按基线与载体验证

按[通用渲染语义图](rendering-semantic-graph.md) G4 的 `validationPlan` 逐阶段核验，覆盖下列载体、功能和基线恢复要求。记录各阶段节点 ID 与证据。

按[工艺对齐协议](shader-parity.md)分别验证中性等价与激活响应。下列目标变化要求仅适用于预期变化的样本；中性样本应与原基线等价。

主文档 Step 8 的静态、Unity 原生编译、Console 门禁全部保留；GUI、专属 Review 按生效 Profile 的适用性执行。视觉验证统一走 [Three.js/WebGL2](web-visual-validation.md)，不强加 PBR 专属 Stage 0–10 或固定 Alpha Blend。

1. 按实际功能制定验证矩阵：基线对照、参数低/高响应、颜色/混合/裁剪、UV/时间动画，以及所需的 Lightmap、顶点色、粒子流或其他能力。没有使用的项明确 not_required。
2. 逐项核验 Web 运行时实际提供的几何、顶点属性、纹理、全局量和渲染状态。普通网格可覆盖项与粒子流、蒙皮、Lightmap 等专属输入分列；替代输入必须标明，不能证明实际载体行为。
3. 按矩阵渲染目标变体，核实目标可见、输入绑定生效、目标区域响应符合预期，并人工复核；背景变化不能代替目标变化。每次记录 Shader revision、Pass/关键字、测试参数、截图与结论。
4. 保留已完成项并报告未执行步骤、缺失证据及补齐方式；必需项缺失则 BLOCKED，不以编译结果替代截图，不以 Web 结果保证 Unity 最终画面。
5. 编译错误最多三轮修复、Review 用户批准修复后复审、最新版本确认进入验收及最终用户接受全部照常执行。任何修复写入都使旧 Review 接受失效。

本路线不是新增粒子运行时、烘焙工具或验证工具的实现。技能可指导相应 Shader 编写，但证据或工具缺失时必须如实 BLOCKED，不能用范围扩大宣称所有效果均可验收。
