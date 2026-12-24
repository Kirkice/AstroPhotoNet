# 效果设计与修改边界

参考路线 R2.4 或 PBR 专项 Step 5 解析成功后执行。输入为原始需求、当前路线意图、适用规范、ReferenceSet、[通用图与解析结果](rendering-semantic-graph.md)和已核验的源码锚点。只读设计，不扩大资产或能力授权。两条路线均从同一任务的图投影；不另行定义效果顺序或绕过专项限制。

## EffectDesign

```text
EffectDesign
  graphId
  visualGoals[]: 原话、可观察变化、必须保持的表现
  features[]
    nodeIds[]: 对应计算、合成与输出节点
    featureId, visualPurpose, algorithm, implementationSource
    requiredInputs, artistParameters, neutralState
    reads, writes, compositionOrder, integrationStage, integrationAnchor
    affectedPasses, keywordStrategy, performanceImpact, validationCriteria
```

先将节点映射到已核验的扩展点，再按下列规则选择算法。设计若改变读写、依赖或输出语义，必须先回到通用图 G1–G3 更新并重新解析；纯实现替换也要重新核验锚点、代价和测试。不得直接改计划跳过图检查。

1. 把需求拆成可单独验证的变化，区分用户明确要求、基线已有能力与推断。给每个变化标记目标区域、观察条件、中性/中间/极值表现；不要把“冰冻”等描述自动扩展成额外贴图、粒子或运行系统。纯继承任务可用空 features，仍核验基线与边界。
2. 逐功能按顺序核验：当前管线可用的项目公共函数 → 工程已有局部算法 → 在允许的扩展点设计局部算法。记录来源文件、revision、函数、输入坐标空间、通道、精度、依赖与适配差异；本地设计记录前两种方案不适用的原因、数学关系、范围和代价。缺少同效果先例不等于缺少结构基线。不得假定未知接口、虚构资源、移植外族渲染状态或重写公共光照。无兼容基线、安全锚点或必要输入时列出缺口并 BLOCKED。
3. 按数据依赖排序，列出每个效果读写的值和先后关系。同一通道多次写入时说明覆盖、插值或相乘的语义；顺序影响用户目标且无法从需求或规范判定时，在确认单展示差异并等待选择。PBR 仍先执行专项排序确认。不得让后一个效果静默覆盖前一个。
4. 逐项决定是否复用现有属性、分支或关键字。新增属性列类型、范围、默认值、中性值、GUI 联动与命名依据；新增变体列受影响的 Pass、互斥组、变体增量，以及新增采样、插值器和主要计算成本，未知项不得填零。性能估算不替代实测。

涉及解析图案、噪声、距离场或三维表面步进时，按[程序化图案与 SDF](procedural-sdf.md) 记录 ProceduralContract，用 featureId、nodeIds 关联上述设计。只核验实际使用的算法，不因程序化效果引入额外 Pass 或另一套基线。

## ShaderModificationBoundary

```text
ShaderModificationBoundary
  immutableContracts[]: 基线字段/行为、规范 ID、来源 revision
  extensionPoints[]: featureId、目标文件、Pass、函数、锚点、读写值、允许操作
  approvedDeviations[]: 原契约、差异、影响范围、批准证据、对应测试
  forbiddenChanges[]: 只读依赖、保护范围、禁止操作
```

- 基线属性、原工作流、通道打包、关键字、Pass、光照入口和输出约定默认不可变。允许扩展不等于允许删除或关闭已有能力。新增代码只写入白名单内目标副本的已核验位置，不回写样本、公共库、管线包或未知 GUI。
- 从源码追踪数据生产者与消费者。顶点变形要核对实际使用相同几何的深度、阴影和运动矢量路径；湿润等表面变化在解包后、光照前调制；裁剪同步检查相关颜色、深度和投影 Pass；自发光与透明合成遵守现有预乘及雾处理顺序。只检查实际存在或规范要求的路径；缺失必需路径不能擅自新增或声称支持。
- 每项新增能力提供可复现的中性状态，默认关闭后恢复原材质；显式要求永久差异时只豁免获批的区域、通道或行为，其余仍须等价。例：冻结强度为零时保留原法线、光滑度和颜色，不能只把新增颜色设黑。
- `plannedChanges` 每项关联 featureId、规范、锚点和测试。未批准偏差只列为待决，不能进入 approvedDeviations。触及禁止项或超出范围时停止并按主流程另行审批；需求、依赖 revision 或锚点改变时重新核验设计，重走计划和范围确认。
