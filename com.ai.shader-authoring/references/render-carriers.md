# 渲染载体与顶点输入

两条路线都在选族前识别实际绘制者，按已确认分类、材质绑定、Renderer 配置、管线源码与目标 Pass 核验，不把用途、模型或文件名当作载体。选择基线前排除接口不兼容的候选；选定后按 Pass 和变体回查。纯 HLSL 函数不依赖载体时记录调用端约束，不虚构组件。

```text
CarrierContract
  carrierId
  kind: mesh | skinned_mesh | particle_system | trail | line | terrain | ui | sprite | custom | unknown
  producer: 组件、网格或绘制调用与配置来源
  drawMode: 拓扑、批处理、实例化、朝向及空间
  streams[]: 生产字段 → 语义与分量 → 解包 → 插值 → 节点及 Pass
  transforms[]: 坐标空间、形变阶段、法线与负缩放约束
  variants[]: 载体相关的开关、接口和关联 Pass
  evidence[]: 源码、资产与配置 revision
  preview: Web 模型与映射、替代项、缺口及预期
  status: verified | blocked
```

逐个记录流的维数、格式、归一化、通道占用与范围；区分 mesh 输入、顶点到片元的插值器和实例数据。检查 UV 多路复用、切线符号、缺省分量、精度、插值预算、CPU/GPU 形变边界。不能把某个 `TEXCOORD` 固定当成某种业务数据。多个载体共用材质时逐个立约，检查交集与分支；`unknown`、必需流缺失、同分量冲突或缺少可验证来源时阻断相关写入，提出最小缺口，不擅改组件。

| 实际载体 | 核对生产与消费 | 最小对照与 Web 模型 |
| --- | --- | --- |
| MeshRenderer | 模型空间、UV、切线基、顶点色、实例属性与合批 | `sphere/cube/plane/cylinder`，检查缝、正反面和极值；不能据此证明实例批次 |
| SkinnedMeshRenderer | 已变形输入还是着色器内蒙皮、权重与索引、骨矩阵、法线、Bounds、深度及投影路径 | `skinned`，同一时间比较静止与受力区域，恢复时刻；CPU 演示不证明实际骨骼绑定 |
| ParticleSystemRenderer | 实际 Active Vertex Streams 顺序和打包、Billboard/Mesh、模拟空间、颜色、Custom Data、序列帧和软粒子输入 | `particle`，分开改变时间、顶点色和自定义流；不得把默认流当成项目事实 |
| TrailRenderer / LineRenderer | 沿长度/横向 UV、Stretch/Tile、渐变、宽度、对齐、端点、接缝、生成光照数据 | `trail` / `line`，检查首尾色、边缘、方向和宽度；固定带状网格不证明动态拓扑 |
| Terrain | 高度与法线来源、地形实例化、控制图通道与层权重、洞、补绘 Pass、烘焙 UV | `terrain`，对照高低处、层过渡和 UV；不能据此确认地形 LOD、接缝或实际绘制批次 |
| CanvasRenderer / SpriteRenderer | 走 [UI 与 2D 协议](ui-2d.md)，不能互相替换 | `ui` / `sprite`，正交，核验边框、图集与透明度 |
| 自定义绘制 | 实际顶点布局、绘制命令、资源绑定和生命周期 | 没有等价 Web 输入时列缺口，不把球体结果视为该载体通过 |

在[图](rendering-semantic-graph.md)中从顶点消费端追溯至 `carrierId`，外部纹理和缓冲走[资源协议](render-resources.md)。每个必需载体单独运行[预览](web-visual-validation.md)，基线与目标使用相同几何、流、投影、时间和背景；先固定 Shader 参数检查载体，再固定载体检查效果。动态几何变化不能证明材质参数生效。真实生产者、合成样本、未验证行为分开交付，必要证据缺失不得 PASS。
