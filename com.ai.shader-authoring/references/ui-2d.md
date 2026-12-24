# UI / 2D Shader 专项

`ui` 与 `sprite` 是两个独立用途，均可用通用图。UI 上播放的特效仍优先核验 UI 契约；贴图是 Sprite 不等于通过 SpriteRenderer 绘制。依据实际组件、材质修改器和管线确认，不因“2D”自动选择某类。TMP 也可能是世界空间网格，按真实载体核验。复用同一[载体](render-carriers.md)与[资源](render-resources.md)流程；不另选第二套结构基线。

```text
UI2DContract
  consumer: 组件、Canvas 模式或 2D Renderer、批处理方式与版本
  geometry: Rect、枢轴、顶点流、变换和翻转
  atlas: 纹理来源、UV 范围、旋转、边距与分离 Alpha
  tint: 顶点色、材质色、外部颜色与透明度的合成顺序
  clipping: 裁剪空间、软边、关键字、模板写读和恢复
  states: Blend、ColorMask、ZTest、ZWrite、Cull、Queue、排序及绑定者
  validationCases[]: 控制变量、Pass、预期、证据与限制
```

## 基线选择与不可破坏项

- **UGUI**：追踪实际 Graphic、CanvasRenderer、材质修改器和运行时派生材质。核对 Overlay、Camera、World Space 的投影和深度来源，保留每渲染器纹理、额外通道、采样偏移、顶点颜色、CanvasGroup 透明度与批处理约束。Image 的 Simple、Sliced、Tiled、Filled 及 RawImage 的 UV Rect 按使用情况核验；图集 UV 不等同于控件内 0–1 坐标。缺少局部坐标时不得占用已用流或私改 Canvas。
- **Mask**：追踪模板写入、内容测试、嵌套位和退出恢复。逐项保留 Ref、Comp、Pass、Fail、ZFail、ReadMask、WriteMask、ColorMask 的属性驱动与实际默认值。区分仅写模板的不可见 Mask 与可见内容；不把关闭颜色写入的空图当成可见验收。不能用普通 Alpha 裁剪替代模板协议。
- **RectMask2D**：分别追踪区域与顶点的坐标空间、像素缩放、Softness、裁剪分支与 Alpha Clip 阈值；核验裁剪前后预乘顺序和边界。保留基线关键字，不能把 CSS、Web 剪刀框或模板矩形当成 Shader 裁剪实现。
- **SpriteRenderer**：核验精灵图集旋转与紧密网格、九宫格、外部 Alpha、Flip、Renderer Color、SpriteMask、排序与批次。区分 Unlit 与真实 2D 光照入口；受光时追踪法线、遮罩、形状灯、混合样式与相关 Pass，不能换成普通 3D 主光。Tilemap 另查实际网格和批次。
- **文字与 SDF**：只从已确认的字体基线派生，区分字形距离与普通透明贴图。保留字形图集、梯度尺度、屏幕导数、描边/阴影扩张、材质预设与裁剪路径。不能用一张白图证明文字边缘正确。

## 阶段检查

1. 原版与目标同输入核对几何、UV、色彩和默认状态。检查非白顶点色、半透明叠加、深浅背景和开关恢复；避免二次预乘或重复乘色。
2. 按实际功能分别检查边框拉伸、图集相邻色渗漏、翻转、缩放、裁剪内外与边缘、嵌套 Mask、写入后恢复、排序遮挡。每项给出可观察差异和不应变化项，不能用全图像素计数替代区域检查。
3. Web `--model ui` 与 `--model sprite` 只提供合成几何与正交投影。用真实编译的裁剪变体和 `uniforms` 输入矩形，或用 `stencilFixture` 预置模板测试读者；分别固定其它变量比较。预置值不证明写者、嵌套恢复、真实 Canvas、字体排版或 2D Light 已工作。缺少必需证据按主流程阻断，不静默切成普通透明平面。
