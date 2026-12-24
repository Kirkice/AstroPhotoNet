# Three.js / WebGL2 视觉验收

这是唯一视觉后端。独立预览直接执行本协议，不要求知识库、Unity Editor、MCP、场景、材质资产或原生编译。完整生成任务仍保留授权、Unity 编译、Console、GUI、Review 和最终用户验收；Web 成功不替代它们。禁止打开 Unity 场景、导入验证资产、修改项目材质或回退 Unity 截图。Web 不可用时明确标记 BLOCKED。

## 准备

从 Skill 根目录运行 [render.py](../tools/shader_preview/render.py)。环境为 Windows x64、Python 3.10+、Node.js 20+ 和本机 Chrome 或 Edge；`--browser` 可指定浏览器程序。首次在可信环境安装[锁定依赖](../tools/shader_preview/package-lock.json)：

```sh
npm ci --prefix tools/shader_preview --ignore-scripts --no-audit --no-fund
```

不自动下载浏览器。运行时使用独立的无头 Chromium 和软件 WebGL2，页面请求只读本工具模块，不启动 HTTP 服务，不上传源码或贴图。输出使用全新目录，不写入项目 Assets 或 Packages。

## 输入与执行

1. 默认使用 [generic-unity](../tools/shader_preview/profiles/generic-unity.json)。项目专用输入可用 `--profile` 指定外部 JSON 文件，仅包含 `uniforms`、`textures`、`attributes` 中需要覆盖的对象，格式与通用配置一致。相对贴图路径以声明它的 JSON 文件为准。核验来源、revision、实际 Pass、关键字、模型与观察条件。基线对照预先固定 RGB8 逐通道容差及来源；默认 0，不按结果调大。互斥路径分开运行；确认共享附件的绘制可按下文合成。
2. [编译前端](../tools/shader_preview/compiler.py)在临时工作区选取命名 Pass 和显式变体，复用 `shader_compiler.exe` 与 Mali 的报告解析，不从场景或材质推断变体。目标仍需要其真实 Include、管线包和工程目录。核对报告中的变体和省略的内置 pragma，预览不证明其他变体可编译。不能用手写 GLSL、替代着色器或 Three.js 自带光照近似交付 Shader。
3. [浏览器驱动](../tools/shader_preview/capture.mjs)通过 [Three.js 运行时](../tools/shader_preview/runtime.js)生成几何、相机、矩阵与画布。[WebGL2 绑定器](../tools/shader_preview/bindings.js)只选择编译器自带的无显式 uniform location/binding 分支，按真实程序反射结果写入属性、纹理、普通 uniform 与 std140 缓冲区。记录不支持的输入或编译错误，不改项目 Shader 来迁就预览。

示例：假设目标包含 `Forward` Pass 和 `_Gain` 强度属性。请替换为工程实际声明，`--keyword` 可重复，输出目录必须不存在。

```sh
python tools/shader_preview/render.py Example.shader --pass Forward --sweep _Gain=1,0.5,1 --output captures/default
python tools/shader_preview/render.py Example.shader --pass Forward --profile runtime.json --case case.json --output captures/custom
```

`--model` 选择下列载体，覆盖 case 的 `model`；`--size` 为正方形边长（32–2048）；`--timeout` 为每个编译或浏览器阶段的秒数。`--baseline` 指定原 Shader，按相同 Pass、关键字与控制输入额外捕获首帧。若基线 Pass、变体或新增参数无法直接共用，不得偷换基线；保留两端原图及控制证据，无法可靠对照则阻断等价项。

## 有序 Pass 与像素探针

按[调度协议](pass-scheduling.md)从已核验的实际事件顺序选择 1–16 个不同名称的 HLSLPROGRAM Pass。单 Pass 命令不变。示例假定同一文件内存在写模板的 Mask 与消费模板的 Fill，只有 Fill 声明 USE_TEX：

```sh
python tools/shader_preview/render.py Example.shader --pass Mask --pass Fill --pass-keyword Fill=USE_TEX --model ui --case case.json --output captures/composite
```

- 重复 `--pass` 指定绘制顺序，不自动推断调度。`--keyword` 应用于每个 Pass，`--pass-keyword 名称=关键字` 追加单个选择，可重复。每个 Pass 独立编译并检查选项、同一文件 revision 和同一 SubShader。指定 `--baseline` 时按同序列与变体独立重绘，基线与目标不互相继承附件。
- 每个样本只在序列开始时清屏（背景 Alpha=1、深度 1、模板 0 或预置），各 Pass 共享 RGBA8 和深度模板，分别应用渲染状态，最终读取 RGB。仅模拟一个物体、同一视点与固定外部输入；不实现任意跨 Pass 纹理回读。声明资源须被目标序列至少一个 Pass 消费，逐 Pass 从 programs 核对实际读者。多 Pass 元数据见 `target.passes`、`baseline.passes` 和 `frames[].passes`；单 Pass 保留原结构。检查器可选择绘制到某一步，默认完整序列；参数和贴图对所有消费它们的 Pass 生效。切换前缀不改原报告；导出的是材质配置，不含绘制命令和测试断言。
- 每个目标样本可附 `probes` 数组（至多 64 个）。例如 `{"x":0.5,"y":0.5,"rgb":[255,0,0],"tolerance":2}`。归一化坐标以左下为原点，各轴取 floor(坐标 × 尺寸)，1 对应末像素。RGB 与容差均为 0–255 整数。最终颜色逐通道检查，报告实际值、列行、最大误差和通过状态；任一点超差判 revise，不替代全帧差异或人工复核。基线不套用目标探针。覆盖模板内外、描边带、[SDF 边界](procedural-sdf.md)时按实际投影选择点，避免误将插值或背景当成目标。

## 多载体与外部输入

按[载体协议](render-carriers.md)每个组合单独运行。`report.json` 的 `carrier` 记录[合成几何](../tools/shader_preview/carriers.js)的来源、投影、限制和动态标志，`programs[].attributes` 是实际绑定。标准输入为 position、normal、tangent 和 uv；无色流时 COLOR0 为白色。`attributes` 可显式覆盖语义映射，优先级为 case > 外部运行时 > 载体 > 通用默认；缺失活动流或不支持的整数输入会阻断。

| `--model` | 预览输入 |
| --- | --- |
| `sphere`（默认）、`cube`、`plane`、`cylinder` | 透视基础体 |
| `particle` | 四个朝向默认相机的动态四边形、2×2 图集、COLOR0、TEXCOORD1=`custom`（局部 UV、相位、种子） |
| `trail`、`line` | 两种静态曲带，带宽度、沿线 UV 和 COLOR0；不生成运行时历史 |
| `skinned` | CPU 双骨蒙皮，浮点权重与索引，已变形坐标，不能再执行一遍 GPU 蒙皮 |
| `terrain` | 倾斜高度场、坡度法线、TEXCOORD1=`uv1`，不含真实烘焙 |
| `ui`、`sprite` | 正交视野 ±1.25，白色 COLOR0；九宫格或中心图集 UV 0.25–0.75，详见 [UI/2D](ui-2d.md) |

```sh
python tools/shader_preview/render.py Example.shader --pass Forward --model particle --case motion.json --output captures/particle
```

`motion.json` 示例（只验证时间响应与可重复性；动态网格自身就会变化）：

```json
{"samples":[{"time":0},{"time":0.75},{"time":0,"expect":"same"}]}
```

`--case` 可声明[必需资源](render-resources.md)及模板预置。下例仅适用于有活动 `_MainTex` 且按 Ref=1、Equal 读取模板的 Pass。普通材质槽无需声明。每个 `resources` 条目必须完整填写下列五个非空字段。`source` 取 `snapshot`（显式本地或内嵌图像）或 `synthetic`（图像或 RGBA8 常量）。缺输入或目标变体未消费该采样器时阻断。来源、时序与编码是待核实的声明，不执行自动解码或管线捕获。场景颜色、深度、反射与光照贴图须按真实符号和解码路径分别声明。

```json
{
  "model":"ui",
  "textures":{"_MainTex":"atlas.png"},
  "resources":{"_MainTex":{"kind":"atlas","source":"snapshot","producer":"Image","stage":"before UI","encoding":"RGBA8"}},
  "stencilFixture":{"rect":[0.25,0.25,0.75,0.75],"value":1}
}
```

支持 ShaderLab 单面 Stencil 与 ColorMask（非 MRT）；`unity_GUIZTestMode` 未声明时模拟 Overlay 的 Always，可显式覆盖。每帧清空模板为 0，可用 `stencilFixture` 将左下为原点的归一化 `[左,下,右,上]` 区域初始化为 1–255。用真实模板测试绘制，不修改着色代码；不模拟 Canvas 层级或 Mask 写者。无 Stencil 块不得传此项。仅写模板/深度的 Pass 不能用空颜色图证明通过。

## 交互材质检查器

顶部可切换合成载体和时间，保留已调材质。当前载体缺少必要流时提示并保留上一个可用载体。页脚可查看合成限制。导出配置保留载体、时间和资源声明；手动替换的声明资源标为合成输入，不能沿用旧快照来源。交互不更新原报告，导出后须重新采集。

每次预览随报告交付 `inspector.html`，给用户可直接打开的文件路径。它打包当前目标的真实 GLSL、运行时、样本和输入贴图；双击用 Chrome/Edge 打开，无需服务器。只用于本地查看，不要公开分发含工程源码或贴图的 HTML、配置文件。

- 不必等待用户提供贴图。未指定的活动 2D 槽先用测试配置、Profile 或 ShaderLab 默认纹理；仍为空时用白色，缺失的 Cube 用黑色，记录于 `programs[].fallbackTextures`。无法提供的文件不要填写虚假路径。依赖真实贴图才能判断的部分仍须列为未覆盖。
- 右侧仅显示当前变体实际使用的 2D 采样器和可编辑材质属性。拖入或点击选择本地 PNG、JPEG、WebP，支持替换和还原；可调数值、范围、颜色、向量、枚举和开关。数值开关不重编译关键字，切换变体应重新运行命令。切换样本或全部还原会放弃本次调节。不会修改工程资源。
- 保存 PNG 只记录当前画面。要用当前参数和贴图重新验收，点击「导出配置」，将包含嵌入图片的 `material.json` 用作 `--case`，保持相同 Shader、Profile、Pass、关键字和尺寸，再指定 `--sweep` 或添加 `samples`。手动调节不追溯修改之前的报告。

## 多参数测试

`--case path/to/case.json` 支持下列格式，省略字段沿用运行时和程序默认值。路径相对 JSON 文件。`samples` 与 `--sweep` 互斥；单次最多 64 组。每个样本独立从固定配置起算，不继承上一帧参数。示例假设输入颜色、贴图与强度相乘，不代表项目命名规范。

```json
{
  "model": "sphere", "camera": [0,0,3.5], "fov": 38, "time": 0,
  "background": [20,24,32],
  "uniforms": {"_Tint": [1, 0.6, 0.2, 1]},
  "textures": {"_MainTex": [255,255,255,255]},
  "samples": [
    {"label":"neutral", "values":{"_Gain":1}},
    {"label":"dim", "values":{"_Gain":0.5}},
    {"label":"reset", "values":{"_Gain":1}, "expect":"same"}
  ]
}
```

- `uniforms` 和 `values` 为数值或扁平数组，优先级：样本 > 测试配置 > 项目运行时 > 通用运行时 > ShaderLab 默认值。每帧可指定 `time`（秒）。`attributes` 以 `TEXCOORD1` 等语义名映射到 `uv` 等几何属性或四分量常量。常量不能证明真实粒子流或蒙皮正确。
- `textures` 可使用 RGBA8 常量或 PNG/JPEG/WebP 本地 2D 路径。按原始通道采样，Y 翻转，线性过滤与 mipmap，不自动应用 Unity 纹理导入设置。Cube 仅支持常量面。测试输入不能证明实际 GI、反射、阴影或色调映射。
- 独立核对各参数的采样通道、乘数、遮罩、查找表与光照路径。通道为零或缺少光照时，参数可能已绑定但画面无变化。只按当前工程证据补充运行时输入，不猜测纹理打包、函数接口或灯光默认值。
- 第一组为可见中性状态；后续 `expect` 为 `changed`（默认）、`same` 或 `observe`（仅观察）。只有设计上允许完全消失的非首帧才设 `allowEmpty: true`。单帧只能预览；没有原基线时关闭回归只证明本次中性状态可重复，不是原版等价证据。

## 结果与判定

- `report.json` 记录源码与 GLSL 摘要、参数、变体、状态、资源、浏览器、绑定、未启用参数 `inactive`、隐式零值 `implicitZeros`、每帧 PNG 及哈希。关联当前知识库的依赖 revision；源码、Include、Profile 或控制输入改变后旧证据失效。保留失败诊断。
- 除原版对照外均与目标首帧比较。差异图为各像素 RGB 最大绝对差；`changedPixels` 是超过 `--tolerance` 的像素数。固定纯色背景与单模型使全帧比较覆盖轮廓。`visiblePixels` 只用于空帧检测，不能替代目标识别。若要核验 Alpha，需分别使用可控背景、已授权的灰度/裁剪调试输出，不能将 RGB 差异误认作 Alpha 正确。
- 退出 2 / `blocked`：工具、编译、资源或运行环境不满足要求。退出 1 / `revise`：缺少可见目标或响应违反预期，检查绑定、输入与设计后定位问题。退出 0 / `needs_visual_review`：仅说明采集成功，绝不自动 PASS。逐张查看 PNG 与差异图，核实目标、变化区域、方向、强度、叠加关系和恢复情况；按[等价协议](shader-parity.md)记录人工结论与证据路径。
- 对每个测试检查实际生效参数、隐式零输入、合成资源和省略的 pragma。必需能力缺失或无法判别时单列 BLOCKED；低配裁剪等预期不活跃参数需源码证据。无法还原的专用顶点流、烘焙、项目额外 Pass、屏幕空间资源及真实阴影等不得凭球体结果放行。独立请求只报告 Web 覆盖范围；完整任务的所有必需项通过且用户接受后才可最终 PASS。
