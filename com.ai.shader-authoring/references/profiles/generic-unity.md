# Generic Unity Shader Project Profile

```yaml
id: generic-unity
version: 3
engine: unity
detection:
  fallback: true
domainCandidates:
  character: []
  scene: []
  vfx: []
  ui: []
  sprite: []
  sharedLibrary: []
shaderGui:
  mode: preserve_existing
  requiredForNewShaders: false
  requiredForMaterialUpdates: false
  policy: null
review:
  enabled: false
  policy: null
  codeScopes: []
  protectedScopes: []
validation:
  backend: webgl2
  runtime: generic-unity
performance:
  mode: auto_if_available
  policy: ../performance-acceptance.md
```

## 行为

- 不预设角色、场景、特效、UI、2D 精灵和共享库目录；通过 `domain-discovery.md` 从真实工程发现候选并让用户确认。
- 保留目标及基线已有的 `CustomEditor`；无自定义编辑器时使用 Unity 默认 Inspector。
- 不执行项目专属 Review 脚本，但仍执行文件范围与 revision 检查、参考契约检查、静态检查、Unity 编译和 Console 门禁。
- 按 [WebGL2 视觉验证](../web-visual-validation.md) 使用 `generic-unity` 运行时；项目专属输入必须单独核验，不能用通用默认值证明工程实际表现。
- Mali 分析统一使用 Skill 自带本地 CLI；CLI 不可用或不支持目标 Shader 时保留静态报告，不阻断视觉验收。
