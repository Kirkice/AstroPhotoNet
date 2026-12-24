# Mali Offline Compiler runtime (Windows x64)

Source: Arm Performance Studio 2024.6, local installed distribution.

This directory intentionally versions the Windows runtime so developers do not need a
machine-specific Arm installation path. The compiler is a separate process, not embedded
inside qrenderdoc.exe.

Included runtime:
- malioc.exe
- graphics/Mali-Gxx_r51p0-00rel0.dll
- graphics/Mali-Gxx_r53p0-00rel0.dll
- graphics/Mali-T600_r23p0-00rel0.dll
- external/glslang.exe
- license_terms/license_agreement.txt
- license_terms/third_party_licenses/mali_offline_compiler/third_party_licenses.txt

`qrenderdoc/malioc.props` copies this runtime next to qrenderdoc.exe after a build.
`util/buildscripts/scripts/make_package_win32.sh` includes it in the x64 Windows
package and enables the corresponding Installer64.wxs components. An explicit
MALIOC_ROOT overrides the repository runtime. The x86 installer does not include
this x64 compiler. MaliOCEnabled=no disables package bundling.

The SHA256SUMS file records the included vendor files. Samples, local test shaders
and the manual PDF are intentionally excluded.

## Analyze a Unity shader

With Python 3 on Windows, run from this directory:

```bat
python analyze_shader.py "C:\path\to\UnityProject\Assets\Example.shader" --gpu Mali-G78
```

The script reads GLES 3 from the bundled `shader_compiler.exe` stdout, extracts the vertex and fragment programs for each Pass and keyword combination, and calls the adjacent `malioc.exe` for each stage and requested GPU. Repeat `--gpu` for multiple cores; use `malioc.exe --list` for available targets. It returns a JSON summary on stdout with the Shader SHA-256, coverage, failure reasons and `--top-k` samples per GPU and stage (default 5). Use `--raw-output PATH` for detailed per-stage reports; the file must not already exist. `--max-longest-path-cycles` and `--max-work-registers` set optional Mali budgets across all measured samples; `--collect-only` disables rating. A partial or failed run returns a nonzero exit code. No Unity Editor is launched, and the source and project files are not modified. The temporary stage files are removed after analysis.

For GLES 3.0 only, the adapter removes explicit UBO binding from the generated `UNITY_BINDING(x)` macro before passing GLSL to MaliOC, preserving `std140`. This adjustment is recorded per stage as `removedExplicitUnityUboBindings`. Inputs are limited to ShaderLab passes and variants supported by the bundled shader compiler; this tool does not replace Unity's compile or visual-acceptance gates.

## Licensing

These are third-party Arm binaries, not covered by RenderMax's source license.
Preserve the accompanying Arm and third-party notices. The supplied Arm EULA
restricts redistribution; copying these files into a repository or installer does
not itself establish permission to redistribute them. Confirm the applicable Arm
redistribution authorization before publishing the repository or shipping packages.
