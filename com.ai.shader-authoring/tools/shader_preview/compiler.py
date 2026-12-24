"""Compile a single named ShaderLab pass for the WebGL2 preview."""
from contextlib import ExitStack
import hashlib
import math
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    from mali_offline_compiler.analyze_shader import TOOLS, invoke, parse_report
finally:
    sys.path.pop(0)


_STRING = r'"(?:[^"\\]|\\.)*"'
_COMMENTS = re.compile(_STRING + r'|//[^\n]*|/\*.*?\*/', re.S)
_BLOCK = re.compile(_STRING + r'|\b(HLSL|CG)(PROGRAM|INCLUDE)\b.*?\bEND\1\b|\b(\w+)\s*\{|[{}]', re.I | re.S)
_NUMBER = r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?'
_PROPERTY = re.compile(
    rf'((?:\[[^\]]*\]\s*)*)(\w+)\s*\(\s*({_STRING})\s*,\s*'
    rf'(\w+)\s*(?:\(([^)]*)\))?\s*\)\s*=\s*'
    rf'(?:({_STRING})\s*\{{\s*\}}|\(([^)]*)\)|({_NUMBER}))\s*')


def _blank(text):
    return re.sub(r'[^\n]', ' ', text)


def _blocks(text):
    """Keep source offsets; HLSL/CG bodies and quoted text are opaque to ShaderLab."""
    stack = []
    for match in _BLOCK.finditer(text):
        if match[1]:
            yield match[2].lower(), match.start(), match.end()
        elif match[0].endswith('{'):
            stack.append(((match[3] or '').lower(), match.start()))
        elif match[0] == '}':
            if not stack:
                raise ValueError('Unbalanced ShaderLab braces')
            name, start = stack.pop()
            yield name, start, match.end()
    if stack:
        raise ValueError('Unbalanced ShaderLab braces')


def _properties(body):
    result, fields = {}, {}
    pos = 0
    body = body.strip()
    while pos < len(body):
        match = _PROPERTY.match(body, pos)
        if not match or match[2] in result:
            raise ValueError(f'Unsupported or duplicate ShaderLab property: {body[pos:pos+80]}')
        tags, key, label, kind, args, texture, vector, scalar = match.groups()
        field = dict(label=label[1:-1].replace(r'\"', '"'), type=kind.lower(),
                     attributes=re.findall(r'\[([^\]]+)\]', tags))
        if field['type'] == 'range':
            bounds = [float(v) for v in (args or '').split(',')]
            if len(bounds) != 2 or not all(map(math.isfinite, bounds)) or bounds[0] > bounds[1]:
                raise ValueError(f'Invalid Range for {key}')
            field['range'] = bounds
        fields[key] = field
        if texture:
            result[key] = texture[1:-1]
        else:
            values = [float(v) for v in (vector if vector is not None else scalar).split(',')]
            if not all(map(math.isfinite, values)) or (vector is not None and len(values) != 4):
                raise ValueError(f'Invalid default for {key}')
            result[key] = values if vector is not None else values[0]
        pos = match.end()
    return result, fields


_BLEND = 'zero one dstcolor srccolor oneminusdstcolor srcalpha oneminussrccolor dstalpha oneminusdstalpha srcalphasaturate oneminussrcalpha'.split()
_STATES = {
    'cull': ('cull', ['off', 'front', 'back']),
    'zwrite': ('zWrite', ['off', 'on']),
    'ztest': ('zTest', 'off never less equal lequal greater notequal gequal always'.split()),
    'alphatomask': ('alphaToMask', ['off', 'on']),
}
_STENCIL_OPS = 'keep zero replace incrsat decrsat invert incrwrap decrwrap'.split()
_STENCIL = {
    'ref': ('stencilRef', range(256), 0),
    'comp': ('stencilComp', 'disabled never less equal lequal greater notequal gequal always'.split(), 8),
    'pass': ('stencilPass', _STENCIL_OPS, 0),
    'fail': ('stencilFail', _STENCIL_OPS, 0),
    'zfail': ('stencilZFail', _STENCIL_OPS, 0),
    'readmask': ('stencilReadMask', range(256), 255),
    'writemask': ('stencilWriteMask', range(256), 255),
}
_GUI_ZTEST = 'unity_GUIZTestMode'


def _render_state(scopes, properties):
    state = dict(cull=2, zWrite=1, zTest=4, src=1, dst=0, srcAlpha=1, dstAlpha=0)
    refs = {}

    def assign(field, token, choices, *, numeric=False):
        refs.pop(field, None)
        if token.startswith('[') and token.endswith(']'):
            key = token[1:-1].strip()
            value = properties.get(key, 8 if field == 'zTest' and key == _GUI_ZTEST else None)
            if value not in range(len(choices)):
                raise ValueError(f'Invalid {field} property {key}: {value}')
            refs[field] = key
            state[field] = int(value)
            return
        word = token.lower()
        if numeric and re.fullmatch(r'[0-9]+', word):
            value = int(word)
            if value >= len(choices):
                raise ValueError(f'Invalid {field}: {token}')
            state[field] = value
        elif field == 'colorMask' and re.fullmatch('[rgba]{1,4}', word) and len(set(word)) == len(word):
            state[field] = sum(1 << 'abgr'.index(c) for c in word)
        elif word in choices:
            state[field] = choices.index(word)
        else:
            raise ValueError(f'Unsupported {field}: {token}')

    def stencil(it):
        if next(it, '') != '{':
            raise ValueError('Expected a ShaderLab Stencil block')
        # A Pass block replaces the entire inherited SubShader stencil state.
        for field, _, default in _STENCIL.values():
            refs.pop(field, None)
            state[field] = default
        seen = set()
        for token in it:
            if token == '}':
                return
            cmd = token.lower()
            if cmd not in _STENCIL or cmd in seen:
                raise ValueError(f'Unsupported or duplicate Stencil command: {token}')
            seen.add(cmd)
            field, choices, _ = _STENCIL[cmd]
            assign(field, next(it, ''), choices, numeric=True)
        raise ValueError('Unclosed ShaderLab Stencil block')

    for scope in scopes:
        tokens = re.findall(_STRING + r'|\[\s*\w+\s*\]|\w+|\S', scope)
        it = iter(tokens)
        previous = None
        has_stencil = False
        for token in it:
            cmd = token.lower()
            if cmd in ('name', 'lod'):
                next(it, '')
            elif cmd in _STATES:
                field, choices = _STATES[cmd]
                assign(field, next(it, ''), choices)
            elif cmd == 'blend':
                src = next(it, '')
                if src.lower() == 'off':
                    src, dst = 'one', 'zero'
                else:
                    dst = next(it, '')
                for field, value in zip(('src', 'dst', 'srcAlpha', 'dstAlpha'), (src, dst, src, dst)):
                    assign(field, value, _BLEND)
            elif cmd == ',' and previous == 'blend':
                assign('srcAlpha', next(it, ''), _BLEND)
                assign('dstAlpha', next(it, ''), _BLEND)
            elif cmd == 'blendop' and next(it, '').lower() == 'add':
                pass
            elif cmd == 'stencil':
                if has_stencil:
                    raise ValueError('Multiple Stencil blocks in one scope')
                stencil(it)
                has_stencil = True
            elif cmd == 'colormask':
                assign('colorMask', next(it, ''), range(16), numeric=True)
            else:
                raise ValueError(f'Unsupported ShaderLab render state: {token}')
            previous = cmd
    if state.pop('alphaToMask', 0):
        raise ValueError('AlphaToMask On is unsupported in the preview')
    return state, refs


_PRAGMA = re.compile(r'^[ \t]*#[ \t]*pragma[ \t]+(\w+)\b([^\n]*)', re.M)


def _variant(text, keywords):
    requested = set(keywords)
    if len(requested) != len(keywords) or any(not re.fullmatch(r'[A-Za-z_]\w*', k) or not k.strip('_') for k in keywords):
        raise ValueError('Expected unique, non-placeholder ShaderLab keywords')
    declared, skipped, local, omitted = set(), set(), set(), []
    edits = []
    for match in _PRAGMA.finditer(text):
        directive, args = match.groups()
        options = args.split()
        if directive == 'skip_variants':
            skipped.update(options)
            continue
        if directive in ('multi_compile_fwdbase_fullshadows', 'multi_compile_fwdbase', 'multi_compile_fog',
                         'multi_compile_instancing', 'multi_compile_shadowcaster', 'multi_compile_fwdadd',
                         'multi_compile_fwdadd_fullshadows') and not options:
            # The standalone compiler cannot expand Unity scene-driven stage groups.
            omitted.append(directive)
            replacement = ''
        elif directive.startswith(('multi_compile', 'shader_feature')):
            if directive not in ('multi_compile', 'multi_compile_local', 'shader_feature', 'shader_feature_local') or not options or not all(re.fullmatch(r'[A-Za-z_]\w*', k) for k in options):
                raise ValueError(f'Unsupported variant pragma: {match[0].strip()}')
            choices = {k for k in options if k.strip('_')}
            selected = requested & choices
            optional = len(choices) < len(options) or (len(options) == 1 and directive.startswith('shader_feature'))
            if declared & choices or len(selected) > 1 or (not selected and not optional):
                raise ValueError(f'Ambiguous or missing keyword selection: {match[0].strip()}')
            declared.update(choices)
            if directive.endswith('_local'):
                local.update(selected)
            # A singleton shader_feature still emits an implicit off variant.
            kind = 'multi_compile_local' if directive.endswith('_local') else 'multi_compile'
            replacement = f'#pragma {kind} {next(iter(selected))}' if selected else ''
        else:
            continue
        # Preserve comments sharing either edge of the pragma line.
        edits.append((match.start() + match[0].index('#'), match.start() + len(match[0].rstrip()), replacement))
    invalid = (requested - declared) | (requested & skipped)
    if invalid:
        raise ValueError(f'Unknown or skipped keywords: {sorted(invalid)}')
    return edits, local, omitted


def _replace(text, edits):
    parts = []
    pos = 0
    for start, end, value in sorted(edits):
        if start < pos:  # nested program/tags inside a hidden pass
            continue
        parts.extend((text[pos:start], value))
        pos = end
    parts.append(text[pos:])
    return ''.join(parts)


def _select(source, pass_name, keywords):
    clean = _COMMENTS.sub(lambda m: m[0] if m[0].startswith('"') else _blank(m[0]), source)
    blocks = list(_blocks(clean))
    passes = [(a, b) for kind, a, b in blocks if kind == 'pass']

    def body(a, b):
        return clean[clean.index('{', a) + 1:b-1]

    def scope(a, b):
        first = clean.index('{', a) + 1
        hidden = [(x-first, y-first, ' ' * (y-x)) for kind, x, y in blocks
                  if kind in ('tags', 'program', 'include', 'pass') and a < x < y < b]
        return _replace(clean[first:b-1], hidden)

    selected = []
    for a, b in passes:
        names = list(re.finditer(r'\bName\s*"([^"\n]+)"', scope(a, b), re.I))
        if len(names) == 1 and names[0][1] == pass_name:
            selected.append((a, b, clean.index('{', a) + 1 + names[0].start()))
    if len(selected) != 1:
        raise ValueError(f'Expected exactly one named pass {pass_name!r}, found {len(selected)}')
    start, end, label = selected[0]
    parents = [(a, b) for kind, a, b in blocks if kind == 'subshader' and a < start < end < b]
    programs = [a for kind, a, b in blocks if kind == 'program' and start < a < end]
    if len(parents) != 1 or len(programs) != 1 or clean[programs[0]:programs[0]+4].upper() != 'HLSL':
        raise ValueError('Standalone preview requires one HLSLPROGRAM in the selected SubShader pass')
    props = [body(a, b) for kind, a, b in blocks if kind == 'properties']
    if len(props) > 1:
        raise ValueError('Multiple Properties blocks')
    properties, fields = _properties(props[0] if props else '')
    state, refs = _render_state([scope(*parents[0]), scope(start, end)], properties)
    if refs.get('zTest') == _GUI_ZTEST and _GUI_ZTEST not in properties:
        # No Canvas drives this built-in here. Expose the Overlay approximation for overrides.
        properties[_GUI_ZTEST] = state['zTest']
        fields[_GUI_ZTEST] = dict(label='UI 深度测试（模拟 Overlay，不跟随 Canvas）', type='int', attributes=[])
    removals = [(a, b, _blank(source[a:b])) for a, b in passes if a != start]
    edits, local, omitted = _variant(_replace(clean, removals), keywords)
    # The standalone driver only recognizes a Name directive at line start.
    if source[source.rfind('\n', 0, label)+1:label].strip():
        edits.append((label, label, '\n'))
    return _replace(source, removals + edits), properties, fields, state, refs, local, omitted, parents[0][0]


def _mirror(shader, root, stack):
    # Keep the source-relative include path, linking siblings rather than walking Assets.
    def link(src, dst):
        if os.name == 'nt':
            import _winapi
            _winapi.CreateJunction(str(src), str(dst))
            stack.callback(dst.rmdir)  # remove the junction, never descend into its target
        else:
            dst.symlink_to(src, target_is_directory=True)
            stack.callback(dst.unlink)

    (root / 'ProjectSettings').mkdir()
    project = next((p.parent for p in shader.parents if p.name.lower() in ('assets', 'packages') and (p.parent / 'Assets').is_dir()), None)
    if project is None:
        (root / 'Assets').mkdir()
        return root / 'Assets' / shader.name
    src, dst = project, root
    for part in shader.relative_to(project).parts:
        for sibling in src.iterdir():
            if sibling == src / part or (src == project and sibling.name not in ('Assets', 'Packages')):
                continue
            if sibling.is_dir():
                link(sibling, dst / sibling.name)
            elif sibling.suffix.lower() in ('.cginc', '.hlsl', '.hlsli', '.inc', '.glsl', '.h'):
                shutil.copyfile(sibling, dst / sibling.name)
        src, dst = src / part, dst / part
        if src != shader:
            dst.mkdir()
    return dst


def compile_shader(shader: Path, pass_name: str, keywords: list[str], timeout: int) -> dict:
    shader = shader.resolve(strict=True)
    raw = shader.read_bytes()
    source = raw.decode('utf-8-sig').replace('\r\n', '\n')
    trimmed, properties, fields, state, refs, local, omitted, subshader = _select(source, pass_name, keywords)
    with tempfile.TemporaryDirectory(prefix='shader-preview-') as temp, ExitStack() as stack:
        path = _mirror(shader, Path(temp), stack)
        path.write_text(trimmed, encoding='utf-8', newline='\n')
        proc = invoke([TOOLS / 'shader_compiler.exe', path], timeout)
    if proc.returncode:
        raise ValueError(f'Shader compilation failed ({proc.returncode}): {proc.stderr.strip()}')
    variants = list(parse_report(proc.stdout))
    if len(variants) != 1:
        raise ValueError(f'Expected one compiled variant, received {len(variants)}')
    name, global_keys, local_keys, stages = variants[0]
    if name != pass_name or sorted(local_keys) != sorted(local) or sorted(global_keys) != sorted(set(keywords) - local):
        raise ValueError(f'Unexpected compiler variant: {name}, global={global_keys}, local={local_keys}')
    if any(code.split('\n', 1)[0].strip() != '#version 300 es' for code in stages.values()):
        raise ValueError('WebGL2 requires GLSL ES 300')
    return {**stages, 'properties': properties, 'fields': fields, 'state': state, 'stateProperties': refs,
            'revision': hashlib.sha256(raw).hexdigest(), 'subshaderOffset': subshader, 'pass': name, 'keywords': keywords,
            'globalKeywords': global_keys, 'localKeywords': local_keys, 'omittedBuiltinPragmas': omitted}
