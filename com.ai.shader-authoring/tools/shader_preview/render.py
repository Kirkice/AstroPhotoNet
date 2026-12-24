"""Compile a ShaderLab variant and capture WebGL2 evidence without Unity Editor."""
import argparse
import base64
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from compiler import compile_shader

HERE = Path(__file__).resolve().parent
MODELS = ('sphere', 'cube', 'plane', 'cylinder', 'particle', 'trail', 'line', 'skinned', 'terrain', 'ui', 'sprite')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def browser_path(explicit):
    if explicit:
        if not explicit.is_file():
            raise ValueError(f'Browser not found: {explicit}')
        return explicit.resolve()
    for env in ('ProgramFiles', 'ProgramFiles(x86)', 'LOCALAPPDATA'):
        if os.getenv(env):
            for sub in ('Google/Chrome/Application/chrome.exe', 'Microsoft/Edge/Application/msedge.exe'):
                candidate = Path(os.environ[env]) / sub
                if candidate.is_file():
                    return candidate
    raise ValueError('Chrome/Edge not found; specify --browser PATH')


def read_json(path):
    obj = json.loads(path.read_text(encoding='utf-8-sig'))
    if not isinstance(obj, dict):
        raise ValueError(f'{path} must contain a JSON object')
    return obj


def numeric(value):
    return type(value) in (float, int) and math.isfinite(value)


def validate_values(values):
    if not isinstance(values, dict):
        raise ValueError('Expected an object of uniform values')
    for key, v in values.items():
        if not numeric(v) and not (isinstance(v, list) and v and all(map(numeric, v))):
            raise ValueError(f'{key} must be a finite number or numeric array')


def validate_fixtures(settings):
    fixture = settings['stencilFixture']
    if fixture is not None:
        if not isinstance(fixture, dict) or set(fixture) != {'rect', 'value'}:
            raise ValueError('stencilFixture requires rect and value')
        rect = fixture['rect']
        if (not isinstance(rect, list) or len(rect) != 4 or not all(map(numeric, rect))
                or not 0 <= rect[0] < rect[2] <= 1 or not 0 <= rect[1] < rect[3] <= 1
                or type(fixture['value']) is not int or not 1 <= fixture['value'] <= 255):
            raise ValueError('Expected normalized stencil bounds and a value of 1–255')
    for name, resource in settings['resources'].items():
        if (not isinstance(resource, dict) or set(resource) != {'kind', 'source', 'producer', 'stage', 'encoding'}
                or not all(isinstance(v, str) and v.strip() for v in resource.values())
                or resource['source'] not in ('snapshot', 'synthetic')):
            raise ValueError(f'Invalid resource declaration: {name}')
        value = settings['textures'].get(name)
        if not value or (resource['source'] == 'snapshot' and not isinstance(value, str)):
            raise ValueError(f'{name}: explicit texture required for {resource["source"]}')


def prepare(args):
    case = read_json(args.case) if args.case else {}
    settings = dict(model='sphere', camera=[0, 0, 3.5], fov=38, time=0, background=[20, 24, 32],
                    uniforms={}, textures={}, attributes={}, resources={}, stencilFixture=None)
    samples = case.pop('samples', None)
    profiles = [HERE / 'profiles/generic-unity.json']
    if args.profile != 'generic-unity':
        profiles.append(Path(args.profile).resolve(strict=True))
    for profile in profiles:
        for key, values in read_json(profile).items():
            if key not in ('uniforms', 'textures', 'attributes') or not isinstance(values, dict):
                raise ValueError(f'Invalid runtime section {key} in {profile}')
            if key == 'textures':
                for name, value in values.items():
                    if isinstance(value, str) and not value.startswith('data:image/'):
                        values[name] = str((profile.parent / value).resolve())
            settings[key].update(values)
    for key, value in case.items():
        if key not in settings:
            raise ValueError(f'Unknown case option: {key}')
        if isinstance(settings[key], dict):
            if not isinstance(value, dict):
                raise ValueError(f'{key} must be an object')
            settings[key].update(value)
        else:
            settings[key] = value
    if args.model:
        settings['model'] = args.model
    if settings['model'] not in MODELS:
        raise ValueError('Unsupported model')
    validate_fixtures(settings)
    for name, source in settings['attributes'].items():
        if not (isinstance(source, str) and source or
                isinstance(source, list) and len(source) == 4 and all(map(numeric, source))):
            raise ValueError(f'Expected a stream name or four finite components for {name}')
    camera, bg = settings['camera'], settings['background']
    if not isinstance(camera, list) or len(camera) != 3 or not all(map(numeric, camera)) or not any(camera):
        raise ValueError('camera must be a nonzero xyz position')
    if not isinstance(bg, list) or len(bg) != 3 or any(type(v) is not int or not 0 <= v <= 255 for v in bg):
        raise ValueError('background must be RGB8')
    if not numeric(settings['fov']) or not 0 < settings['fov'] < 180 or not numeric(settings['time']):
        raise ValueError('Invalid fov or time')
    validate_values(settings['uniforms'])
    if args.sweep:
        if samples is not None:
            raise ValueError('Use either samples or --sweep')
        key, sep, sequence = args.sweep.partition('=')
        if not sep or not key:
            raise ValueError('Expected --sweep NAME=0,0.5,1')
        numbers = [float(v) for v in sequence.split(',')]
        if len(numbers) < 2:
            raise ValueError('A sweep requires two or more values')
        samples = [dict(label=f'{key}={v:g}', values={key:v}, expect='same' if v == numbers[0] else args.expect)
                   for v in numbers]
    if samples is None:
        samples = [dict(label='preview', values={})]
    if not isinstance(samples, list) or not 1 <= len(samples) <= 64:
        raise ValueError('Expected 1–64 sample objects')
    for i, sample in enumerate(samples):
        if not isinstance(sample, dict) or sample.keys() - {'label','values','expect','time','allowEmpty','probes'}:
            raise ValueError(f'Invalid sample {i}')
        probes = sample.get('probes', [])
        if not isinstance(probes, list) or len(probes) > 64:
            raise ValueError(f'Expected up to 64 pixel probes in sample {i}')
        for probe in probes:
            if (not isinstance(probe, dict) or set(probe) != {'x', 'y', 'rgb', 'tolerance'}
                    or not all(numeric(probe[k]) and 0 <= probe[k] <= 1 for k in ('x', 'y'))
                    or not isinstance(probe['rgb'], list) or len(probe['rgb']) != 3
                    or not all(type(v) is int and 0 <= v <= 255 for v in [*probe['rgb'], probe['tolerance']])):
                raise ValueError(f'Invalid pixel probe in sample {i}')
        sample.setdefault('label', str(i))
        sample.setdefault('expect', 'changed')
        validate_values(sample.setdefault('values', {}))
        if sample['expect'] not in ('changed', 'same', 'observe') or not numeric(sample.get('time', 0)):
            raise ValueError(f'Invalid expectation/time for sample {i}')
        if type(sample.get('allowEmpty', False)) is not bool:
            raise ValueError('allowEmpty must be boolean')
    files = {}
    for name, value in settings['textures'].items():
        if not isinstance(value, str):
            continue
        if value.startswith('data:image/'):
            prefix, _, encoded = value.partition(',')
            if prefix not in ('data:image/png;base64', 'data:image/jpeg;base64', 'data:image/webp;base64'):
                raise ValueError(f'Unsupported embedded image: {name}')
            files[name] = dict(source='embedded', sha256=digest(base64.b64decode(encoded, validate=True)))
            continue
        path = (args.case.parent / value if args.case else Path(value)).resolve()
        mime = {'.png':'png', '.jpg':'jpeg', '.jpeg':'jpeg', '.webp':'webp'}.get(path.suffix.lower())
        if not mime:
            raise ValueError(f'Unsupported local image: {path}')
        data = path.read_bytes()
        files[name] = dict(path=str(path), sha256=digest(data))
        settings['textures'][name] = f'data:image/{mime};base64,' + base64.b64encode(data).decode('ascii')
    return settings, samples, files


def compile_input(path, args):
    if len(set(args.passes)) != len(args.passes) or len(args.passes) > 16:
        raise ValueError('Expected 1–16 distinct named passes in draw order')
    selections = {name: list(args.keyword) for name in args.passes}
    for entry in args.pass_keyword:
        name, sep, keyword = entry.partition('=')
        if not sep or not keyword or name not in selections:
            raise ValueError(f'Expected --pass-keyword SELECTED_PASS=KEYWORD, got {entry}')
        selections[name].append(keyword)
    variants, metadata = [], []
    path = path.resolve()
    for name, keywords in selections.items():
        variant = compile_shader(path, name, keywords, args.timeout)
        if variants and any(variant[k] != variants[0][k] for k in ('revision', 'subshaderOffset')):
            raise ValueError('All passes must belong to the same revision and SubShader')
        variants.append(variant)
        info = {k:v for k,v in variant.items() if k not in ('vertex', 'fragment')}
        info['glslSha256'] = {k:digest(variant[k].encode()) for k in ('vertex', 'fragment')}
        metadata.append(info)
    summary = metadata[0] if len(metadata) == 1 else dict(revision=variants[0]['revision'], passes=metadata)
    summary['path'] = str(path)
    return variants, summary


def write_inspector(output, request):
    # Bundle the pinned ES modules as data, never interpolate ShaderLab labels into HTML.
    modules = {}
    for name in ('three.core.js', 'three.module.js', 'bindings.js', 'carriers.js', 'runtime.js', 'inspector.js'):
        directory = HERE / 'node_modules/three/build' if name.startswith('three.') else HERE
        modules[name] = (directory / name).read_text(encoding='utf8')
    template = (HERE / 'inspector.html').read_text(encoding='utf8')
    data = json.dumps(dict(modules=modules, request=request), ensure_ascii=False).replace('<', r'\u003c')
    (output / 'inspector.html').write_text(template.replace('<!--BUNDLE-->', data), encoding='utf8')


def capture(args, report):
    node = shutil.which('node')
    if not node or not all((HERE / 'node_modules' / dep / 'package.json').is_file() for dep in ('three','playwright-core')):
        raise ValueError('Install Node.js 20+ and run npm ci --ignore-scripts in tools/shader_preview')
    browser = browser_path(args.browser)
    settings, samples, files = prepare(args)
    report.update(profile=args.profile, size=args.size, tolerance=args.tolerance,
                  settings={**settings, 'textures':{**settings['textures'], **files}})
    target, report['target'] = compile_input(args.shader, args)
    baseline = None
    if args.baseline:
        baseline, report['baseline'] = compile_input(args.baseline, args)
    payload = dict(browser=str(browser), size=args.size, settings=settings, samples=samples,
                   target=target, baseline=baseline, tolerance=args.tolerance)
    write_inspector(args.output, dict(target=target, settings=settings, samples=samples, size=args.size,
                                      profile=args.profile, name=args.shader.stem, models=MODELS))
    report['inspector'] = 'inspector.html'
    with tempfile.TemporaryDirectory(prefix='web-shader-') as temp:
        request = Path(temp) / 'request.json'
        request.write_text(json.dumps(payload, allow_nan=False), encoding='utf8')
        result = subprocess.run([node, HERE / 'capture.mjs', request, args.output], capture_output=True,
                                encoding='utf8', errors='replace', timeout=args.timeout)
    if result.returncode:
        raise RuntimeError(result.stderr.strip()[-3500:])
    report.update(json.loads(result.stdout))
    report['status'] = 'revise' if any(frame.get('failure') for frame in report['frames']) else 'needs_visual_review'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('shader', type=Path)
    parser.add_argument('--pass', dest='passes', action='append', required=True, help='Repeat in draw order')
    parser.add_argument('--pass-keyword', action='append', default=[], metavar='PASS=KEYWORD')
    parser.add_argument('--keyword', action='append', default=[])
    parser.add_argument('--profile', default='generic-unity', help='generic-unity or a local runtime JSON path')
    parser.add_argument('--model', choices=MODELS)
    parser.add_argument('--case', type=Path)
    parser.add_argument('--sweep', help='Uniform=0,0.5,1,0')
    parser.add_argument('--expect', choices=['changed','same','observe'], default='changed')
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--tolerance', type=int, default=0, help='Per-channel RGB8 tolerance')
    parser.add_argument('--size', type=int, default=384)
    parser.add_argument('--browser', type=Path)
    parser.add_argument('--timeout', type=int, default=60)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not 32 <= args.size <= 2048 or not 0 <= args.tolerance <= 255 or args.timeout < 1:
        parser.error('Expected size 32–2048, tolerance 0–255 and a positive timeout')
    try:
        args.output.mkdir(parents=True, exist_ok=False)
    except OSError as exc:
        parser.error(f'Use a fresh output directory: {exc}')
    report = dict(backend='three-webgl2', status='blocked')
    try:
        capture(args, report)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        report['error'] = str(exc)
    path = args.output / 'report.json'
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf8')
    print(json.dumps(dict(status=report['status'], report=str(path.resolve()), error=report.get('error'),
                          inspector=str((args.output / 'inspector.html').resolve()) if 'inspector' in report else None)))
    return {'needs_visual_review':0, 'revise':1, 'blocked':2}[report['status']]


if __name__ == '__main__':
    sys.exit(main())
