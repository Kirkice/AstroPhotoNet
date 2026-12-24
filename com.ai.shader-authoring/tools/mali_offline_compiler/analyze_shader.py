"""Compile a Unity ShaderLab shader, then analyze its GLES stages using MaliOC."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile


TOOLS = Path(__file__).resolve().parent
VARIANT = re.compile(r'^Global Keywords: ([^\n]*)\nLocal Keywords: ([^\n]*)\n"\n(.*?)^"$', re.M | re.S)


def split_stages(code):
    stages = {}
    depth = 0
    for line in code.splitlines(keepends=True):
        directive = re.match(r'^\s*#\s*(\w+)(?:\s+(\w+))?', line)
        command, arg = directive.groups() if directive else (None, None)
        if depth == 0:
            if not line.strip():
                continue
            if command != 'ifdef' or arg not in ('VERTEX', 'FRAGMENT') or arg in stages:
                raise ValueError('Unexpected outer GLES stage wrapper')
            stage = arg
            stages[stage] = []
            depth = 1
            continue
        if command == 'endif':
            depth -= 1
            if not depth:
                continue
        elif command in ('if', 'ifdef', 'ifndef'):
            depth += 1
        stages[stage].append(line)
    if depth or set(stages) != {'VERTEX', 'FRAGMENT'}:
        raise ValueError('Expected complete vertex and fragment GLSL')
    result = {}
    for name, lines in stages.items():
        code = ''.join(lines).lstrip()
        if not code.startswith('#version '):
            raise ValueError(f'{name} GLSL has no version directive')
        result[name.lower()] = code
    return result


def parse_report(text):
    sections = re.split(r'^Pass \{\nName "([^"\n]+)"\n', text, flags=re.M)
    if not sections[0].startswith('// Standalone GLES3 report') or len(sections) < 3:
        raise ValueError('Unrecognized shader_compiler.exe report')
    for name, body in zip(sections[1::2], sections[2::2]):
        matches = list(VARIANT.finditer(body))
        if not matches or len(matches) != body.count('\nGlobal Keywords: ') + body.startswith('Global Keywords: '):
            raise ValueError(f'Malformed variant report for pass {name}')
        for match in matches:
            keywords = lambda value: [] if value.strip() == '<none>' else value.split()
            yield name, keywords(match[1]), keywords(match[2]), split_stages(match[3])


def invoke(command, timeout):
    return subprocess.run([str(v) for v in command], cwd=TOOLS, capture_output=True,
                          encoding='utf-8', errors='replace', timeout=timeout)


def mali_metrics(report, core, stage):
    def number(value):
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError('Missing or invalid Mali metric')
        return value

    try:
        shader, = report['shaders']
        if (shader['hardware']['core'] != core or shader['shader']['type'].lower() != stage
                or shader['shader']['api'] != 'OpenGL ES'):
            raise ValueError('Mali report target, stage or API mismatch')
        metrics = []
        for variant in shader['variants']:
            perf = variant['performance']
            longest = perf['longest_path_cycles']
            names = perf['pipelines']
            cycles = dict(zip(names, map(number, longest['cycle_count'])))
            if not cycles or len(cycles) != len(names) or len(names) != len(longest['cycle_count']):
                raise ValueError('Invalid Mali pipeline cycle data')
            props = {p['name']: p['value'] for p in variant['properties']}
            spilling = props['has_stack_spilling']
            if type(spilling) is not bool:
                raise ValueError('Invalid Mali spilling flag')
            metrics.append(dict(maliVariant=variant['name'], longestPathCycles=cycles,
                                maxLongestPathCycles=max(cycles.values()),
                                bottlenecks=longest['bound_pipelines'],
                                workRegisters=number(props['work_registers_used']), spilling=spilling))
        if not metrics:
            raise ValueError('Empty Mali variant report')
        return metrics
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError('Malformed Mali report') from exc


def summarize(report, cores, top_k, cycle_budget, register_budget, collect_only):
    rows = report['stageResults']
    failed = [r for r in rows if r['status'] != 'ok']
    groups = []
    violations = {'warning': 0, 'high_risk': 0}
    for core in cores:
        for stage in ('vertex', 'fragment'):
            group = [r for r in rows if r['gpu'] == core and r['stage'] == stage]
            samples = []
            for row in group:
                if row['status'] != 'ok':
                    continue
                for metric in row['metrics']:
                    reasons = []
                    high = metric['spilling']
                    if high:
                        reasons.append('stack_spilling')
                    for key, limit in [('maxLongestPathCycles', cycle_budget), ('workRegisters', register_budget)]:
                        if limit is not None and metric[key] > limit:
                            reasons.append(key)
                            high |= metric[key] > 1.5 * limit
                    risk = 'high_risk' if high else 'warning' if reasons else None
                    if risk and not collect_only:
                        violations[risk] += 1
                    identity = {k: row[k] for k in ('passName', 'variantIndex', 'globalKeywords', 'localKeywords',
                                                   'removedExplicitUnityUboBindings')}
                    samples.append(dict(**identity, **metric, risk=None if collect_only else risk,
                                        budgetViolations=[] if collect_only else reasons))
            samples.sort(key=lambda m: -m['maxLongestPathCycles'])
            groups.append(dict(gpu=core, stage=stage, requested=len(group),
                               succeeded=sum(r['status'] == 'ok' for r in group), top=samples[:top_k]))
    reasons = {}
    for row in failed:
        msg = row.get('diagnostics', 'Unknown failure').splitlines()
        reason = (msg[0] if msg else 'Unknown failure')[:300]
        reasons[reason] = reasons.get(reason, 0) + 1
    result = {k: v for k, v in report.items() if k != 'stageResults'}
    coverage = 'unknown' if not rows else 'incomplete' if failed else 'complete_for_discovered_variants'
    if collect_only:
        rating = 'unrated'
    elif violations['high_risk']:
        rating = 'high_risk'
    elif violations['warning']:
        rating = 'warning'
    elif coverage != 'complete_for_discovered_variants':
        rating = 'insufficient_data'
    else:
        rating = 'no_observed_violation' if cycle_budget is not None or register_budget is not None else 'no_budget'
    return dict(**result, schemaVersion=1, source='standalone_gles3_malioc', coverage=coverage,
                requested=len(rows) if rows else None, succeeded=len(rows)-len(failed), failed=len(failed),
                groups=groups, failureReasons=reasons, rating=rating, violationCounts=violations,
                budgets=dict(maxLongestPathCycles=cycle_budget, maxWorkRegisters=register_budget))


def analyze(shader, cores, timeout):
    revision = hashlib.sha256(shader.read_bytes()).hexdigest()
    compiled = invoke([TOOLS / 'shader_compiler.exe', shader], timeout)
    if compiled.returncode:
        raise ValueError(f'Shader compilation failed ({compiled.returncode}): {compiled.stderr.strip()}')
    variants = list(parse_report(compiled.stdout))
    results = []
    with tempfile.TemporaryDirectory(prefix='mali-shader-') as temp:
        for index, (name, global_keys, local_keys, stages) in enumerate(variants):
            for stage, code in stages.items():
                source = Path(temp) / ('shader.vert' if stage == 'vertex' else 'shader.frag')
                # ES 300 does not allow explicit UBO binding. Keep std140 and
                # remove only Unity's generated binding metadata for MaliOC.
                if code.splitlines()[0].strip() == '#version 300 es':
                    code, adjustments = re.subn(
                        r'^#define UNITY_BINDING\(x\) layout\(binding = x, std140\)[ \t]*$',
                        '#define UNITY_BINDING(x) layout(std140)', code, flags=re.M)
                else:
                    adjustments = 0
                source.write_text(code, encoding='utf-8')
                for core in cores:
                    row = dict(passName=name, variantIndex=index, globalKeywords=global_keys,
                               localKeywords=local_keys, stage=stage, gpu=core,
                               removedExplicitUnityUboBindings=bool(adjustments))
                    try:
                        proc = invoke([TOOLS / 'malioc.exe', '--opengles', '--format', 'json', '-c', core, source], timeout)
                        if proc.returncode:
                            row.update(status='failed', exitCode=proc.returncode, diagnostics=(proc.stderr + proc.stdout).strip())
                        else:
                            row['report'] = json.loads(proc.stdout)
                            row.update(status='ok', metrics=mali_metrics(row['report'], core, stage))
                    except subprocess.TimeoutExpired:
                        row.update(status='failed', diagnostics=f'MaliOC timed out after {timeout}s')
                    except (OSError, ValueError) as exc:
                        row.update(status='failed', diagnostics=str(exc))
                    results.append(row)
    failures = sum(r['status'] != 'ok' for r in results)
    status = 'ok' if not failures else 'failed' if failures == len(results) else 'partial'
    return dict(status=status, shaderPath=str(shader), revision=revision, variantCount=len(variants), stageResults=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('shader', type=Path)
    parser.add_argument('--gpu', required=True, action='append', help='Mali core; repeat for multiple GPUs')
    parser.add_argument('--timeout', type=int, default=180, help='Per-process timeout, in seconds')
    parser.add_argument('--top-k', type=int, default=5, help='Top entries per GPU and stage')
    parser.add_argument('--raw-output', type=Path, help='Optional new file for per-stage reports')
    parser.add_argument('--max-longest-path-cycles', type=float)
    parser.add_argument('--max-work-registers', type=int)
    parser.add_argument('--collect-only', action='store_true')
    args = parser.parse_args()
    if args.timeout <= 0 or args.top_k <= 0:
        parser.error('--timeout and --top-k must be positive')
    for limit in (args.max_longest_path_cycles, args.max_work_registers):
        if limit is not None and (not math.isfinite(limit) or limit < 0):
            parser.error('budgets must be finite and nonnegative')
    cores = list(dict.fromkeys(args.gpu))
    try:
        report = analyze(args.shader.resolve(), cores, args.timeout)
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        report = dict(status='failed', shaderPath=str(args.shader), diagnostics=str(exc), stageResults=[])
    summary = summarize(report, cores, args.top_k, args.max_longest_path_cycles,
                        args.max_work_registers, args.collect_only)
    if args.raw_output:
        try:
            with args.raw_output.open('x', encoding='utf-8') as file:
                json.dump(report, file, indent=2)
            summary['rawReportPath'] = str(args.raw_output.resolve())
        except OSError as exc:
            summary['archiveError'] = str(exc)
    print(json.dumps(summary, indent=2))
    return 0 if report['status'] == 'ok' and 'archiveError' not in summary else 1


if __name__ == '__main__':
    sys.exit(main())
