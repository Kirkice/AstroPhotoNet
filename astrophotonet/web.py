"""Loopback-only dashboard for the existing train-png command."""
import argparse
import json
import math
import mimetypes
import os
import pickle
import re
import shutil
import struct
import subprocess
import sys
import threading
import time
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlsplit
from uuid import uuid4

import cv2
import torch

from .images import read_cv
from .layers import analyze, png_bytes
from .fusion import fuse_image
from .masks import EXPERTS, MASK_VERSION
from .model import EXPERT, PNG_PREPROCESSING
from . import web_render
from .png_data import SEESTAR_NAME, png_field
from .train_config import (V6_DEFAULTS, _PNG_OPTIONS, _V5_DEFAULTS, png_band, resolve_training_args,
                           validate_png_task, validate_v5_options, validate_v6_options)
from .training import get_device
from .v6.controls import BRANCHES

STATIC = Path(__file__).with_name('static')
_DEFAULT_ROOT = Path(__file__).resolve().parents[1] / 'res' / 'denoise'
_SIBLINGS = ('m8_t1p1', 'rosette_p1', 'lbn777', 'ngc7000')
NAME = re.compile(r'[\w][\w.-]{0,79}')
DECODE = threading.Semaphore(2)
LAYER_LOCK = threading.Lock()
UPLOAD_LIMIT = 128 * 1024 * 1024


def image_info(path):
    with path.open('rb') as stream:
        header = stream.read(26)
    if len(header) != 26 or header[:8] != b'\x89PNG\r\n\x1a\n':
        raise ValueError('无效的 PNG')
    return struct.unpack('>IIBB', header[16:26])


def _pair_folder(root, key):
    # Only the project catalog has flat sibling pairs. Never grant access
    # to the entire parent directory, even through a linked folder or file.
    sibling = root == _DEFAULT_ROOT and (key in _SIBLINGS or SEESTAR_NAME.fullmatch(key))
    folder = (root.parent if sibling else root) / key
    boundary = folder if sibling else root
    for name in ('light.png', 'truth.png'):
        path = (folder / name).resolve()
        if not path.is_relative_to(boundary) or not path.is_file():
            raise ValueError('无效路径')
    return folder


def discover(root):
    pairs = {}
    keys = {source.parent.relative_to(root).as_posix() for source in root.rglob('light.png')}
    if root == _DEFAULT_ROOT:
        keys.update(_SIBLINGS)
        keys.update(p.name for p in root.parent.iterdir() if SEESTAR_NAME.fullmatch(p.name))
    for key in sorted(keys):
        try:
            folder = _pair_folder(root, key)
            w, h, depth, color = image_info(folder / 'light.png')
            tw, th, bits, tc = image_info(folder / 'truth.png')
        except (ValueError, OSError):
            continue
        issue = ''
        if (w, h) != (tw, th):
            issue = '尺寸不匹配'
        elif color != 2 or tc != 2 or depth not in (8, 16) or bits not in (8, 16):
            issue = '需要 RGB 图像'
        pairs[key] = dict(id=key, field=png_field(folder), mode=png_band(folder),
                          width=w, height=h, depth=depth, issue=issue)
    return pairs


@lru_cache(maxsize=64)
def thumbnail(path, mtime):
    with DECODE:
        image = read_cv(path, cv2.IMREAD_REDUCED_COLOR_8)
        if image is None:
            raise ValueError('图片读取失败')
        ok, buf = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            raise ValueError('图片编码失败')
        return buf.tobytes()


@lru_cache(maxsize=6)
def _render_preview(path, mtime):
    with DECODE:
        image = read_cv(path, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if image is None:
            raise ValueError('图片读取失败')
        h, w = image.shape[:2]
        if max(w, h) > 1600:
            scale = 1600 / max(w, h)
            image = cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))),
                               interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode('.png', image)
        if not ok:
            raise ValueError('图片编码失败')
        return buf.tobytes()


@lru_cache(maxsize=3)
def layer_preview(path, mtime):
    stats, images = analyze(path, max_side=1200)
    return stats, {name: png_bytes(image, 8) for name, image in images.items()}


@lru_cache(maxsize=128)
def expert_task(path, mtime):
    # CLI runs have no dashboard metadata. Inspect the checkpoint without
    # materializing model and optimizer tensors on the host or GPU.
    try:
        data = torch.load(path, map_location='meta', weights_only=True)
    except (OSError, EOFError, RuntimeError, pickle.UnpicklingError):
        return None
    if (isinstance(data, dict) and data.get('architecture') == EXPERT
            and data.get('preprocessing') == PNG_PREPROCESSING and data.get('mask_version') == MASK_VERSION
            and data.get('task') in EXPERTS):
        return data['task']
    return None


def history(path):
    if not path.is_file():
        return []
    with path.open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.endswith('\n')]


def log_tail(path):
    if not path.is_file():
        return []
    with path.open('rb') as stream:
        stream.seek(max(0, path.stat().st_size - 16384))
        return stream.read().decode('utf-8', errors='replace').splitlines()[-60:]


class Dashboard:
    def __init__(self, config, root, runs):
        args = resolve_training_args(argparse.Namespace(config=config, png=True))
        self.root = root.resolve(strict=True)
        self.runs = runs.resolve()
        self.directory = self.runs / '.web'
        self.directory.mkdir(parents=True, exist_ok=True)
        self.options = {k: getattr(args, k) for k in _PNG_OPTIONS}
        self.pairs = discover(self.root)
        self.roles = {}
        self.suggested_name = None
        if args.task in ('v5', 'v6'):
            # Checkpoints compare ordered splits. Match the TOML order even when
            # the gallery is sorted differently, so CLI and web resumes agree.
            ids = {_pair_folder(self.root, key).resolve(): key for key in self.pairs}
            for role, paths in (('train', args.train), ('val', args.val)):
                for path in paths:
                    if path not in ids or self.pairs[ids[path]]['issue']:
                        raise ValueError(f'配置中的 {args.task.upper()} 图像对不可用：{path}')
                    if ids[path] in self.roles:
                        raise ValueError(f'重复的 {args.task.upper()} 图像对：{path}')
                    self.roles[ids[path]] = role
            for key in self.pairs:
                self.roles.setdefault(key, 'off')
            self.options.update(stage=args.stage, accumulate=args.accumulate,
                                init_from=str(args.init_from) if args.init_from else None)
            if args.task == 'v5':
                self.options['style_pairs'] = [ids[path] for path in args.style_pairs]
            else:
                self.options.update({key: getattr(args, key) for key in V6_DEFAULTS})
                self.options.update(grades={ids[Path(path)]: grade for path, grade in args.grades.items()},
                                    disable=args.disable)
            self.suggested_name = args.run.name
        else:
            for key in self.pairs:
                folder = _pair_folder(self.root, key)
                self.roles[key] = 'train' if folder in args.train else 'val' if folder in args.val else 'off'
        self.devices = ['auto', 'cpu']
        if torch.backends.mps.is_available():
            self.devices.append('mps')
        if torch.cuda.is_available():
            self.devices.append('cuda')
        self.lock = threading.Lock()
        self.renders = web_render.RenderQueue(self.directory, self.lock)
        self.fusing = False
        self.fusion_id = None
        self.process = None
        self.active = None

    def _meta(self, name):
        return self.directory / f'{name}.json'

    def _save(self, item):
        path = self._meta(item['name'])
        tmp = path.with_suffix('.tmp')
        tmp.write_text(json.dumps(item), encoding='utf-8')
        tmp.replace(path)

    def _watch(self, process):
        process.wait()
        with self.lock:
            if self.process is process:
                self._update()

    def shutdown(self):
        self.renders.stop(shutdown=True)
        with self.lock:
            process = self.process
            if process is not None and process.poll() is None:
                self.active['status'] = 'stopping'
                process.terminate()
        if process is not None:
            self._watch(process)

    def _update(self):
        if self.process is None or self.process.poll() is None:
            return
        item = self.active
        if item['status'] == 'stopping':
            item['status'] = 'stopped'
        else:
            item['status'] = 'failed' if self.process.returncode else 'done'
        item['ended'] = time.time()
        self._save(item)
        self.process = self.active = None

    def _run(self, name):
        if not isinstance(name, str) or not NAME.fullmatch(name) or (self.runs / name).is_symlink():
            raise ValueError('实验名仅支持中英文、数字、点、下划线和短横线，最多 80 个字符')
        return self.runs / name

    def _read(self, name):
        self._run(name)
        data = json.loads(self._meta(name).read_text(encoding='utf-8'))
        data['options'].setdefault('task', 'full')
        if data['options']['task'] == 'v6':
            for key in ('sky_bias_weight', 'ring_weight', 'continuity_weight', 'wavelet_guard',
                        'clipping_weight', 'continuity_max_scale', 'balance_ratio', 'slope_preserve', 'nebula_weight'):
                data['options'].setdefault(key, V6_DEFAULTS[key])
        for key in ('low_freq_weight', 'wavelet_weight', 'tone_weight'):
            data['options'].setdefault(key, _PNG_OPTIONS[key][0])
        if data['status'] in ('running', 'stopping') and data != self.active:
            data['status'] = 'interrupted'
        return data

    def _best_checkpoints(self, filename='best.pt'):
        for path in sorted(self.runs.glob(f'*/{filename}')):
            if (NAME.fullmatch(path.parent.name) and not path.parent.is_symlink()
                    and not path.is_symlink() and path.is_file()):
                yield path

    def _initializers(self):
        # Only the local TOML can authorize a checkpoint outside this runs directory.
        paths = {str(path): True for path in self._best_checkpoints()}
        paths.update({str(path): True for path in self._best_checkpoints('best_ema.pt')})
        if configured := self.options.get('init_from'):
            paths[configured] = Path(configured).is_file()
        return paths

    def catalog(self):
        name = self.suggested_name
        if name and ((self.runs / name).exists() or self._meta(name).exists()):
            name = None
        return dict(root=str(self.root), runs=str(self.runs), pairs=list(self.pairs.values()), roles=self.roles,
                    options=self.options, devices=self.devices, device=str(get_device('auto')),
                    suggested_name=name, checkpoints=self._initializers(),
                    v6_defaults=V6_DEFAULTS, branches=BRANCHES,
                    style_candidates=[key for key in self.pairs if SEESTAR_NAME.fullmatch(key)])

    def state(self, name):
        with self.lock:
            self._update()
            items = sorted((self._read(p.stem) for p in self.directory.glob('*.json')), key=lambda r: -r['started'])
            names = [item['name'] for item in items]
            selected = name or (names[0] if names else None)
            result = dict(names=names, active=self.active and self.active['name'], job=None)
            if selected:
                job = self._read(selected)
                folder = self._run(selected)
                result.update(job=job, records=history(folder / 'metrics.jsonl'),
                              logs=log_tail(self.directory / f'{selected}.log'), resume=(folder / 'last.pt').is_file())
            return result

    def start(self, data):
        with self.lock:
            self._update()
            if self.active:
                raise ValueError('已有训练任务运行中')
            if self.fusing:
                raise ValueError('正在融合图像，请等待完成')
            if self.renders.process:
                raise ValueError('正在渲染图像，请等待完成')
            name = data.get('name')
            folder = self._run(name)
            resume = data.get('resume') is True
            options, roles = data.get('options'), data.get('roles')
            if not isinstance(options, dict) or not isinstance(roles, dict):
                raise ValueError('训练配置不完整')
            task = options.get('task')
            keys = _PNG_OPTIONS.keys()
            if task == 'v5':
                keys = keys | _V5_DEFAULTS.keys()
            elif task == 'v6':
                keys = keys | V6_DEFAULTS.keys() | {'stage', 'accumulate', 'init_from', 'grades', 'disable'}
            if options.keys() != keys:
                raise ValueError('训练配置不完整')
            if resume:
                old = self._read(name)
                if not (folder / 'last.pt').is_file():
                    raise ValueError('没有可续训的 last.pt')
                if (roles != old['roles'] or options.keys() != old['options'].keys()
                        or any(options[k] != old['options'][k] for k in options if k != 'epochs')):
                    raise ValueError('续训只可修改追加轮数')
                roles = old['roles']
            elif folder.exists() or self._meta(name).exists():
                raise ValueError('实验名已使用，请更名或选择续训')
            elif task in ('v5', 'v6'):
                # A JSON client can reorder object keys, notably numeric pair IDs.
                if not roles.keys() <= self.roles.keys():
                    raise ValueError('训练或验证数据不在目录中')
                roles = {key: roles[key] for key in self.roles if key in roles}
            if options['device'] not in self.devices:
                raise ValueError('设备不可用')
            for k, (default, _) in _PNG_OPTIONS.items():
                v = options[k]
                if isinstance(default, int) and (type(v) is not int or v < (0 if k in {'seed','patience'} else 1)):
                    raise ValueError(f'{k} 需要有效整数')
                if isinstance(default, float) and (type(v) not in (int, float) or not math.isfinite(v) or v < 0):
                    raise ValueError(f'{k} 需要非负数')
            if options['lr'] == 0 or options['patch'] % 8:
                raise ValueError('学习率必须为正，裁块边长必须为 8 的倍数')
            groups = {'train': [], 'val': []}
            fields = {}
            selected = {}
            for key, role in roles.items():
                if role == 'off':
                    continue
                pair = self.pairs.get(key)
                if not pair or not isinstance(role, str) or role not in groups or pair['issue']:
                    raise ValueError(f'不可用的数据：{key}')
                if min(pair['height'], pair['width']) < options['patch']:
                    raise ValueError(f'{key} 小于裁块尺寸')
                if fields.setdefault(pair['field'], role) != role:
                    raise ValueError('同一天区不能同时用于训练和验证')
                selected[key] = str(_pair_folder(self.root, key))
                groups[role].append(selected[key])
            if not all(groups.values()):
                raise ValueError('请至少选择一个训练天体和一个验证天体')
            validate_png_task(options['task'], groups['train'] + groups['val'])
            cmd = [sys.executable, '-u', '-m', 'astrophotonet', 'train-png', '--run', str(folder)]
            for group, paths in groups.items():
                cmd.extend(['--' + group, *paths])
            for k in _PNG_OPTIONS:
                cmd.extend(['--' + k.replace('_', '-'), str(options[k])])
            if task == 'v5':
                validate_v5_options(options)
                styles = options['style_pairs']
                if not isinstance(styles, list) or any(not isinstance(k, str) or k not in selected for k in styles):
                    raise ValueError('伪标签必须来自已选择的训练或验证数据')
                cmd.extend(['--style-pairs', *(selected[key] for key in styles)])
            elif task == 'v6':
                validate_v6_options(options)
                grades, disabled = options['grades'], options['disable']
                if (not isinstance(grades, dict) or grades.keys() != selected.keys()
                        or any(g not in ('A', 'B', 'C') for g in grades.values())):
                    raise ValueError('每个已选择的训练或验证数据必须指定 A、B 或 C 级')
                if not isinstance(disabled, list) or any(branch not in BRANCHES for branch in disabled):
                    raise ValueError('无效的 V6 禁用分支')
                if options['stage'] == 'adapter' and set(disabled) == set(BRANCHES):
                    raise ValueError('adapter 阶段至少需要一个启用的分支')
                for key in V6_DEFAULTS:
                    cmd.extend(['--' + key.replace('_', '-'), str(options[key])])
                for grade in ('B', 'C'):
                    cmd.append('--grade-' + grade.lower())
                    cmd.extend(path for key, path in selected.items() if grades[key] == grade)
                cmd.extend(['--disable', *disabled])
            if task in ('v5', 'v6'):
                cmd.extend(['--stage', options['stage'], '--accumulate', str(options['accumulate'])])
                init = options['init_from']
                if not resume and (task == 'v6' or init is not None):
                    if not isinstance(init, str) or not self._initializers().get(init):
                        raise ValueError('初始化权重不存在或不在允许的范围内')
                    cmd.extend(['--init-from', init])
            if resume:
                cmd.extend(['--resume', str(folder / 'last.pt')])
            item = dict(name=name, roles=roles, options=options, started=time.time(), status='running',
                        start_epoch=len(history(folder / 'metrics.jsonl')), device=str(get_device(options['device'])))
            with (self.directory / f'{name}.log').open('a', encoding='utf-8') as log:
                print(f"[{time.strftime('%H:%M:%S')}] {'Resume' if resume else 'Start'} · {name}", file=log, flush=True)
                self.process = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                                env=dict(os.environ, ASTROPHOTONET_PROGRESS='1'))
            self.active = item
            self._save(item)
            threading.Thread(target=self._watch, args=(self.process,), daemon=True).start()
            return dict(name=name)

    def stop(self, name):
        with self.lock:
            self._update()
            if not self.active or self.active['name'] != name:
                raise ValueError('该任务未在训练')
            self.active['status'] = 'stopping'
            self._save(self.active)
            self.process.terminate()
            return dict(name=name)

    def experts(self):
        available = {task: [] for task in EXPERTS}
        for path in self._best_checkpoints():
            task = expert_task(path, path.stat().st_mtime_ns)
            if task:
                available[task].append(path.parent.name)
        return available

    def fuse(self, data):
        pair, names, strengths = data.get('pair'), data.get('models'), data.get('strengths')
        if not isinstance(pair, str) or not isinstance(names, dict) or not isinstance(strengths, dict):
            raise ValueError('融合配置不完整')
        path = self._pair_path(dict(pair=pair, kind='light'))
        if self.pairs[pair]['issue']:
            raise ValueError('请选择有效的 RGB 或 SHO 图像对')
        if strengths.keys() != set(EXPERTS):
            raise ValueError('请指定三个专家强度')
        available = self.experts()
        models = {}
        for task, name in names.items():
            if name not in available.get(task, ()):
                raise ValueError('专家权重不存在或任务不匹配')
            models[task] = self._run(name) / 'best.pt'
        with self.lock:
            self._update()
            if self.active or self.fusing or self.renders.process:
                raise ValueError('设备正在训练、渲染或融合，请稍后再试')
            self.fusing = True
        key = uuid4().hex
        tmp = self.directory / f'{key}.png'
        try:
            fuse_image(path, tmp, models, strengths, get_device('auto'))
            with self.lock:
                tmp.replace(self.directory / 'fusion.png')
                self.fusion_id = key
        finally:
            with self.lock:
                self.fusing = False
            tmp.unlink(missing_ok=True)
        url = f'/api/fusion?id={key}'
        return dict(source='/api/image?' + urlencode(dict(pair=pair, kind='light')),
                    result=url, download=url + '&download=1')

    def fusion_image(self, query):
        with self.lock:
            if not self.fusion_id or query.get('id') != self.fusion_id:
                raise ValueError('融合预览已过期，请重新生成')
            path = self.directory / 'fusion.png'
            if query.get('download') == '1':
                return path.read_bytes(), 'image/png'
            return thumbnail(path, self.fusion_id), 'image/jpeg'

    def _render_checkpoints(self):
        for path in web_render.BUILTINS:
            if path.is_file() and not path.is_symlink():
                yield path
        for filename in ('best_ema.pt', 'best.pt', 'last.pt'):
            yield from self._best_checkpoints(filename)

    def render_options(self):
        return web_render.render_options(web_render.models(self._render_checkpoints()))

    def upload(self, stream, size):
        if not 0 < size <= UPLOAD_LIMIT:
            raise ValueError('PNG 文件大小须在 128 MiB 以内')
        key = 'upload-' + uuid4().hex
        folder = self.directory / 'uploads'
        folder.mkdir(exist_ok=True)
        tmp = folder / f'{key}.tmp'
        with DECODE:
            try:
                with tmp.open('xb+') as output:
                    while size:
                        chunk = stream.read(min(size, 1024 * 1024))
                        if not chunk:
                            raise ValueError('上传不完整')
                        output.write(chunk)
                        size -= len(chunk)
                    if output.tell() < 45:
                        raise ValueError('无效的 PNG')
                    output.seek(8)
                    if output.read(8) != b'\x00\x00\x00\rIHDR':
                        raise ValueError('无效的 PNG')
                    output.seek(-12, os.SEEK_END)
                    if output.read() != b'\x00\x00\x00\x00IEND\xaeB`\x82':
                        raise ValueError('PNG 文件不完整')
                w, h, depth, color = image_info(tmp)
                if not w or not h or w * h > 40_000_000 or color != 2 or depth not in (8, 16):
                    raise ValueError('请上传不超过 4000 万像素的 8/16 位 RGB PNG')
                try:
                    image = read_cv(tmp)
                except cv2.error as exc:
                    raise ValueError('无效的 PNG') from exc
                if image is None or image.shape != (h, w, 3):
                    raise ValueError('无效的 RGB PNG')
                tmp.replace(tmp.with_suffix('.png'))
            finally:
                tmp.unlink(missing_ok=True)
        return dict(id=key, width=w, height=h, depth=depth)

    def _render_source(self, key, kind='source'):
        if not isinstance(key, str) or kind not in ('source', 'truth'):
            raise ValueError('无效图片')
        if key in self.pairs:
            return self._pair_path(dict(pair=key, kind='light' if kind == 'source' else 'truth'))
        if kind == 'source' and re.fullmatch('upload-[a-f0-9]{32}', key):
            path = self.directory / 'uploads' / f'{key}.png'
            if path.resolve().is_relative_to(path.parent) and path.is_file():
                return path
        raise ValueError('图片不存在')

    def render(self, data):
        source = self._render_source(data.get('source'))
        with self.lock:
            self._update()
            if self.active or self.fusing or self.renders.process:
                raise ValueError('设备正在训练、渲染或融合，请稍后再试')
            available = web_render.models(self._render_checkpoints()) if data.get('model') else {}
            width, height, _, _ = image_info(source)
            return self.renders.start(data, source, self.devices, available, width, height)

    def render_image(self, q):
        kind = q.get('kind', 'source')
        if 'id' in q:
            source, path = self.renders.output(q['id'], kind)
            if path is None:
                path = self._render_source(source)
        else:
            path = self._render_source(q.get('source'), kind)
        if q.get('download') == '1':
            return path, 'image/png'
        return _render_preview(path, path.stat().st_mtime_ns), 'image/png'

    def _pair_path(self, q):
        if q.get('pair') not in self.pairs or q.get('kind') not in ('light', 'truth'):
            raise ValueError('无效图片')
        return _pair_folder(self.root, q['pair']) / (q['kind'] + '.png')

    def layers(self, q):
        path = self._pair_path(q)
        # Serialize cache misses: the nine panels can arrive concurrently.
        with LAYER_LOCK:
            stats, images = layer_preview(path, path.stat().st_mtime_ns)
        if 'layer' in q:
            if q['layer'] not in images:
                raise ValueError('无效图层')
            return images[q['layer']], 'image/png'
        query = urlencode({'pair': q['pair'], 'kind': q['kind']})
        urls = {name: f'/api/layers?{query}&layer={name}' for name in images}
        return dict(stats, images=urls), 'application/json'

    def image(self, q):
        kind = q.get('kind')
        if 'pair' in q:
            path = self._pair_path(q)
            return thumbnail(path, path.stat().st_mtime_ns), 'image/jpeg'
        folder = self._run(q.get('name'))
        if kind not in ('light', 'truth', 'prediction', 'residual'):
            raise ValueError('无效预览')
        path = folder / 'previews' / f"{int(q['epoch']):04d}" / (kind + '.png')
        if not path.resolve().is_relative_to(folder):
            raise ValueError('无效路径')
        return path.read_bytes(), 'image/png'


class Handler(BaseHTTPRequestHandler):
    def _send(self, status, data, mime='application/json', *, download=None):
        if isinstance(data, Path):
            size = data.stat().st_size
        else:
            body = data if isinstance(data, bytes) else json.dumps(data).encode()
            size = len(body)
        self.send_response(status)
        self.send_header('Content-Type', mime)
        if download:
            self.send_header('Content-Disposition', f'attachment; filename="{download}.png"')
        self.send_header('Content-Length', str(size))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Content-Security-Policy', "default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'")
        self.end_headers()
        if isinstance(data, Path):
            with data.open('rb') as stream:
                shutil.copyfileobj(stream, self.wfile)
        else:
            self.wfile.write(body)

    def _route(self):
        host = self.headers.get('Host')
        if host not in {f'{h}:{self.server.server_port}' for h in ('127.0.0.1','localhost')} or self.headers.get('Origin', f'http://{host}') != f'http://{host}':
            return self._send(403, {'error':'仅允许本机访问'})
        app = self.server.dashboard
        url = urlsplit(self.path)
        q = {k:v[0] for k,v in parse_qs(url.query).items()}
        if self.command == 'POST':
            size = int(self.headers.get('Content-Length', 0))
            if url.path == '/api/upload':
                if self.headers.get_content_type() not in ('image/png', 'application/octet-stream'):
                    raise ValueError('请上传 PNG')
                return self._send(200, app.upload(self.rfile, size))
            if self.headers.get_content_type() != 'application/json' or not 0 < size <= 65536:
                raise ValueError('无效请求')
            data = json.loads(self.rfile.read(size))
            if not isinstance(data, dict):
                raise ValueError('无效请求')
            if url.path == '/api/render':
                return self._send(200, app.render(data))
            if url.path == '/api/render-stop':
                return self._send(200, app.renders.stop(data.get('id')))
            if url.path == '/api/fuse':
                return self._send(200, app.fuse(data))
            if url.path == '/api/start':
                return self._send(200, app.start(data))
            if url.path == '/api/stop':
                return self._send(200, app.stop(data.get('name')))
        elif url.path == '/api/render-options':
            return self._send(200, app.render_options())
        elif url.path == '/api/render':
            return self._send(200, app.renders.state())
        elif url.path == '/api/render-image':
            name = q.get('kind', 'source') if q.get('download') == '1' else None
            return self._send(200, *app.render_image(q), download=name)
        elif url.path == '/api/experts':
            return self._send(200, app.experts())
        elif url.path == '/api/fusion':
            return self._send(200, *app.fusion_image(q), download='fusion' if q.get('download') == '1' else None)
        elif url.path == '/api/catalog':
            return self._send(200, app.catalog())
        elif url.path == '/api/state':
            return self._send(200, app.state(q.get('name')))
        elif url.path == '/api/layers':
            return self._send(200, *app.layers(q))
        elif url.path == '/api/image':
            return self._send(200, *app.image(q))
        elif url.path in ('/', '/app.js', '/style.css', '/studio.js', '/studio.css', '/logo.svg'):
            path = STATIC / (url.path[1:] or 'index.html')
            return self._send(200, path.read_bytes(), mimetypes.guess_type(path.name)[0] + '; charset=utf-8')
        self._send(404, {'error':'不存在'})

    def do_GET(self):
        try:
            self._route()
        except (BrokenPipeError, ConnectionResetError):
            return
        except (ValueError, OSError, KeyError) as exc:
            self._send(400, {'error':str(exc)})

    do_POST = do_GET

    def log_message(self, fmt, *args):
        if args and len(args) > 1 and str(args[1]) != '200':
            super().log_message(fmt, *args)


def serve(config, root, runs, port):
    app = Dashboard(config, root, runs)
    with ThreadingHTTPServer(('127.0.0.1', port), Handler) as server:
        server.dashboard = app
        print(f'http://127.0.0.1:{server.server_port}', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            app.shutdown()
