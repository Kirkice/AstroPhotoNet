"""Studio render requests and the single subprocess owned by the dashboard."""
import json
import os
import pickle
import subprocess
import sys
import threading
import time
from functools import lru_cache
from pathlib import Path
from uuid import uuid4

import torch

from . import v72
from .joint import JOINT, JOINT_VERSIONS
from .masks import MASK_VERSION
from .model import PNG_PREPROCESSING, check_tile
from .superres import ITERATIONS, SCALES
from .v6 import ARCHITECTURE, BASELINE, LEGACY, checkpoint_architecture
from .v6.controls import KNOBS, PRESETS
from .v7 import ARCHITECTURE as V7_ARCHITECTURE
from .v71 import ARCHITECTURE as V71_ARCHITECTURE

V4 = Path(__file__).resolve().parents[1] / 'models' / 'joint-asinh-v4-191.pt'
BUILTINS = (V4.with_name('v6-nebula-55-epoch8.pt'), V4)


@lru_cache(maxsize=256)
def _tasks(path, mtime):
    # CLI and Studio checkpoints have the same signature, even without web metadata.
    try:
        state = torch.load(path, map_location='meta', weights_only=True)
    except (OSError, EOFError, RuntimeError, pickle.UnpicklingError, ValueError, IndexError):
        return ()
    if (not isinstance(state, dict) or state.get('preprocessing') != PNG_PREPROCESSING
            or state.get('mask_version') != MASK_VERSION or not isinstance(state.get('weights'), dict)
            or not isinstance(state.get('settings'), dict)):
        return ()
    rgb = state['settings'].get('band_mode') == 'RGB'
    arch = checkpoint_architecture(state.get('architecture'))
    if state.get('task') == 'v6' and rgb and arch in (BASELINE, LEGACY, ARCHITECTURE):
        return ('v6', 'v7.1', 'v7') if arch == ARCHITECTURE else ('v6',)
    if (rgb and (state.get('task'), arch) in (('v7', V7_ARCHITECTURE), ('v7.1', V71_ARCHITECTURE))
            and checkpoint_architecture(state.get('backbone_architecture')) == ARCHITECTURE
            and isinstance(state.get('isp'), dict)):
        return (state['task'],)
    if state.get('task') == 'joint' and arch in JOINT_VERSIONS:
        return ('v6', 'joint') if rgb and arch == JOINT else ('joint',)
    return ()


def models(paths):
    result = {}
    for path in paths:
        tasks = _tasks(path, path.stat().st_mtime_ns)
        if 'v7.1' in tasks:
            tasks += ('v7.2',)
        for task in tasks:
            name = f'{path.parent.name}/{path.name}'
            key = f'{task}:{"builtin" if path in BUILTINS else "run"}:{name}'
            if task == 'v7.2':
                mode = 'V7.2 内置 ISP'
            elif task in ('v7', 'v7.1'):
                mode = 'V7.1 场景自适应' if task == 'v7.1' else 'V7 暖调星云'
            else:
                mode = 'V4 → V6' if task == 'v6' and 'joint' in tasks else task.upper()
            result[key] = (dict(id=key, label=f'{mode} · {name}', task=task), path)
    return result


def render_options(available):
    return dict(models=[info for info, path in available.values()], scales=SCALES, qualities=list(ITERATIONS),
                siril_profiles=v72.PROFILES, presets={name: values._asdict() for name, values in PRESETS.items()})


def _options(data, devices):
    tile, halo = data.get('tile', 512), data.get('halo', 96)
    if type(tile) is not int or type(halo) is not int or tile > 2048:
        raise ValueError('分块参数必须为整数，分块边长不超过 2048')
    check_tile(tile, halo)
    device = data.get('device', 'auto')
    if device not in devices:
        raise ValueError('设备不可用')
    scale, quality = data.get('scale', 1), data.get('quality', 'pro')
    if (type(scale) not in (int, float) or scale not in SCALES
            or not isinstance(quality, str) or quality not in ITERATIONS):
        raise ValueError('无效的超分倍数或质量')
    preset, controls = data.get('preset', 'natural'), data.get('controls', {})
    if (not isinstance(preset, str) or preset not in PRESETS or not isinstance(controls, dict)
            or any(k not in KNOBS or type(v) not in (float, int) or not 0 <= v <= 1 for k, v in controls.items())):
        raise ValueError('预设或调节参数无效')
    return dict(tile=tile, halo=halo, device=device, scale=scale, quality=quality, preset=preset, controls=controls)


class RenderQueue:
    """Start under the dashboard lock so training and fusion can't take the device."""
    def __init__(self, directory, lock):
        self.directory = directory / 'renders'
        self.lock = lock
        self.jobs = {}
        self.latest = None
        self.process = None

    def start(self, data, source, devices, available, width, height):
        options = _options(data, devices)
        model = data.get('model')
        if model == '':
            if options['scale'] == 1:
                raise ValueError('仅超分时请选择大于 1 的倍数')
            task, checkpoint = 'sr', None
        elif isinstance(model, str) and model in available:
            info, path = available[model]
            task, checkpoint = info['task'], str(path)
        else:
            raise ValueError('模型不可用')
        if task == 'v7.2':
            profile = data.get('siril_profile', 'balanced')
            if profile not in v72.PROFILES:
                raise ValueError('无效的 ISP 处理方案')
            options['siril_profile'] = profile
        elif 'siril_profile' in data:
            raise ValueError('仅 V7.2 可选择 ISP 处理方案')
        key = uuid4().hex
        folder = self.directory / key
        folder.mkdir(parents=True)
        request = dict(options, task=task, source=str(source), checkpoint=checkpoint)
        (folder / 'request.json').write_text(json.dumps(request), encoding='utf-8')
        cmd = [sys.executable, '-u', '-m', 'astrophotonet.render_job', str(folder)]
        with (folder / 'stderr.log').open('wb') as log:
            self.process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=log, start_new_session=True,
                                            env=dict(os.environ, PYTHONIOENCODING='utf-8'))
        self.latest = self.jobs[key] = dict(id=key, status='running', stage='load', done=0, total=1,
                                            message='正在加载', source=data['source'], model=model,
                                            width=width, height=height, scale=options['scale'],
                                            started=time.time(), outputs=[], options=options)
        self.thread = threading.Thread(target=self._watch, args=(self.process, self.latest, folder), daemon=True)
        self.thread.start()
        return self.latest.copy()

    def _watch(self, process, job, folder):
        with process.stdout as stream:
            for line in stream:
                try:
                    event = json.loads(line)
                except ValueError:
                    continue  # Library diagnostics are not worker events.
                if not isinstance(event, dict) or not {'stage', 'done', 'total', 'message'} <= event.keys():
                    continue
                with self.lock:
                    for key in ('stage', 'done', 'total', 'message'):
                        job[key] = event[key]
                    if (event['stage'] == 'sr' and job['model'] and not job['outputs']
                            and (folder / 'restored.png').is_file()):
                        job['outputs'] = ['restored']
        code = process.wait()
        with self.lock:
            if job['status'] == 'stopped':
                job['message'] = '渲染已停止'
            else:
                expected = (['restored'] if job['model'] else []) + (['upscale'] if job['scale'] > 1 else [])
                if code == 0 and job['stage'] == 'done' and all((folder / f'{k}.png').is_file() for k in expected):
                    job.update(status='done', outputs=expected)
                else:
                    if job['stage'] != 'error':
                        job.update(stage='error', message=f'渲染进程异常退出或输出不完整（{code}）')
                    job['status'] = 'error'
            job['ended'] = time.time()
            self.process = None

    def stop(self, key=None, *, shutdown=False):
        with self.lock:
            job = self.latest
            if not self.process or (not shutdown and key != job['id']):
                if shutdown:
                    return
                raise ValueError('该渲染任务未在运行')
            thread = self.thread
            if self.process.poll() is None:
                self.process.terminate()
                job['status'] = 'stopped'
        thread.join()
        return job.copy()

    def state(self):
        with self.lock:
            return self.latest and self.latest.copy()

    def output(self, key, kind):
        with self.lock:
            job = self.jobs.get(key)
            if not job:
                raise ValueError('渲染任务不存在')
            if kind == 'source':
                return job['source'], None
            if kind not in job['outputs']:
                raise ValueError('输出尚不可用')
            folder = self.directory / key
            path = folder / f'{kind}.png'
            if not path.resolve().is_relative_to(folder):
                raise ValueError('无效路径')
            return None, path
