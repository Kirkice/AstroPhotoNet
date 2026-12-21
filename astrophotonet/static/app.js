'use strict';
const $ = (id) => document.getElementById(id);
const labels = {
  epochs: '训练轮数',
  steps: '每轮步数',
  batch: '批次大小',
  patch: '裁块边长',
  lr: '学习率',
  device: '计算设备',
  width: '网络宽度',
  val_patches: '每组验证裁块',
  chroma_weight: '色度权重',
  star_weight: '星点权重',
  low_freq_weight: '低频损失权重',
  wavelet_weight: '小波损失权重',
  tone_weight: '全图色调权重',
  patience: '早停耐心轮数',
  seed: '随机种子',
};
const tasks = {
  full: { label: '整图降噪', hint: '整图重建，兼顾色彩和星点' },
  joint: { label: 'Joint 三专家联合降噪', hint: '背景、星云和星点专家联合训练，逐像素融合' },
  v5: { label: 'AstroFusion V5', hint: 'RGB · 四专家融合与恒星保护，分阶段学习信号恢复和调色' },
  v6: { label: 'AstroPhotoNet V6.5', hint: 'RGB · 从 V4 或 V6 权重起步，按参考图等级学习细节与色彩' },
  sky: { label: 'SkyClean 背景净化', hint: '背景蒙版 · 抑制亮度与彩色噪声', strength: 0.8 },
  nebula: { label: 'NebulaRestore 星云修复', hint: '星云蒙版 · 保留多尺度结构与细节', strength: 0.6 },
  stars: { label: 'StarRestore 星点保护', hint: '星点蒙版 · 保护通量、星色与位置', strength: 0.25 },
};
const stages = {
  v5: { restore: '信号恢复', style: '风格学习', joint: '联合微调' },
  v6: { adapter: '适配器 · 冻结主干', decoder: '仅末级解码器', decoder2: '末两级解码器', joint: '联合训练', finetune: '精细微调' },
};
const taskLabel = ({ task, stage }) => tasks[task].label + (stages[task] ? ` · ${stages[task][stage]}` : '');
const v6Options = $('v6Options');
const jointShape = { width: 32, patch: 512, batch: 1 };
const roles = { train: '训练', val: '验证', off: '不使用' };
const phases = {
  running: '训练中',
  stopping: '停止中',
  stopped: '已停止',
  done: '已完成',
  failed: '运行失败',
  interrupted: '已中断',
};
const form = $('form');
let catalog,
  split,
  stylePairs,
  grades,
  profiles,
  activeProfile,
  state,
  selection = '',
  filter = 'all',
  waiting = false,
  timer,
  version = 0;
let previewKey = '',
  epochList = '',
  chartKey = '';
const imageUrl = (q) => '/api/image?' + new URLSearchParams(q);
function el(tag, text, cls) {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  if (cls) node.className = cls;
  return node;
}
function error(message = '') {
  $('error').textContent = message;
  $('error').hidden = !message;
}
async function api(path, body, signal) {
  const response = await fetch(
    '/api/' + path,
    body
      ? { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body), signal }
      : { signal },
  );
  const data = await response.json();
  if (!response.ok) throw new Error(data.error);
  return data;
}
function figure(url, caption, zoom = false) {
  const f = el('figure'),
    img = el('img');
  img.src = url;
  img.alt = caption;
  if (zoom) img.onclick = () => photos(caption, [{ url, caption }]);
  f.append(img, el('figcaption', caption));
  return f;
}
function photos(title, items) {
  $('photoTitle').textContent = title;
  $('photos').replaceChildren(...items.map((i) => figure(i.url, i.caption)));
  $('photo').showModal();
}
const targets = {
  m16: '鹰状星云',
  m20: '三叶星云',
  m27: '哑铃星云',
  m45: '昴星团',
  m78: '反射星云',
  wizardnebula: '巫师星云',
  thewing: '面纱星云',
  tadpole: '蝌蚪星云',
  m8_t1p1: '礁湖星云',
  rosette_p1: '玫瑰星云',
  lbn777: '小鹰星云',
  ngc7000: '北美星云',
};
$('manage').onclick = $('styleSummary').onclick = () => $('library').showModal();
$('confirmPairs').onclick = $('library').querySelector('.close').onclick = () => $('library').close();
$('openV6').onclick = () => $('v6Panel').showModal();
$('v6Panel').querySelector('.close').onclick = () => $('v6Panel').close();
$('v6Panel').onclose = () => update();
v6Options.elements.ema_decay.oninput = function () {
  this.setCustomValidity(this.valueAsNumber >= 1 ? 'EMA 衰减必须小于 1' : '');
};

const layerGroups = [
  [['stars', '星点'], ['star_mask', '星点蒙版']],
  [['nebula', '星云候选'], ['nebula_mask', '星云候选蒙版']],
  [['sky', '天空背景'], ['sky_mask', '天空背景蒙版']],
  [['source', '原图'], ['reconstruction', '重建图'], ['error', '绝对误差 × 10⁶']],
];
const layerPanel = $('layerPanel');
let layerRequest;

function layerCard(title, url, caption, pending) {
  const button = el('button', null, 'layerCard');
  button.setAttribute('aria-label', '放大查看' + caption);
  const label = el('span', caption, 'row');
  label.insertAdjacentHTML('beforeend', '<svg aria-hidden="true"><use href="#expand"/></svg>');
  const img = el('img');
  img.alt = caption;
  img.src = url;
  pending.push(img.decode());
  button.append(label, img);
  button.onclick = () => photos(title, [{ url, caption }]);
  return button;
}

async function loadLayers() {
  layerRequest?.abort();
  layerRequest = new AbortController();
  const { signal } = layerRequest;
  const pair = $('layerPair').value,
    kind = $('layerKind').value,
    grid = $('layerGrid');
  grid.hidden = $('layerStats').hidden = $('retryLayers').hidden = true;
  grid.replaceChildren();
  $('layerState').hidden = false;
  $('layerNotice').textContent = `正在分解 ${pair} · ${kind}…`;
  try {
    const data = await api('layers?' + new URLSearchParams({ pair, kind }), null, signal);
    if (signal.aborted) return;
    const pending = [];
    for (const group of layerGroups) {
      const column = el('div');
      for (const [key, caption] of group)
        column.append(layerCard(`${pair} · ${kind}`, data.images[key], caption, pending));
      grid.append(column);
    }
    await Promise.all(pending);
    if (signal.aborted) return;
    const format = (value) => value === 0 ? '0' : value.toExponential(2);
    $('layerSize').textContent = `预览 ${data.width} × ${data.height}`;
    $('layerMax').textContent = format(data.max_error);
    $('layerMean').textContent = format(data.mean_error);
    $('layerState').hidden = true;
    grid.hidden = $('layerStats').hidden = false;
  } catch (e) {
    if (signal.aborted) return;
    grid.replaceChildren();
    $('layerNotice').textContent = '图层加载失败：' + (e.name === 'EncodingError' ? '无法读取预览图' : e.message);
    $('retryLayers').hidden = false;
  }
}
$('openLayers').onclick = () => {
  layerPanel.showModal();
  loadLayers();
};
$('layerPair').onchange = $('layerKind').onchange = $('retryLayers').onclick = loadLayers;
layerPanel.querySelector('.close').onclick = () => layerPanel.close();
layerPanel.onclose = () => {
  layerRequest.abort();
  $('layerGrid').replaceChildren();
};

const fusionPanel = $('fusionPanel'),
  fusionPair = $('fusionPair'),
  fusionDownload = $('fusionDownload'),
  fusionGrid = $('fusionGrid'),
  runFusion = $('runFusion');
let fusionRequest;

function fusionStatus(message, failed = false) {
  const status = $('fusionState');
  if (status.textContent !== message) status.textContent = message;
  status.classList.toggle('failed', failed);
}
function clearFusion() {
  fusionRequest?.abort();
  fusionRequest = null;
  if (fusionGrid.hidden) return;
  fusionDownload.hidden = fusionGrid.hidden = true;
  fusionDownload.removeAttribute('href');
  fusionGrid.replaceChildren();
}
function fusionChanged() {
  if ($('fusionExperts').hidden) return;
  clearFusion();
  runFusion.disabled = false;
  const active = experts.some(({ slider }) => slider.valueAsNumber > 0);
  fusionStatus(active ? '运行后可对比原图与融合结果。' : '所有图层强度均为零，将输出原图。');
}
function expertControls(task) {
  const { label, strength } = tasks[task];
  const group = el('fieldset', null, { sky: 'green', nebula: 'violet', stars: 'amber' }[task]);
  const model = el('select'),
    slider = el('input'),
    amount = el('output'),
    row = el('div', null, 'row');
  model.setAttribute('aria-label', label + '模型');
  slider.type = 'range';
  slider.id = 'strength-' + task;
  slider.min = 0;
  slider.max = 1;
  slider.step = 0.01;
  slider.setAttribute('aria-label', label + '强度');
  amount.setAttribute('for', slider.id);
  const caption = el('label', '强度');
  caption.htmlFor = slider.id;
  row.append(caption, slider, amount);
  group.append(el('legend', label), model, row);
  $('fusionExperts').append(group);

  function display() {
    amount.value = Math.round(slider.valueAsNumber * 100) + '%';
    slider.setAttribute('aria-valuetext', amount.value);
  }
  function syncModel() {
    if (!model.value) slider.value = 0;
    else if (slider.disabled) slider.value = strength;
    slider.disabled = !model.value;
    display();
  }
  function load(names) {
    const selected = model.value;
    model.replaceChildren(
      new Option(names.length ? '不启用' : '暂无可用模型', ''),
      ...names.map((name) => new Option(name, name)),
    );
    model.disabled = !names.length;
    if (names.includes(selected)) model.value = selected;
    syncModel();
  }
  model.onchange = () => {
    syncModel();
    fusionChanged();
  };
  slider.oninput = () => {
    display();
    fusionChanged();
  };
  return { task, model, slider, load };
}
const experts = Object.keys(tasks).filter((task) => tasks[task].strength !== undefined).map(expertControls);

async function loadExperts() {
  clearFusion();
  runFusion.disabled = true;
  $('fusionExperts').hidden = $('retryExperts').hidden = true;
  if (!fusionPair.length) {
    fusionStatus('未找到可用的 RGB 或 SHO 图像对。', true);
    return;
  }
  fusionStatus('正在读取专家模型…');
  fusionRequest = new AbortController();
  const { signal } = fusionRequest;
  try {
    const models = await api('experts', null, signal);
    if (signal.aborted) return;
    for (const expert of experts) expert.load(models[expert.task]);
    fusionRequest = null;
    $('fusionExperts').hidden = false;
    fusionChanged();
  } catch (e) {
    if (signal.aborted) return;
    fusionStatus('模型加载失败：' + e.message, true);
    $('retryExperts').hidden = false;
  }
}
$('openFusion').onclick = () => {
  fusionPanel.showModal();
  loadExperts();
};
$('retryExperts').onclick = loadExperts;
fusionPanel.querySelector('.close').onclick = () => fusionPanel.close();
fusionPanel.onclose = clearFusion;
fusionPair.onchange = fusionChanged;
runFusion.onclick = async () => {
  clearFusion();
  const pair = fusionPair.value,
    models = {},
    strengths = {};
  for (const { task, model, slider } of experts) {
    if (model.value) models[task] = model.value;
    strengths[task] = slider.valueAsNumber;
  }
  runFusion.disabled = true;
  fusionStatus(`正在融合 ${pair}…`);
  fusionRequest = new AbortController();
  const { signal } = fusionRequest;
  try {
    const data = await api('fuse', { pair, models, strengths }, signal);
    if (signal.aborted) return;
    const pending = [];
    const before = layerCard(pair, data.source, '原图 · light.png', pending),
      after = layerCard(pair, data.result, '融合结果', pending);
    await Promise.all(pending);
    if (signal.aborted) return;
    fusionGrid.replaceChildren(before, after);
    fusionDownload.href = data.download;
    fusionDownload.hidden = fusionGrid.hidden = false;
    fusionStatus('融合完成 · 点击预览图可放大查看。');
  } catch (e) {
    if (signal.aborted) return;
    fusionStatus('融合失败：' + (e.name === 'EncodingError' ? '无法读取预览图' : e.message), true);
  } finally {
    if (!signal.aborted) runFusion.disabled = false;
  }
};

function gallery() {
  const cards = [], tiles = [];
  for (const pair of catalog.pairs) {
    const { mode, id } = pair;
    const card = el('article', null, 'card');
    card.dataset.mode = mode;
    card.dataset.id = id;
    const btn = el('button', null, 'image');
    btn.title = '对比 ' + id;
    btn.setAttribute('aria-label', btn.title);
    const img = el('img');
    img.alt = '';
    img.loading = 'lazy';
    img.src = imageUrl({ pair: id, kind: 'truth' });
    const expand = el('span', null, 'expand');
    expand.innerHTML = '<svg viewBox="0 0 24 24" aria-hidden="true"><use href="#expand"/></svg>';
    btn.append(img, el('span', mode, 'tag'), expand);
    btn.onclick = () =>
      photos(
        id + ' · ' + pair.width + ' × ' + pair.height + ' · ' + pair.depth + ' bit',
        ['light', 'truth'].map((kind) => ({ url: imageUrl({ pair: id, kind }), caption: kind + '.png' })),
      );
    const tile = el('button', null, 'pairTile');
    tile.type = 'button';
    tile.dataset.id = id;
    tile.onclick = btn.onclick;
    const thumb = img.cloneNode();
    thumb.loading = 'lazy';
    tile.append(thumb, el('span', id), el('small'));
    tiles.push(tile);
    const body = el('div', null, 'cardbody'),
      title = el('span', id.replace(/\/(RGB|SHO|L)$/i, ''), 'cardtitle');
    if (Object.hasOwn(targets, pair.field)) title.append(el('small', targets[pair.field]));
    btn.append(title);
    const bar = el('div', null, 'role');
    if (pair.issue) {
      bar.classList.add('disabled');
      bar.textContent = pair.issue;
      split[id] = 'off';
    } else
      for (const [role, label] of Object.entries(roles)) {
        const b = el('button', label);
        b.dataset.role = role;
        b.onclick = () => {
          split[id] = role;
          update();
        };
        bar.append(b);
      }
    body.append(bar);
    if (!pair.issue && mode === 'RGB') {
      const label = el('label', '伪标签 · 仅风格监督', 'stylePair');
      const input = el('input');
      input.type = 'checkbox';
      input.setAttribute('aria-label', id + ' · 伪标签');
      input.onchange = () => {
        const selected = stylePairs[form.elements.stage.value];
        if (input.checked) selected.add(id);
        else selected.delete(id);
        update();
      };
      label.prepend(input);
      body.append(label);
      const grade = el('select', null, 'gradePair');
      grade.setAttribute('aria-label', id + ' · 监督等级');
      grade.add(new Option('A · 全部监督', 'A'));
      grade.add(new Option('B · 结构加权', 'B'));
      grade.add(new Option('C · 颜色与色调', 'C'));
      grade.value = grades.get(id) ?? 'A';
      grade.onchange = () => {
        grades.set(id, grade.value);
        update();
      };
      body.append(grade);
    }
    card.append(btn, body);
    cards.push(card);
  }
  $('gallery').replaceChildren(...cards);
  $('pairGrid').replaceChildren(...tiles);
  if (!tiles.length) $('pairGrid').textContent = '未找到配对数据';
  $('root').textContent = '数据目录 · ' + catalog.root;
  update();
}
function selectedStyles() {
  return [...stylePairs[form.elements.stage.value]].filter((id) => split[id] !== 'off');
}
function update() {
  const task = form.elements.task.value,
    v5 = task === 'v5',
    v6 = task === 'v6',
    gradeCounts = { A: 0, B: 0, C: 0 },
    count = { train: 0, val: 0, off: 0 },
    fields = new Map(),
    modes = new Set();
  let duplicate = false,
    visible = 0;
  for (const card of $('gallery').children) {
    const { id, mode } = card.dataset,
      role = split[id];
    count[role]++;
    card.hidden = filter !== 'all' && mode !== filter;
    if (!card.hidden) visible++;
    card.dataset.role = role;
    const style = card.querySelector('.stylePair');
    if (style) {
      style.hidden = !v5 || role === 'off';
      if (v5) style.firstElementChild.checked = stylePairs[form.elements.stage.value].has(id);
      const grade = card.querySelector('.gradePair');
      grade.hidden = !v6 || role === 'off';
      if (!grade.hidden) gradeCounts[grade.value]++;
    }
    for (const b of card.querySelectorAll('[data-role]')) {
      const chosen = b.dataset.role === role;
      b.classList.toggle('chosen', chosen);
      b.setAttribute('aria-pressed', chosen);
    }
    if (role !== 'off') {
      const field = catalog.pairs.find((p) => p.id === id).field;
      if (fields.has(field) && fields.get(field) !== role) duplicate = true;
      fields.set(field, role);
      modes.add(mode);
    }
  }
  $('total').textContent = visible + ' 组';
  for (const key of Object.keys(count)) $('n' + key).textContent = count[key];
  const layered = form.elements.task.value !== 'full';
  let problem = '';
  if ((v5 || v6) && (modes.has('L') || modes.has('SHO'))) problem = `${tasks[task].label} 仅支持 RGB 图像。`;
  else if (layered && modes.has('L')) problem = '分层训练不支持亮度图像，请排除 L 数据。';
  else if (layered && modes.size > 1) problem = '分层训练不能混用 RGB 和 SHO，请只选一种。';
  else if (duplicate) problem = '同一天区不能同时用于训练和验证。';
  else if (!count.train || !count.val) problem = '至少选择一组训练数据和一组验证数据。';
  const styles = v6 ? `A ${gradeCounts.A} · B ${gradeCounts.B} · C ${gradeCounts.C}` :
    v5 ? `伪标签 ${selectedStyles().length} 组` : '';
  $('styleSummary').textContent = `${styles} · 配置监督方式`;
  const warning = modes.size > 1 ? '当前混合了 RGB 和 SHO，建议分开训练。' : '';
  $('libraryCounts').textContent = problem || warning ||
    `训练 ${count.train} 组   ·   验证 ${count.val} 组${styles ? '   ·   ' + styles : ''}`;
  if (v6) {
    const { scheduler, ema_decay } = v6Options.elements;
    $('openV6').textContent = `训练参数 · ${scheduler.value === 'cosine' ? '余弦' : '恒定'} · EMA ${ema_decay.valueAsNumber ? ema_decay.value : '关闭'}`;
    if (!problem && !form.elements.init_from.value) problem = 'V6 需要选择 V4 或 V6 的 RGB 初始化权重。';
    if (!problem && form.elements.stage.value === 'adapter' && !$('branches').querySelector('input:not(:checked)'))
      problem = '适配器阶段至少需要启用一个分支，请检查训练参数。';
  }
  if (!problem && (v5 || v6) && catalog.checkpoints[form.elements.init_from.value] === false)
    problem = '尚未找到初始化权重，请完成上一阶段后刷新，或更改初始化方式。';
  $('hint').textContent = problem || warning;
  $('workflowInfo').textContent = `${count.train} 组训练  /  ${count.val} 组验证  ·  ${form.elements.epochs.value || '—'} 轮`;
  const active = state?.active;
  for (const tile of $('pairGrid').children) {
    const id = tile.dataset.id;
    const role = split[id];
    if (tile.dataset.role === role) continue;
    tile.dataset.role = role;
    tile.lastElementChild.textContent = roles[role];
    tile.title = `${id} · ${roles[role]} · 查看配对`;
    tile.setAttribute('aria-label', tile.title);
  }
  $('start').type = active ? 'button' : 'submit';
  $('start').disabled = !!(waiting || (!active && (problem || renderBusy())));
  $('start').classList.toggle('monitorLink', !!active);
  $('start').textContent = active ? '运行中' : waiting ? '正在提交…' : renderBusy() ? '影像处理中' : '开始训练';
  $('output').textContent = active ? '当前训练结束后可启动新实验' : '输出 · ' + form.elements.name.value;
  $('output').title = catalog.runs + '/' + form.elements.name.value;
}
function inputs() {
  for (const [task, { label }] of Object.entries(tasks)) {
    if (task !== 'v6' || catalog.v6_defaults) form.elements.task.add(new Option(label, task));
  }
  const branchLabels = {
    priors: '先验', scene: '全图场景', wavelet: '小波', contrast: '对比度',
    grade: '调色', stars: '星点', spatial: '空间调制',
  };
  for (const branch of catalog.branches ?? []) {
    const label = el('label', branchLabels[branch] ?? branch);
    const input = el('input');
    input.type = 'checkbox';
    input.name = 'disable';
    input.value = branch;
    label.title = branch;
    label.prepend(input);
    $('branches').append(label);
  }
  for (const [path, available] of Object.entries(catalog.checkpoints)) {
    const short = path.split(/[\\/]/).slice(-2).join('/');
    const option = new Option((available ? '' : '未找到 · ') + short, path);
    option.title = path;
    form.elements.init_from.add(option);
  }
  Object.entries(labels).forEach(([key, text]) => {
    const label = el('label', text);
    const input = el(key === 'device' ? 'select' : 'input');
    input.name = key;
    if (key === 'epochs') input.oninput = update;
    if (key === 'device')
      for (const v of catalog.devices)
        input.add(new Option(v === 'auto' ? '自动 · ' + catalog.device.toUpperCase() : v.toUpperCase(), v));
    else {
      input.type = 'number';
      input.required = true;
      const continuous = key === 'lr' || key.endsWith('_weight');
      input.min = continuous || ['seed', 'patience'].includes(key) ? 0 : key === 'patch' ? 8 : 1;
      input.step = continuous ? 'any' : key === 'patch' ? 8 : 1;
    }
    label.append(input);
    const panel = ['patch', 'batch', 'seed', 'val_patches'].includes(key)
      ? 'crops'
      : key === 'width' || key.endsWith('_weight')
        ? 'modelFields'
        : 'fields';
    $(panel).append(label);
  });
}
function newName() {
  const d = new Date(),
    task = form.elements.task.value,
    name = form.elements.name;
  name.value = name.defaultValue =
    (task === 'full' ? 'rgb' : stages[task] ? `${task}-${form.elements.stage.value}` : task) + '-' +
    [d.getFullYear(), d.getMonth() + 1, d.getDate(), d.getHours(), d.getMinutes(), d.getSeconds()]
      .map((n) => String(n).padStart(2, '0'))
      .join('');
}
function taskInfo() {
  const task = form.elements.task.value;
  $('taskHint').textContent = tasks[task].hint;
  const v5 = task === 'v5',
    v6 = task === 'v6',
    joint = task === 'joint' || v5 || v6;
  if (activeProfile) {
    for (const key of Object.keys(activeProfile)) activeProfile[key] = form.elements[key].value;
  }
  activeProfile = profiles[task] ?? profiles.base;
  form.elements.stage.replaceChildren();
  for (const [value, label] of Object.entries(stages[task] ?? {})) form.elements.stage.add(new Option(label, value));
  for (const [key, value] of Object.entries(activeProfile)) form.elements[key].value = value ?? '';
  form.elements.init_from.options[0].text = v6 ? '选择 V4 / V6 权重' : '从头训练';
  $('stageFields').hidden = $('styleSummary').hidden = !v5 && !v6;
  $('styleHint').hidden = !v5;
  $('openFusion').hidden = tasks[task].strength === undefined;
  $('gradeHint').hidden = $('openV6').hidden = !v6;
  for (const field of $('stageFields').querySelectorAll('select,input')) field.disabled = !v5 && !v6;
  form.elements.patch.min = form.elements.patch.step = v5 ? 16 : 8;
  $('architecture').textContent = $('modelType').textContent =
    v5 || v6 ? tasks[task].label : joint ? 'NAF U-Net + 小波 + Asinh' : 'Residual U-Net';
  $('modelIO').textContent = v6 ? '19 通道 → RGB' : v5 ? '24 通道 → RGB' : joint ? '15 通道 → RGB' : task === 'full' ? 'RGB → RGB' : 'RGB + 软蒙版 → RGB';
  $('modelIO').title = v6 ? 'V4 主干与可控的细节、场景和星点适配器'
    : v5 ? '无星底图、天文先验与全图场景编码，重合成原始星层'
    : joint ? 'RGB + 12 通道先验，整幅原图的缩略图控制黑场、曝光、Asinh 拉伸、饱和度与色偏' : '';
  for (const key of ['low_freq_weight', 'wavelet_weight', 'tone_weight']) {
    const weight = form.elements[key];
    weight.disabled = weight.parentElement.hidden = !joint;
    if (!joint) weight.value = catalog.options[key];
  }
}
form.elements.task.onchange = () => {
  taskInfo();
  if (form.elements.name.value === form.elements.name.defaultValue) newName();
  update();
  fitGraph();
};
form.elements.stage.onchange = () => {
  const stage = form.elements.stage.value;
  if (stage === 'decoder' || stage === 'decoder2') {
    form.elements.lr.value = stage === 'decoder2' ? '0.000003' : '0.000001';
    if (!Number(v6Options.elements.balance_ratio.value))
      v6Options.elements.continuity_weight.value = stage === 'decoder2' ? '0.5' : '0';
    form.elements.tone_weight.value = '0';
    form.elements.low_freq_weight.value = '1';
    v6Options.elements.min_lr.value = '0.0000001';
    v6Options.elements.sky_bias_weight.value = '0.5';
    v6Options.elements.ring_weight.value = '0.3';
  }
  if (form.elements.name.value === form.elements.name.defaultValue) newName();
  update();
};
form.elements.init_from.onchange = update;
function reset() {
  split = { ...catalog.roles };
  const options = catalog.options, { style_pairs } = options;
  grades = new Map(Object.entries(options.grades ?? {}));
  stylePairs = {
    restore: new Set(),
    style: new Set(Object.keys(split)),
    joint: new Set(catalog.style_candidates),
  };
  if (style_pairs) {
    const selected = new Set(style_pairs);
    for (const id of Object.keys(split)) {
      if (split[id] !== 'off' && !selected.has(id)) stylePairs[options.stage].delete(id);
    }
    for (const id of selected) stylePairs[options.stage].add(id);
  }
  for (const key of ['task', ...Object.keys(labels)]) form.elements[key].value = options[key];
  for (const [key, value] of Object.entries(catalog.v6_defaults ?? {}))
    v6Options.elements[key].value = options[key] ?? value;
  v6Options.elements.ema_decay.setCustomValidity('');
  for (const input of $('branches').querySelectorAll('input')) input.checked = options.disable?.includes(input.value) ?? false;
  const base = {
    width: options.width, patch: options.patch, batch: options.batch, lr: options.lr,
    chroma_weight: options.chroma_weight, star_weight: options.star_weight, tone_weight: options.tone_weight,
  };
  profiles = {
    base,
    joint: { ...base, ...jointShape },
    v5: { ...base, ...jointShape, stage: 'joint', accumulate: 4, init_from: '' },
    v6: {
      ...jointShape, stage: 'adapter', accumulate: 4, init_from: '',
      lr: 0.00005, chroma_weight: 0.6, star_weight: 0.15, tone_weight: 0.3,
    },
  };
  const profile = profiles[options.task] ?? base;
  for (const key of Object.keys(profile)) profile[key] = options[key];
  activeProfile = null;
  taskInfo();
  if (catalog.suggested_name) form.elements.name.value = form.elements.name.defaultValue = catalog.suggested_name;
  else newName();
  gallery();
  error();
}
function showMonitor(show) {
  $('studio').hidden = true;
  $('renderTab').classList.remove('selected');
  $('setup').hidden = show;
  $('monitor').hidden = !show;
  $('start').hidden = show;
  $('setupTab').classList.toggle('selected', !show);
  $('monitorTab').classList.toggle('selected', show);
  error();
  window.scrollTo(0, 0);
  chartKey = '';
  if (!show) fitGraph();
  if (state) render();
  poll();
}
async function submit(path, data) {
  if (waiting) return;
  waiting = true;
  error();
  update();
  try {
    const result = await api(path, data);
    selection = result.name;
    $('epoch').value = '';
    if (path === 'start') {
      if (result.name === catalog.suggested_name) catalog.suggested_name = null;
      newName();
    }
    showMonitor(true);
  } catch (e) {
    error(e.message);
  } finally {
    waiting = false;
    update();
  }
}
form.onsubmit = (e) => {
  e.preventDefault();
  if ($('start').disabled || state?.active) return;
  const options = { task: form.elements.task.value };
  for (const k of Object.keys(labels))
    options[k] = k === 'device' ? form.elements[k].value : Number(form.elements[k].value);
  if (stages[options.task]) {
    options.stage = form.elements.stage.value;
    options.accumulate = form.elements.accumulate.valueAsNumber;
    options.init_from = form.elements.init_from.value || null;
  }
  if (options.task === 'v5') options.style_pairs = selectedStyles();
  if (options.task === 'v6') {
    if (!v6Options.checkValidity()) {
      $('v6Panel').showModal();
      v6Options.reportValidity();
      return;
    }
    for (const key of Object.keys(catalog.v6_defaults)) {
      const input = v6Options.elements[key];
      options[key] = key === 'scheduler' ? input.value : input.valueAsNumber;
    }
    options.disable = new FormData(v6Options).getAll('disable');
    options.grades = Object.fromEntries(Object.keys(split).filter((id) => split[id] !== 'off')
      .map((id) => [id, grades.get(id) ?? 'A']));
  }
  submit('start', { name: form.elements.name.value.trim(), options, roles: split });
};
function action(resume) {
  const dialog = $('action'),
    job = state.job;
  $('question').textContent = (resume ? '继续训练' : '停止训练') + ' · ' + job.name;
  $('explain').textContent = resume
    ? `${taskLabel(job.options)} · 从 last.pt 恢复权重、优化器${job.options.task === 'v6' ? '、学习率调度和已启用的 EMA' : ''}与历史记录，沿用原配置。`
    : '将立即结束当前进程，未完成的一轮会丢失。只有已保存 last.pt 的实验可以续训。';
  $('more').hidden = !resume;
  $('additional').disabled = !resume;
  dialog.returnValue = '';
  dialog.onclose = () => {
    if (dialog.returnValue !== 'ok') return;
    if (resume)
      submit('start', {
        name: job.name,
        resume: true,
        roles: job.roles,
        options: { ...job.options, epochs: Number($('additional').value) },
      });
    else submit('stop', { name: job.name });
  };
  dialog.showModal();
}
function plot(id, rows, series) {
  const canvas = $(id),
    width = canvas.clientWidth,
    height = canvas.clientHeight;
  if (!width) return;
  const ratio = (window.devicePixelRatio || 1) * (id === 'trace' ? 1.5 : 1);
  canvas.width = width * ratio;
  canvas.height = height * ratio;
  const ctx = canvas.getContext('2d');
  ctx.scale(ratio, ratio);
  ctx.font = '12px system-ui';
  const palette = getComputedStyle(canvas);
  const ink = token => palette.getPropertyValue('--' + token).trim();
  ctx.fillStyle = ink('text-muted');
  ctx.font = '12px ' + ink('mono');
  const tip = canvas.nextElementSibling;
  tip.hidden = true;
  canvas.onpointermove = null;
  if (!rows.length) {
    ctx.fillText('首轮验证完成后显示曲线', 12, 100);
    return;
  }
  const scientific = id === 'learningRate' || id === 'gradient';
  const format = (v) => scientific ? v.toExponential(2) : v.toFixed(6);
  series = series.filter(([key]) => rows.some((r) => Number.isFinite(r[key])));
  let low = Infinity,
    high = -Infinity;
  for (const row of rows) {
    for (const [key] of series) {
      const v = row[key];
      if (!Number.isFinite(v)) continue;
      low = Math.min(low, v);
      high = Math.max(high, v);
    }
  }
  if (!series.length) return;
  const pad = Math.max((high - low) * 0.12, high * (scientific ? 0.02 : 0.0001), scientific ? 1e-12 : 1e-7);
  low = low >= 0 ? Math.max(0, low - pad) : low - pad;
  high += pad;
  const x = (i) => 72 + (width - 92) * (rows.length === 1 ? 0.5 : i / (rows.length - 1));
  const y = (v) => height - 30 - ((v - low) / (high - low)) * (height - 84);
  const intervals = id === 'trace' ? 2 : 4;
  for (let i = 0; i <= intervals; i++) {
    const value = low + ((high - low) * i) / intervals,
      pos = y(value);
    ctx.fillText(format(value), 1, pos + 4);
    ctx.strokeStyle = ink('border-subtle');
    ctx.beginPath();
    ctx.moveTo(72, pos);
    ctx.lineTo(width - 18, pos);
    ctx.stroke();
  }
  const ticks = Math.min(rows.length, Math.max(2, Math.floor((width - 80) / 55)));
  for (let i = 0; i < ticks; i++) {
    const n = ticks === 1 ? 0 : Math.round((i * (rows.length - 1)) / (ticks - 1));
    ctx.fillText(rows[n].epoch, x(n) - 4, height - 8);
  }
  series.forEach(([key, title], i) => {
    const line = ink(['curve-main', 'curve-secondary', 'curve-average'][i]);
    ctx.strokeStyle = line;
    const left = (i * width) / series.length;
    ctx.setLineDash([[], [7, 3], [2, 3]][i]);
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(2 + left, 22);
    ctx.lineTo(17 + left, 22);
    ctx.stroke();
    ctx.fillStyle = ink('text-primary');
    ctx.fillText(title, 23 + left, 26, width / series.length - 25);
    ctx.fillStyle = line;
    ctx.lineWidth = 1.6;
    ctx.lineJoin = 'round';
    const curve = new Path2D();
    let last = -1;
    rows.forEach((r, j) => {
      if (!Number.isFinite(r[key])) return;
      last = j;
      curve.lineTo(x(j), y(r[key]));
    });
    ctx.stroke(curve);
    ctx.beginPath();
    ctx.arc(x(last), y(rows[last][key]), 4 - i, 0, Math.PI * 2);
    ctx.fill();
  });
  canvas.onpointermove = (event) => {
    const fraction = Math.max(0, Math.min(1, (event.offsetX - 72) / (width - 92)));
    const index = Math.round(fraction * (rows.length - 1));
    const row = rows[index];
    tip.textContent = [
      `第 ${row.epoch} 轮`,
      ...series.map(([k, label]) => `${label}  ${Number.isFinite(row[k]) ? format(row[k]) : '—'}`),
    ].join('\n');
    tip.hidden = false;
    const left = x(index) + 12;
    tip.style.left =
      canvas.offsetLeft +
      (left + tip.offsetWidth < width ? left : Math.max(0, left - tip.offsetWidth - 24)) +
      'px';
  };
  canvas.onpointerleave = () => {
    tip.hidden = true;
  };
}
const lossSeries = [
  ['train_loss', '训练损失'],
  ['val_loss', '验证损失'],
];
function gradientChart() {
  const term = $('gradientTerm').value;
  if (term) plot('gradient', state.records, [[term, term.slice('train_grad_'.length)]]);
}
$('gradientTerm').onchange = gradientChart;
function charts() {
  if (!state || !$('studio').hidden) return;
  if ($('monitor').hidden) {
    plot('trace', state.records || [], lossSeries);
    return;
  }
  if (!state.job) return;
  plot('loss', state.records, [...lossSeries, ['ema_val_loss', 'EMA 验证']]);
  plot('mae', state.records, [
    ['baseline_val_mae', '原图基准'],
    ['val_mae', '模型预测'],
    ['ema_val_mae', 'EMA 预测'],
  ]);
  $('v6Charts').hidden = state.job.options.task !== 'v6';
  if ($('v6Charts').hidden) return;
  const terms = new Set();
  for (const row of state.records) {
    for (const key of Object.keys(row)) {
      if (key.startsWith('train_grad_') && Number.isFinite(row[key])) terms.add(key);
    }
  }
  $('gradientPanel').hidden = !terms.size;
  plot('learningRate', state.records, [['lr', '学习率']]);
  if (terms.size) {
    const select = $('gradientTerm'), previous = select.value;
    select.replaceChildren(...Array.from(terms, (key) => new Option(key.slice('train_grad_'.length), key)));
    if (terms.has(previous)) select.value = previous;
    gradientChart();
  }
}
function previewImages(name, epoch, unavailable) {
  return Object.entries({ light: '原图', prediction: '模型预测', truth: '参考图', residual: '残差 ×4' }).map(
    ([kind, label]) => {
      const item = figure(imageUrl({ name, epoch, kind }), label, true);
      item.querySelector('img').onerror = () => {
        if (item.isConnected) unavailable();
      };
      return item;
    },
  );
}
function missingPreview() {
  const pair = Object.keys(state.job.roles).find(id => state.job.roles[id] === 'val');
  const message = el('p', '此轮预览不可用');
  $('miniFrames').replaceChildren(message);
  if (!pair || !catalog.pairs.some(item => item.id === pair)) return;
  const ref = figure(imageUrl({ pair, kind: 'truth' }), `验证集参考图 · ${pair}`, true);
  ref.className = 'referenceOnly';
  ref.querySelector('img').onerror = () => ref.remove();
  $('miniFrames').prepend(ref);
}
function frames() {
  const epoch = Number($('epoch').value) || state.records.at(-1)?.epoch,
    name = state.job.name;
  if (previewKey === name + ':' + epoch) return;
  previewKey = name + ':' + epoch;
  $('inspectEpoch').disabled = !epoch;
  if (!epoch) {
    $('frames').replaceChildren(el('p', '等待首轮验证…'));
    return;
  }
  $('frames').replaceChildren(...previewImages(name, epoch, () => {
    $('inspectEpoch').disabled = true;
    $('frames').replaceChildren(el('p', '此轮预览不可用，可切换轮次查看。'));
  }));
}
function epochHistory(records, best, options) {
  const columns = [['epoch', '轮次'], ['train_loss', '训练损失'], ['val_loss', '验证损失'],
    ['val_mae', '验证 MAE'], ['ema_val_loss', 'EMA 损失'], ['ema_val_mae', 'EMA MAE'], ['lr', '学习率']]
    .filter(([key]) => records.some(row => Number.isFinite(row[key])));
  $('recordCount').textContent = records.length ? `共 ${records.length} 轮 · 最新在前` : '等待首轮数据';
  $('epochHead').closest('.epochTable').hidden = !records.length;
  $('epochHead').replaceChildren(...columns.map(([, label]) => el('th', label)));
  $('epochRows').replaceChildren(...records.slice().reverse().map(row => {
    const tr = el('tr');
    if (row === best) tr.className = 'best';
    for (const [key] of columns) {
      const value = row[key];
      tr.append(el('td', !Number.isFinite(value) ? '—' : key === 'epoch' ? `#${value}` :
        key === 'lr' ? value.toExponential(3) : value.toFixed(6)));
    }
    return tr;
  }));
  $('configSummary').textContent = `${options.patch} × ${options.patch}  ·  Batch ${options.batch}  ·  ${options.steps} 步 / 轮`;
}
function render() {
  const { job, records, logs, active, names } = state;
  $('live').classList.toggle('active', !!active);
  update();
  refreshActions();
  if (!$('studio').hidden) return;
  $('goLive').classList.toggle('running', job?.status === 'running');
  $('runName').textContent = job ? `${phases[job.status]} · ${taskLabel(job.options)} · ${job.name}` : '暂无实验';
  if ($('monitor').hidden) {
    const last = records?.at(-1);
    const key = `${job?.name}:${last?.epoch}`;
    const progress = logs?.findLast((line) => line.startsWith('progress ') || line.startsWith('['));
    const [, epoch, stage, step, steps] = progress?.split(' ') || [];
    $('brief').textContent =
      job?.status === 'running' && progress?.startsWith('progress ')
        ? `第 ${epoch} 轮 · ${trainPhase[stage]} ${stage === 'save' ? '' : `${step}/${steps}`}`
        : last
          ? `已保存 ${last.epoch} 轮`
          : '';
    if (chartKey !== key) {
      chartKey = key;
      $('frameLabel').textContent = last ? `${job.name} · #${last.epoch}` : '等待验证';
      $('miniFrames').replaceChildren(
        ...(last ? previewImages(job.name, last.epoch, missingPreview) : [el('p', '首轮验证后显示四图对比')]),
      );
      $('lossValues').replaceChildren(
        ...(last ? lossSeries.map(([k, title]) => el('span', `${title} ${last[k].toFixed(5)}`)) : []),
      );
      charts();
    }
    return;
  }
  $('empty').hidden = !!job;
  $('details').hidden = !job;
  $('runs').parentElement.hidden = !job;
  if (!job) {
    $('status').textContent = '暂无实验';
    return;
  }
  const runs = $('runs');
  if (JSON.stringify(names) !== runs.dataset.names) {
    runs.dataset.names = JSON.stringify(names);
    runs.replaceChildren(...names.map((n) => new Option(n, n)));
  }
  runs.value = job.name;
  $('stop').hidden = job.status !== 'running';
  $('resume').hidden = !!active || !state.resume || renderBusy();
  $('useWeights').hidden = !state.resume || !['v6','joint'].includes(job.options.task) || !!active || renderBusy();
  const latest = records.at(-1),
    current = latest?.epoch || 0,
    total = job.start_epoch + job.options.epochs;
  const progress = logs.findLast((s) => s.startsWith('progress ') || s.startsWith('['));
  const [, epoch, stage, step, steps, loss] = progress?.split(' ') || [];
  const running = job.status === 'running',
    inStep = running && progress?.startsWith('progress ') && Number(epoch) > current;
  const baseline = running && epoch === '0' && stage === 'val';
  const saved = running && !inStep && current > job.start_epoch;
  const phase = baseline ? '基线验证' : inStep ? trainPhase[stage] : saved ? '本轮已保存' : running ? '准备中' : phases[job.status];
  const stages = ['准备数据', '模型训练', '天区验证'];
  const ema = job.options.task === 'v6' && job.options.ema_decay > 0;
  if (ema) stages.push('EMA 验证');
  stages.push('保存权重', '完成');
  const index = { train: 1, val: 2, ema: 3, save: stages.length - 2 };
  timeline($('trainSteps'), stages, job.status === 'done' ? stages.length : inStep ? index[stage] : saved ? index.save : running ? 0 : -1);
  const seconds = Math.floor((job.ended || Date.now() / 1000) - job.started);
  $('status').textContent =
    `${taskLabel(job.options)}  ·  ${phases[job.status]}  ·  ${job.device.toUpperCase()}  ·  ${new Date(job.started * 1000).toLocaleString()}${job.status === 'interrupted' ? '' : `  ·  本次 ${Math.floor(seconds / 60)} 分 ${seconds % 60} 秒`}`;
  $('phase').dataset.state = job.status;
  $('phase').textContent = `${phase}  ·  第 ${inStep ? epoch : current} / ${total} 轮`;
  $('step').textContent = inStep && stage === 'save' ? '正在写入检查点和预览' : inStep || baseline
    ? `步数 ${step} / ${steps}   ·   Loss ${loss}`
    : current
      ? `已保存 ${current} 轮`
      : '等待首轮数据';
  const showingSteps = (inStep && stage !== 'save') || baseline;
  $('progress').value = showingSteps ? step / steps : current / total;
  $('percent').textContent = `${showingSteps ? '阶段' : '轮次'} ${($('progress').value * 100).toFixed(1)}%`;
  $('validation').textContent = Object.keys(job.roles).find((k) => job.roles[k] === 'val') || '';
  const best = records.reduce((b, r) => {
    if (latest?.val_tone != null && r.val_tone == null) return b;
    if (latest?.val_wavelet != null && r.val_wavelet == null) return b;
    if (latest?.val_psf != null && r.val_psf == null) return b;
    return !b || r.val_loss < b.val_loss ? r : b;
  }, null);
  const stats = [
    ['训练损失', latest?.train_loss],
    ['验证损失', latest?.val_loss],
    ['验证 MAE', latest?.val_mae],
    ['最优轮次', best ? `#${best.epoch}` : '—'],
  ];
  if (job.options.task === 'v6') {
    stats.push(['学习率', latest?.lr?.toExponential(3)]);
    if (job.options.ema_decay || latest?.ema_val_loss != null) {
      const bestEma = records.reduce((b, r) =>
        Number.isFinite(r.ema_val_loss) && (!b || r.ema_val_loss < b.ema_val_loss) ? r : b, null);
      stats.push(['EMA 验证损失', latest?.ema_val_loss], ['EMA 验证 MAE', latest?.ema_val_mae],
        ['EMA 最优轮次', bestEma ? `#${bestEma.epoch}` : '—']);
    }
  }
  $('stats').replaceChildren(
    ...stats.map(([k, v]) => {
      const d = el('div', k);
      d.append(el('b', typeof v === 'number' ? v.toFixed(6) : (v ?? '—')));
      return d;
    }),
  );
  const key = job.name + ':' + current;
  if (chartKey !== key) {
    chartKey = key;
    charts();
  }
  if (epochList !== key) {
    epochList = key;
    epochHistory(records, best, job.options);
    const s = $('epoch'),
      old = s.dataset.job === job.name ? s.value : '';
    if (s.dataset.job !== job.name) $('rawLog').open = !records.length || ['error', 'failed'].includes(job.status);
    s.dataset.job = job.name;
    s.replaceChildren(
      new Option(current ? `最新 · 第 ${current} 轮` : '等待预览', ''),
      ...records
        .slice()
        .reverse()
        .map((r) => new Option(`第 ${r.epoch} 轮`, r.epoch)),
    );
    s.value = old;
  }
  frames();
  const log = $('logs'),
    text = logs.join('\n');
  if (log.textContent !== text) {
    const bottom = log.scrollTop + log.clientHeight >= log.scrollHeight - 10;
    log.textContent = text;
    if (bottom) log.scrollTop = log.scrollHeight;
  }
  $('settings').textContent = JSON.stringify(
    { 目录: catalog.runs + '/' + job.name, 数据: job.roles, 参数: job.options },
    null,
    2,
  );
}
async function poll() {
  clearTimeout(timer);
  const id = ++version;
  try {
    const result = await api('state?' + new URLSearchParams({ name: selection }));
    if (id !== version) return;
    state = result;
    render();
  } catch (e) {
    error(e.message);
  } finally {
    if (id === version) timer = setTimeout(poll, state?.active ? 1200 : 5000);
  }
}
$('setupTab').onclick = $('new').onclick = () => {
  selection = '';
  showMonitor(false);
};
$('monitorTab').onclick = () => showMonitor(true);
$('reset').onclick = () => {
  reset();
  fitGraph();
};
$('stop').onclick = () => action(false);
$('resume').onclick = () => action(true);
$('runs').onchange = (e) => {
  selection = e.target.value;
  poll();
};
$('epoch').onchange = frames;
$('filters').onclick = (e) => {
  if (!e.target.dataset.filter) return;
  filter = e.target.dataset.filter;
  for (const b of $('filters').children) b.classList.toggle('on', b === e.target);
  update();
};
$('photo').querySelector('button').onclick = () => $('photo').close();
window.addEventListener('resize', charts);
form.elements.name.oninput = update;
$('goLive').onclick = $('inspect').onclick = () => {
  selection = state?.active || '';
  showMonitor(true);
};
$('start').onclick = () => {
  if (state?.active) $('goLive').click();
};
const viewport = $('viewport'),
  nodes = [...form.querySelectorAll('.node')];
const compact = matchMedia('(max-width:760px)');
const view = { x: 0, y: 0, scale: 1 };
const edges = [
  ['pairsOut', 'pairsIn'],
  ['batchOut', 'batchIn'],
  ['modelOut', 'modelIn'],
  ['framesOut', 'framesIn'],
  ['statsOut', 'statsIn'],
];
function bounds() {
  const x = Math.min(...nodes.map((n) => n.offsetLeft));
  const y = Math.min(...nodes.map((n) => n.offsetTop));
  const right = Math.max(...nodes.map((n) => n.offsetLeft + n.offsetWidth));
  const bottom = Math.max(...nodes.map((n) => n.offsetTop + n.offsetHeight));
  return { x, y, width: right - x, height: bottom - y };
}
function drawMap() {
  const map = $('map'),
    w = map.clientWidth,
    h = map.clientHeight;
  const box = bounds(),
    scale = Math.min((w - 10) / box.width, (h - 10) / box.height);
  const x = (w - scale * box.width) / 2 - scale * box.x,
    y = (h - scale * box.height) / 2 - scale * box.y;
  map.width = w * 2;
  map.height = h * 2;
  const ctx = map.getContext('2d');
  ctx.setTransform(2 * scale, 0, 0, 2 * scale, 2 * x, 2 * y);
  for (const node of nodes) {
    ctx.fillStyle = getComputedStyle(node).getPropertyValue('--tone');
    ctx.globalAlpha = 0.7;
    ctx.fillRect(node.offsetLeft, node.offsetTop, node.offsetWidth, node.offsetHeight);
  }
  ctx.strokeStyle = '#fff';
  ctx.lineWidth = 1 / scale;
  ctx.strokeRect(
    -view.x / view.scale,
    -view.y / view.scale,
    viewport.clientWidth / view.scale,
    viewport.clientHeight / view.scale,
  );
  map.onclick = (e) => {
    view.x = viewport.clientWidth / 2 - ((e.offsetX - x) * view.scale) / scale;
    view.y = viewport.clientHeight / 2 - ((e.offsetY - y) * view.scale) / scale;
    drawGraph();
  };
}
function drawGraph() {
  if (compact.matches || $('setup').hidden) return;
  form.style.transform = `translate(${view.x}px,${view.y}px) scale(${view.scale})`;
  viewport.style.backgroundPosition = `${view.x}px ${view.y}px`;
  viewport.style.backgroundSize = `${32 * view.scale}px ${32 * view.scale}px`;
  $('scale').textContent = Math.round(view.scale * 100) + '%';
  const origin = form.getBoundingClientRect();
  function port(id) {
    const rect = $(id).getBoundingClientRect();
    return [
      (rect.left + rect.width / 2 - origin.left) / view.scale,
      (rect.top + rect.height / 2 - origin.top) / view.scale,
    ];
  }
  edges.forEach(([a, b], i) => {
    const [x, y] = port(a),
      [u, v] = port(b),
      bend = Math.max(36, Math.abs(u - x) * 0.64);
    $('wires').children[i].setAttribute('d', `M${x},${y} C${x + bend},${y} ${u - bend},${v} ${u},${v}`);
  });
  drawMap();
}
function fitGraph() {
  if (compact.matches || $('setup').hidden) return;
  const box = bounds(),
    w = viewport.clientWidth,
    h = viewport.clientHeight - 86;
  view.scale = Math.max(0.18, Math.min((w - 62) / box.width, (h - 42) / box.height, 1.25));
  view.x = (w - box.width * view.scale) / 2 - box.x * view.scale;
  view.y = (h - box.height * view.scale) / 2 - box.y * view.scale;
  drawGraph();
}
function zoom(scale, x = viewport.clientWidth / 2, y = viewport.clientHeight / 2) {
  const next = Math.max(0.18, Math.min(2.4, scale));
  view.x = x - ((x - view.x) * next) / view.scale;
  view.y = y - ((y - view.y) * next) / view.scale;
  view.scale = next;
  drawGraph();
}
function position(node, x, y) {
  node.style.left = Math.round(x) + 'px';
  node.style.top = Math.round(y) + 'px';
}
function initGraph() {
  $('wires').replaceChildren(...edges.map(() => document.createElementNS('http://www.w3.org/2000/svg', 'path')));
  const storageKey = 'astrophotonet.node-layout.v2';
  function layout(saved) {
    for (const node of nodes) {
      const pos = saved?.[node.id];
      position(node, pos?.x ?? node.dataset.x, pos?.y ?? node.dataset.y);
    }
    fitGraph();
  }
  layout(JSON.parse(localStorage.getItem(storageKey)));
  $('arrange').onclick = () => {
    localStorage.removeItem(storageKey);
    layout();
  };
  $('fit').onclick = fitGraph;
  $('scale').onclick = () => zoom(1);
  $('minus').onclick = () => zoom(view.scale / 1.18);
  $('plus').onclick = () => zoom(view.scale * 1.18);
  window.addEventListener('resize', fitGraph);
  window.addEventListener('keydown', (e) => {
    if (e.key.toLowerCase() === 'f' && !e.metaKey && !e.ctrlKey && !e.target.closest('input,select,dialog'))
      fitGraph();
  });
  viewport.addEventListener(
    'wheel',
    (e) => {
      if (compact.matches || e.target.closest('#pairGrid')) return;
      e.preventDefault();
      const box = viewport.getBoundingClientRect();
      zoom(view.scale * Math.exp(-e.deltaY * 0.0015), e.clientX - box.left, e.clientY - box.top);
    },
    { passive: false },
  );
  let drag;
  viewport.onpointerdown = (e) => {
    if (compact.matches || !e.isPrimary || e.button !== 0 || e.target.closest('aside,#map')) return;
    const node = e.target.closest('.node');
    for (const n of nodes) {
      n.classList.toggle('picked', n === node);
      n.style.zIndex = n === node ? 1 : 0;
    }
    edges.forEach(([a, b], i) => {
      const linked = !!node && (node.contains($(a)) || node.contains($(b)));
      for (const part of [$(a), $(b), $('wires').children[i]]) part.classList.toggle('linked', linked);
    });
    if (node && !e.target.closest('h2')) return;
    drag = {
      node,
      x: e.clientX,
      y: e.clientY,
      left: node?.offsetLeft ?? view.x,
      top: node?.offsetTop ?? view.y,
    };
    viewport.setPointerCapture(e.pointerId);
    viewport.classList.add('dragging');
  };
  viewport.onpointermove = (e) => {
    if (!drag || !e.isPrimary) return;
    const dx = e.clientX - drag.x,
      dy = e.clientY - drag.y;
    if (drag.node) position(drag.node, drag.left + dx / view.scale, drag.top + dy / view.scale);
    else {
      view.x = drag.left + dx;
      view.y = drag.top + dy;
    }
    drawGraph();
  };
  viewport.onlostpointercapture = () => {
    if (drag?.node) {
      const positions = Object.fromEntries(nodes.map((n) => [n.id, { x: n.offsetLeft, y: n.offsetTop }]));
      localStorage.setItem(storageKey, JSON.stringify(positions));
    }
    drag = null;
    viewport.classList.remove('dragging');
  };
}
function initDashboard() {
  api('catalog')
  .then((data) => {
    catalog = data;
    $('machine').textContent = '本机 · ' + catalog.device.toUpperCase();
    for (const pair of catalog.pairs) {
      $('layerPair').add(new Option(pair.id, pair.id));
      if (!pair.issue && pair.mode !== 'L') fusionPair.add(new Option(pair.id, pair.id));
    }
    fusionPair.disabled = !fusionPair.length;
    $('openLayers').disabled = !catalog.pairs.length;
    inputs();
    reset();
    initGraph();
    poll();
    return initStudio();
  })
  .catch((e) => error(e.message));
}
