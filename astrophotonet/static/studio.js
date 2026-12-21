'use strict';

const trainPhase = { train: '训练', val: '验证', ema: 'EMA 验证', save: '保存权重' };
const renderPhase = { load: '加载影像', infer: '分块推理', save: '保存成片', sr: '超分重建', done: '输出完成' };
const namesOfKnobs = { overall: '整体强度', background: '背景', denoise: '降噪', nebula: '星云', contrast: '对比度', color: '色彩', shrink: '缩星', star_color: '星色', protect: '暗星保护' };
const lookNames = { natural: '自然', cinematic: '电影', vivid: '鲜明', detail: '细节', custom: '自定义' };
const qualityNames = { fast: '快速', quality: '精细', pro: '专业', ultra: '极致' };
const frameNames = { source: '原始输入', truth: '参考图 · Truth', restored: '推理成片', upscale: '超分结果', prediction: '模型预测', residual: '残差 ×4', light: '原图' };
const renderUrl = (q) => '/api/render-image?' + new URLSearchParams(q);
const viewer = $('photoStage');
const weights = $('weights');
let config, source, job, posting = false, uploadPending = false, multiplier = 1;
const sources = new Map(), results = new Map();
const renderBusy = () => posting || job?.status === 'running';

function timeline(list, titles, current) {
  const key = `${current}:${titles.join()}`;
  if (list.dataset.step === key) return;
  list.dataset.step = key;
  list.replaceChildren(...titles.map((title, i) => {
    const item = el('li', null, i < current ? 'complete' : i === current ? 'current' : '');
    item.append(el('b', i < current ? '✓' : String(i + 1).padStart(2, '0')), el('span', title));
    return item;
  }));
}

// Both images share the same transform in viewport pixels, even at different output resolutions.
let framesByKind = {}, mode = 'wipe', factor = 1, panX = 0, panY = 0, splitAt = 50, pointer;
let nativeView = false;
function toggleNative(enabled) {
  nativeView = enabled;
  $('nativeView').setAttribute('aria-pressed', enabled);
  $('nativeView').textContent = enabled ? '返回预览' : '加载原尺寸';
}
$('nativeView').onclick = () => { toggleNative(!nativeView); displayFrames(); };
function positionImages() {
  const width = viewer.clientWidth / (mode === 'side' ? 2 : 1), height = viewer.clientHeight;
  const image = $(mode === 'single' ? 'rightImage' : 'leftImage');
  if (!width || !image.naturalWidth) return;
  const fit = Math.min(width / image.naturalWidth, height / image.naturalHeight);
  const w = image.naturalWidth * fit * factor, h = image.naturalHeight * fit * factor;
  const clamp = (v, extent) => Math.sign(v) * Math.min(Math.abs(v), Math.max(0, extent / 2));
  panX = clamp(panX, w - width);
  panY = clamp(panY, h - height);
  for (const img of viewer.querySelectorAll('img')) {
    img.style.width = `${w}px`;
    img.style.height = `${h}px`;
    img.style.transform = `translate(${panX - w / 2}px, ${panY - h / 2}px)`;
  }
  $('zoomLabel').textContent = `${Math.round(100 * fit * factor)}%`;
}
function magnify(next, x = 0, y = 0) {
  const old = factor;
  factor = Math.max(1, Math.min(16, next));
  panX = x + (panX - x) * factor / old;
  panY = y + (panY - y) * factor / old;
  positionImages();
}
function divide(value) {
  splitAt = Math.max(2, Math.min(98, value));
  viewer.style.setProperty('--split', `${splitAt}%`);
  $('splitter').setAttribute('aria-valuenow', Math.round(splitAt));
}
function displayFrames() {
  viewer.dataset.mode = mode;
  for (const b of $('viewModes').children) {
    b.classList.toggle('on', b.dataset.mode === mode);
    b.disabled = b.dataset.mode !== 'single' && Object.keys(framesByKind).length < 2;
  }
  for (const side of ['left', 'right']) {
    const img = $(side + 'Image'), kind = $(side + 'Kind').value;
    if (side === 'left' && mode === 'single') continue;
    if (!framesByKind[kind]) continue;
    const url = framesByKind[kind] + (nativeView && !epochDialog.open ? '&download=1' : '');
    if (img.getAttribute('src') === url) continue;
    img.alt = frameNames[kind];
    img.src = url;
  }
  imageStatus();
  positionImages();
}
function imageStatus() {
  const images = mode === 'single' ? [$('rightImage')] : [$('leftImage'), $('rightImage')];
  const pending = images.some(img => !img.complete);
  const failed = images.some(img => !img.naturalWidth);
  $('viewerMessage').hidden = !pending && !failed;
  $('viewerMessage').textContent = !source && !Object.keys(framesByKind).length ? '导入一张 RGB PNG 开始处理' : pending ? '载入预览…' : '预览不可用，请重新选择图像';
  for (const img of images) img.style.visibility = img.complete && img.naturalWidth ? 'visible' : 'hidden';
}
function setFrames(urls, left, right, resetView = true) {
  framesByKind = urls;
  for (const side of ['leftKind','rightKind']) {
    const select = $(side);
    select.replaceChildren(...Object.keys(urls).map(k => new Option(frameNames[k], k)));
    select.value = side === 'leftKind' ? left : right;
    select.disabled = select.length < 2;
  }
  if (resetView) { factor = 1; panX = panY = 0; divide(50); }
  mode = left === right ? 'single' : resetView || mode === 'single' ? 'wipe' : mode;
  displayFrames();
}
for (const img of viewer.querySelectorAll('img')) img.onload = img.onerror = () => { imageStatus(); positionImages(); };
$('leftKind').onchange = $('rightKind').onchange = displayFrames;
$('viewModes').onclick = e => {
  if (!e.target.dataset.mode) return;
  mode = e.target.dataset.mode;
  displayFrames();
};
$('splitter').onkeydown = e => {
  if (!['ArrowLeft', 'ArrowRight'].includes(e.key)) return;
  e.preventDefault();
  divide(splitAt + (e.key === 'ArrowLeft' ? -2 : 2));
};
viewer.onpointerdown = e => {
  if (!e.isPrimary || e.button !== 0 || e.target.closest('select')) return;
  const wipe = mode === 'wipe' && (factor === 1 || e.target.closest('#splitter'));
  pointer = { wipe, x: e.clientX - panX, y: e.clientY - panY };
  viewer.setPointerCapture(e.pointerId);
  if (wipe) viewer.onpointermove(e);
};
viewer.onpointermove = e => {
  if (!pointer || !viewer.hasPointerCapture(e.pointerId)) return;
  if (pointer.wipe) return divide(100 * (e.clientX - viewer.getBoundingClientRect().left) / viewer.clientWidth);
  panX = e.clientX - pointer.x;
  panY = e.clientY - pointer.y;
  positionImages();
};
viewer.onlostpointercapture = () => { pointer = null; };
viewer.addEventListener('wheel', e => {
  e.preventDefault();
  const box = viewer.getBoundingClientRect(), w = box.width / (mode === 'side' ? 2 : 1);
  magnify(factor * Math.exp(-e.deltaY * .0018), (e.clientX - box.left) % w - w / 2, e.clientY - box.top - box.height / 2);
}, { passive: false });
$('zoomLess').onclick = () => magnify(factor / 1.4);
$('zoomMore').onclick = () => magnify(factor * 1.4);
$('zoomFit').onclick = () => magnify(1);
$('zoomPixel').onclick = () => {
  const img = $(mode === 'single' ? 'rightImage' : 'leftImage');
  if (img.width) magnify(factor * img.naturalWidth / img.width);
};
$('fullscreen').onclick = () => document.fullscreenElement ? document.exitFullscreen() : $('desk').requestFullscreen();
new ResizeObserver(positionImages).observe(viewer);

const epochDialog = $('epochDialog');
$('inspectEpoch').onclick = () => {
  const epoch = Number($('epoch').value) || state.records.at(-1)?.epoch;
  if (!epoch) return;
  const name = state.job.name;
  $('cropTitle').textContent = `${name} · 第 ${epoch} 轮验证裁块`;
  $('compareMount').append(viewer, document.querySelector('.viewerBar'));
  $('fullscreen').hidden = true;
  epochDialog.showModal();
  const urls = Object.fromEntries(['light','prediction','truth','residual'].map(kind => [kind, imageUrl({name, epoch, kind})]));
  setFrames(urls, 'light', 'prediction');
};
epochDialog.querySelector('button').onclick = () => epochDialog.close();
epochDialog.onclose = () => {
  $('pipeline').before(viewer, document.querySelector('.viewerBar'));
  $('fullscreen').hidden = false;
  showSource();
};

function notifyRender(message = '') {
  $('renderError').hidden = !message;
  $('renderError').textContent = message;
}
function addSource(item, first = false) {
  const b = el('button'), img = el('img'), text = el('span');
  const shortId = item.id.replace(/\/RGB$/, '').replace(/^m8_t1p1$/, 'M8');
  const title = item.name || (Object.hasOwn(targets, item.field) ? `${shortId} ${targets[item.field]}` : item.id);
  img.alt = '';
  img.loading = 'lazy';
  img.src = item.upload ? renderUrl({source:item.id}) : imageUrl({pair:item.id,kind:'light'});
  text.append(el('strong', title), el('small', `${item.width} × ${item.height}`));
  b.append(img, text);
  b.title = title;
  b.onclick = () => selectSource(item.id);
  sources.set(item.id, {...item, title, button:b});
  if (first) $('sourceList').prepend(b); else $('sourceList').append(b);
}
function filterSources() {
  const query = $('searchSource').value.toLowerCase().trim();
  let count = 0;
  for (const item of sources.values()) {
    item.button.hidden = !item.title.toLowerCase().includes(query);
    if (!item.button.hidden) count++;
  }
  $('sourceCount').textContent = count;
}
function selectSource(id) {
  source?.button.classList.remove('on');
  source = sources.get(id);
  toggleNative(false);
  source?.button.classList.add('on');
  notifyRender();
  showSource();
  refreshActions();
}
function showSource(resetView = true) {
  if (epochDialog.open) return;
  if (!source) { imageStatus(); return; }
  $('subject').textContent = source.title;
  $('dimensions').textContent = `${source.width} × ${source.height} · RGB${source.depth ? ' ' + source.depth + ' bit' : ''}`;
  $('currentLayers').hidden = !!source.upload;
  const result = results.get(source.id);
  const urls = {source:renderUrl({source:source.id})};
  if (!source.upload) urls.truth = renderUrl({source:source.id,kind:'truth'});
  const links = [];
  for (const kind of result?.outputs ?? []) {
    urls[kind] = renderUrl({id:result.id, kind});
    const a = el('a', `↓ ${frameNames[kind]}${kind === 'upscale' ? ' ' + result.scale + '×' : ''} · PNG`);
    a.href = urls[kind] + '&download=1';
    a.download = kind + '.png';
    links.push(a);
  }
  $('downloads').replaceChildren(...links);
  setFrames(urls, 'source', Object.keys(urls).at(-1), resetView);
  showProgress();
}
$('currentLayers').onclick = () => {
  $('layerPair').value = source.id;
  $('layerKind').value = 'light';
  $('openLayers').click();
};
$('searchSource').oninput = filterSources;
$('importImage').onclick = () => $('uploadFile').click();
$('uploadFile').onchange = async e => {
  const file = e.target.files[0];
  if (!file) return;
  e.target.value = '';
  uploadPending = true;
  refreshActions();
  try {
    if (file.size > 128 * 1024 * 1024) throw new Error('PNG 文件不得超过 128 MiB');
    const response = await fetch('/api/upload', {method:'POST', headers:{'Content-Type':'image/png'}, body:file});
    const item = await response.json();
    if (!response.ok) throw new Error(item.error);
    addSource({...item,name:file.name,upload:true}, true);
    $('searchSource').value = '';
    filterSources();
    $('sourceList').scrollTop = 0;
    selectSource(item.id);
  } catch (e) { notifyRender(e.message); }
  finally { uploadPending = false; refreshActions(); }
};

function applyLook(values = config.presets[$('look').value]) {
  for (const [name, value] of Object.entries(values)) {
    const input = $('knob-' + name);
    input.value = value;
    input.nextElementSibling.textContent = value.toFixed(2);
    input.style.setProperty('--value', `${value * 100}%`);
  }
}
function createKnobs() {
  for (const [key, title] of Object.entries(namesOfKnobs)) {
    const label = el('label',title), input = el('input');
    Object.assign(input,{id:'knob-' + key,type:'range',min:0,max:1,step:0.01});
    input.oninput = () => { $('look').value = 'custom'; applyLook({[key]:input.valueAsNumber}); };
    label.append(input,el('output'));
    $('knobs').append(label);
  }
}
function refreshActions() {
  if (!config) return;
  const busy = renderBusy(), train = !!state?.active, srOnly = !weights.value;
  const v6 = weights.selectedOptions[0]?.dataset.task === 'v6';
  $('styleLabel').hidden = $('adjustments').hidden = !v6;
  $('tiling').hidden = srOnly;
  $('renderTile').disabled = $('renderHalo').disabled = srOnly;
  $('qualityLabel').hidden = multiplier === 1;
  $('tileInfo').textContent = `${$('renderTile').value} / ${$('renderHalo').value} px`;
  $('outSize').textContent = source ? `${Math.round(source.width * multiplier)} × ${Math.round(source.height * multiplier)} · 16-bit PNG` : '未选择输入';
  for (const button of $('multipliers').children) {
    button.classList.toggle('on', Number(button.value) === multiplier);
    button.disabled = srOnly && button.value === '1';
  }
  $('runRender').disabled = busy || train || uploadPending || !source;
  $('runRender').hidden = job?.status === 'running';
  $('cancelRender').hidden = !$('runRender').hidden;
  $('runRender').querySelector('span').textContent = train ? '训练占用中' : posting ? '正在提交…' : uploadPending ? '正在导入…' : srOnly ? '开始超分' : multiplier > 1 ? '推理并超分' : '开始推理';
  $('renderLive').classList.toggle('active', !!busy);
  $('resetRender').disabled = !!busy;
  $('currentLayers').disabled = !source;
  $('nativeView').disabled = !source;
  $('importImage').disabled = busy || uploadPending;
  $('parameters').inert = !!busy;
  $('sourceList').inert = !!busy;
}
function showProgress() {
  const current = job?.source === source?.id ? job : results.get(source?.id);
  const model = current?.model ?? weights.value, scale = current?.scale ?? multiplier;
  const keys = ['load', ...(model ? ['infer','save'] : []), ...(scale > 1 ? ['sr'] : []), 'done'];
  const running = current?.status === 'running', finished = current?.status === 'done';
  const stage = current?.stage;
  timeline($('renderSteps'), keys.map(k => renderPhase[k]), finished ? keys.length : running ? keys.indexOf(stage) : -1);
  const detail = $('renderDetail');
  $('renderStatus').dataset.state = current?.status || 'ready';
  $('renderStatus').textContent = !current ? '就绪' : finished ? '已完成' : running ? renderPhase[stage] : current.status === 'stopped' ? '已停止' : '处理失败';
  const step = current?.total > 0 ? current.done / current.total : 0;
  $('renderProgress').value = finished ? 1 : running ? step : 0;
  $('renderTime').textContent = current ? `${Math.max(0,(current.ended || Date.now()/1000) - current.started).toFixed(1)} s` : '';
  if (running && ['infer','sr'].includes(stage)) {
    detail.textContent = current.done
      ? `${stage === 'infer' ? '图块' : '窗口'} ${current.done} / ${current.total} · ${(step * 100).toFixed(1)}%`
      : stage === 'infer' ? '提取全图特征' : '分析星点与纹理';
  } else if (running) {
    detail.textContent = ({load:'正在读取输入与参数',save:'写入 16 位 PNG',done:'正在完成输出'})[stage] || current.message;
  } else if (finished) {
    detail.textContent = config.models.find(m => m.id === model)?.label || 'AstroSR';
  } else if (current) detail.textContent = current.message;
  else detail.textContent = !source ? '等待导入 PNG' : source.upload ? '预览为原始输入' : '参考图来自配对数据，非推理结果';
}
function setModeOptions() {
  if (!weights.value && multiplier === 1) multiplier = 2;
  refreshActions();
  showProgress();
}
function defaults() {
  const initialPath = catalog.options.init_from?.replaceAll('\\', '/');
  const initial = config.models.find(m => m.task === catalog.options.task && initialPath?.endsWith('/' + m.label.split(' · ').at(-1)))
    || config.models.find(m => m.task === 'v6' && m.label.endsWith('/best_ema.pt')) || config.models[0];
  weights.value = initial?.id ?? '';
  $('compute').value = 'auto';
  $('look').value = 'natural';
  $('renderTile').value = 512;
  $('renderHalo').value = 96;
  $('srQuality').value = 'pro';
  multiplier = 1;
  applyLook();
  notifyRender();
  setModeOptions();
}
function loadModels(options, run) {
  const previous = weights.value;
  config = options;
  const choices = options.models.map(m => {
    const option = new Option(m.label,m.id);
    option.dataset.task = m.task;
    return option;
  });
  weights.replaceChildren(...choices, new Option('仅超分 · AstroSR',''));
  if (run) {
    const matches = options.models.filter(m => m.task === run.options.task && m.label.includes(` · ${run.name}/`));
    if (!matches.length) throw new Error('该实验尚无兼容的 RGB 权重');
    weights.value = (matches.find(m => m.label.endsWith('/best_ema.pt')) || matches.find(m => m.label.endsWith('/best.pt')) || matches[0]).id;
  } else if (previous && options.models.some(m => m.id === previous)) weights.value = previous;
  else if (!previous) weights.value = '';
}
weights.onchange = setModeOptions;
$('resetRender').onclick = defaults;
$('look').onchange = () => applyLook();
$('renderTile').oninput = $('renderHalo').oninput = refreshActions;
$('inspector').addEventListener('invalid', () => { $('tiling').open = true; }, true);

let pollRenderTimer, requestId = 0;
function receive(next) {
  const prev = job;
  job = next;
  if (!job) return;
  const changed = prev?.id !== job.id || prev.outputs.length !== job.outputs.length;
  if (job.outputs.length) results.set(job.source,job);
  if (changed && source?.id === job.source && job.outputs.length) showSource(false);
  if (job.status === 'error') notifyRender(job.message);
  showProgress();
  refreshActions();
  if (prev?.status !== job.status && state) render();
  if (job.status === 'running') pollRenderTimer = setTimeout(checkRender, 550);
}
async function checkRender() {
  const id = ++requestId;
  clearTimeout(pollRenderTimer);
  try {
    const next = await api('render');
    if (id === requestId) receive(next);
  } catch (e) {
    if (id !== requestId) return;
    notifyRender(e.message);
    pollRenderTimer = setTimeout(checkRender, 2500);
  }
}
$('inspector').onsubmit = async e => {
  e.preventDefault();
  if (renderBusy() || !source) return;
  const controls = {};
  if (weights.selectedOptions[0].dataset.task === 'v6' && $('look').value === 'custom') {
    for (const key of Object.keys(namesOfKnobs)) controls[key] = $('knob-' + key).valueAsNumber;
  }
  const data = {source:source.id, model:weights.value, device:$('compute').value, scale:multiplier,
    preset:$('look').value, controls, quality:$('srQuality').value,
    tile:weights.value ? $('renderTile').valueAsNumber : 512, halo:weights.value ? $('renderHalo').valueAsNumber : 96};
  if (data.tile <= data.halo * 2) { $('tiling').open = true; return notifyRender('图块边长必须大于两倍重叠边距'); }
  posting = true;
  notifyRender();
  refreshActions();
  ++requestId;
  clearTimeout(pollRenderTimer);
  try {
    const next = await api('render',data);
    if (results.delete(source.id)) showSource(false);
    receive(next);
  } catch (e) { notifyRender(e.message); }
  finally { posting = false; refreshActions(); }
};
$('cancelRender').onclick = async () => {
  $('cancelRender').disabled = true;
  ++requestId;
  clearTimeout(pollRenderTimer);
  try { receive(await api('render-stop',{id:job.id})); }
  catch (e) { notifyRender(e.message); checkRender(); }
  finally { $('cancelRender').disabled = false; }
};
async function openStudio(run) {
  if (!config) return;
  try {
    if (!renderBusy()) loadModels(await api('render-options'),run);
    for (const name of ['setup','monitor','start']) $(name).hidden = true;
    for (const name of ['setupTab','monitorTab']) $(name).classList.remove('selected');
    $('renderTab').classList.add('selected');
    $('studio').hidden = false;
    error();
    setModeOptions();
    window.scrollTo(0,0);
  } catch (e) { error(e.message); }
}
$('renderTab').onclick = () => openStudio();
$('useWeights').onclick = () => openStudio(state.job);
async function initStudio() {
  const [options, last] = await Promise.all([api('render-options'), api('render')]);
  loadModels(options);
  for (const device of catalog.devices) $('compute').add(new Option(device === 'auto' ? `自动 · ${catalog.device.toUpperCase()}` : device.toUpperCase(), device));
  for (const key of Object.keys(options.presets)) $('look').add(new Option(lookNames[key],key));
  for (const key of options.qualities) $('srQuality').add(new Option(`${qualityNames[key]} · ${key}`,key));
  for (const value of options.scales) {
    const b = el('button', value === 1 ? '原尺寸' : value + '×');
    b.type = 'button'; b.value = value;
    b.onclick = () => { multiplier = value; setModeOptions(); };
    $('multipliers').append(b);
  }
  createKnobs();
  defaults();
  const pairs = catalog.pairs.filter(p => !p.issue && p.mode === 'RGB');
  const preferred = pairs.find(p => p.id === 'm8_t1p1') || pairs.find(p => p.width > p.height) || pairs[0];
  if (preferred) addSource(preferred);
  for (const pair of pairs) if (pair !== preferred) addSource(pair);
  if (last && !sources.has(last.source)) {
    addSource({id:last.source,upload:true,name:'上次导入',width:last.width,height:last.height},true);
  }
  filterSources();
  selectSource(last && sources.has(last.source) ? last.source : preferred?.id);
  if (last) {
    if (!last.model || options.models.some(m => m.id === last.model)) weights.value = last.model;
    const o = last.options;
    $('look').value = o.preset;
    $('compute').value = o.device;
    $('renderTile').value = o.tile;
    $('renderHalo').value = o.halo;
    $('srQuality').value = o.quality;
    multiplier = o.scale;
    applyLook({...options.presets[o.preset], ...o.controls});
    receive(last);
  }
}
initDashboard();
