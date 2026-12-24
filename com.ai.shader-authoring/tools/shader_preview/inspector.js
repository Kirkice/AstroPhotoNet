import {createPreview} from './runtime.js';

const $ = selector => document.querySelector(selector);
const element = (tag, props = {}) => Object.assign(document.createElement(tag), props);
const notify = message => { $('#error').textContent = message; };

function download(name, blob) {
  const url = URL.createObjectURL(blob);
  element('a', {download:name, href:url}).click();
  setTimeout(() => URL.revokeObjectURL(url), 10000);
}

function readTexture(file) {
  if (!file || !['image/png','image/jpeg','image/webp'].includes(file.type)) {
    throw new Error('请选择一张 PNG、JPG 或 WebP 图片。');
  }
  return new Promise((resolve,reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(file);
  });
}

function textureControl(name, initial, apply) {
  const picker = element('input', {type:'file', hidden:true, accept:'image/png,image/jpeg,image/webp'});
  const thumb = element('span', {className:'swatch'});
  const caption = element('span');
  const drop = element('button', {className:'drop', title:`为 ${name} 选择图片`});
  const clear = element('button', {className:'clear', textContent:'还原', title:'恢复初始纹理'});
  drop.append(thumb,caption);
  function display(value, filename) {
    const image = typeof value === 'string' && value.startsWith('data:image/');
    const status = image ? filename || '配置贴图' : Array.isArray(value) ? `测试色 · ${value.join(', ')}` : `默认 · ${value}`;
    caption.replaceChildren(image ? '替换贴图' : '拖入或选择',element('small',{textContent:status,title:status}));
    thumb.style.backgroundImage = image ? `url("${value}")` : 'none';
    thumb.style.backgroundColor = Array.isArray(value) ? `rgb(${value.slice(0,3)})` : value === 'bump' ? '#8080ff' : value;
    clear.hidden = !filename;
  }
  async function change(file) {
    if (drop.disabled) return;
    drop.disabled = clear.disabled = true;
    try {
      const value = file ? await readTexture(file) : initial;
      await apply(value, Boolean(file));
      display(value,file?.name);
      notify('');
    } catch (e) { notify(`${name}：${e.message}`); }
    finally { drop.disabled = clear.disabled = false; picker.value = ''; }
  }
  clear.onclick = () => change();
  drop.onclick = () => picker.click();
  picker.onchange = () => { if (picker.files.length) change(picker.files[0]); };
  drop.ondragover = e => { e.preventDefault(); drop.classList.add('drag'); };
  drop.ondragleave = () => drop.classList.remove('drag');
  drop.ondrop = e => {
    e.preventDefault();
    drop.classList.remove('drag');
    if (e.dataTransfer.files.length !== 1) return notify('每个槽位一次只能拖入一张图片。');
    change(e.dataTransfer.files[0]);
  };
  display(initial);
  return [drop, picker, clear];
}

const blendModes = ['Zero','One','DstColor','SrcColor','OneMinusDstColor','SrcAlpha','OneMinusSrcColor','DstAlpha','OneMinusDstAlpha','SrcAlphaSaturate','OneMinusSrcAlpha'];
const stateOptions = {
  cull:['Off','Front','Back'], zWrite:['Off','On'],
  zTest:['Off','Never','Less','Equal','LEqual','Greater','NotEqual','GEqual','Always'],
  src:blendModes, dst:blendModes, srcAlpha:blendModes, dstAlpha:blendModes
};

function parameterControl(name, field, value, apply, state) {
  const number = (v, label, step='any') => element('input', {type:'number', step, value:v, 'ariaLabel':label});
  const tags = field.attributes;
  if (stateOptions[state]) {
    const select = element('select',{ariaLabel:name});
    stateOptions[state].forEach((option,i) => select.add(new Option(option,i)));
    select.value = value;
    select.onchange = () => apply(+select.value);
    return [select];
  }
  const choices = tags.find(t => /^enum\(/i.test(t))?.slice(5,-1).split(',').map(s=>s.trim());
  if (choices?.length && choices.length % 2 === 0 && choices.every((v,i)=>i%2===0 || Number.isFinite(+v))) {
    const select = element('select',{ariaLabel:name});
    for (let i=0;i<choices.length;i+=2) select.add(new Option(choices[i],choices[i+1]));
    select.value = value;
    select.onchange = () => apply(+select.value);
    return [select];
  }
  if (tags.some(t => /^toggle(?:\b|\()/i.test(t))) {
    const toggle = element('input',{type:'checkbox',checked:Boolean(value),ariaLabel:name});
    toggle.onchange = () => apply(Number(toggle.checked));
    return [toggle];
  }
  if (Array.isArray(value)) {
    const group = element('div',{className:'multi'}), coords = element('div',{className:'coords'});
    const color = field.type === 'color';
    const picker = element('input',{type:'color',ariaLabel:name});
    const update = () => {
      picker.value = '#' + value.slice(0,3).map(v => Math.round(Math.min(1,Math.max(0,v))*255).toString(16).padStart(2,'0')).join('');
    };
    const inputs = value.map((v,i) => {
      const axis = (color ? 'RGBA' : 'XYZW')[i];
      const input = number(v, `${name}.${axis}`), label = element('label',{textContent:axis});
      input.oninput = () => {
        if (!Number.isFinite(input.valueAsNumber)) return;
        value[i] = input.valueAsNumber;
        if (color) update();
        apply(value);
      };
      label.append(input);
      coords.append(label);
      return input;
    });
    if (color) {
      update();
      picker.oninput = () => {
        for (let i=0;i<3;i++) {
          value[i] = parseInt(picker.value.slice(i*2+1,i*2+3),16)/255;
          inputs[i].value = +value[i].toFixed(5);
        }
        apply(value);
      };
      group.append(picker);
    }
    group.append(coords);
    return [group];
  }
  const integer = ['int','integer'].includes(field.type) || tags.includes('IntRange');
  const input = number(value,name,integer ? '1' : 'any');
  let slider;
  if (field.range) {
    const [min,max] = field.range;
    Object.assign(input,{min,max});
    slider = element('input',{type:'range', min,max,step:integer ? 1 : 'any', value,ariaLabel:name});
    slider.oninput = () => { input.value = slider.value; apply(slider.valueAsNumber); };
  }
  input.oninput = () => {
    if (!input.validity.valid || !Number.isFinite(input.valueAsNumber)) return;
    if (slider) slider.value = input.value;
    apply(input.valueAsNumber);
  };
  return slider ? [slider,input] : [input];
}

export async function start(request) {
  const {target, settings, samples} = request;
  $('#name').textContent = document.title = request.name;
  const pass = $('#pass'), sequence = $('#sequence');
  pass.textContent = target[0].pass;
  pass.hidden = target.length > 1;
  sequence.hidden = !pass.hidden;
  if (pass.hidden) target.forEach((variant,i) => sequence.add(new Option(
    (i+1 === target.length ? '完整合成' : '绘制至')+' · '+(i+1)+'/'+target.length+' '+variant.pass,i+1)));
  const drawCount = () => sequence.hidden ? 1 : Number(sequence.value);
  sequence.value = String(target.length);
  const model = $('#model'), seconds = $('#seconds');
  const labels = {sphere:'球体',cube:'立方体',plane:'平面',cylinder:'圆柱',particle:'粒子群',trail:'拖尾',
    line:'线带',skinned:'双骨蒙皮',terrain:'地形',ui:'UI 九宫格',sprite:'精灵图集'};
  for (const id of request.models) model.add(new Option(labels[id],id));
  model.value = settings.model;
  $('.stage').style.backgroundColor = `rgb(${settings.background})`;
  const preview = await createPreview(request);
  const programs = preview.metadata.programs;
  const textures2D = new Set(programs.flatMap(p=>p.textures2D));
  function showCarrier() {
    const {projection,source,limitations} = preview.metadata.carrier;
    const view = projection === 'orthographic' ? '正交' : '透视';
    $('#info').textContent = `${request.profile.split(/[\\/]/).pop()} / ${view} / ${request.size} × ${request.size}` +
      (settings.stencilFixture ? ' / 预置模板' : '');
    $('#info').title = [source,...limitations].join('\n');
  }
  showCarrier();
  preview.canvas.style.removeProperty('width');
  preview.canvas.style.removeProperty('height');
  $('#viewport').append(preview.canvas);
  const states = new Map(target.flatMap(v=>Object.entries(v.stateProperties)).map(([key,name])=>[name,key]));
  const active = new Set([...programs.flatMap(p=>p.uniforms), ...states.keys()]);
  const defaults = Object.assign({},...target.map(v=>v.properties),settings.uniforms);
  const textures = Object.assign({},target[0].properties,settings.textures,...programs.map(p=>p.fallbackTextures));
  const replacements = {};
  const select = $('#sample');
  samples.forEach((s,i) => select.add(new Option(s.label,i)));
  let sample, tab = 'all', pending = 0, valid = false;
  function buttons() {
    $('#save').disabled = $('#png').disabled = !valid || pending > 0;
    select.disabled = model.disabled = $('#reset').disabled = pending > 0;
  }
  function draw() {
    const visible = target.slice(0,drawCount());
    $('#keywords').textContent = visible.map(v => (target.length > 1 ? v.pass+': ' : '') +
      (v.keywords.join(' · ') || '默认变体')).join(' → ');
    try { preview.redraw(sample,visible.length); valid = true; notify(''); }
    catch (error) { valid = false; notify(error.message); }
    buttons();
  }
  function filter() {
    const query = $('#search').value.toLowerCase().trim();
    let count = 0;
    for (const row of document.querySelectorAll('.row')) {
      row.hidden = (tab !== 'all' && tab !== row.dataset.type) || !row.dataset.query.includes(query);
      if (!row.hidden) count++;
    }
    $('#empty').hidden = count > 0;
  }
  function load() {
    sample = structuredClone(samples[select.selectedIndex]);
    seconds.value = sample.time ?? settings.time;
    const panel = $('#fields');
    panel.replaceChildren();
    const fields = new Map(target.flatMap(v=>Object.entries(v.fields)));
    for (const name of textures2D) if (!fields.has(name)) fields.set(name,{label:name,type:'2d',attributes:[]});
    for (const [name,field] of fields) {
      const texture = textures2D.has(name);
      if (!texture && (!active.has(name) || field.attributes.includes('HideInInspector') || states.get(name) === 'alphaToMask')) continue;
      const row = element('div',{className:'row'});
      row.dataset.name = name;
      row.dataset.type = texture ? 'texture' : 'parameter';
      row.dataset.query = `${field.label} ${name}`.toLowerCase();
      const label = element('div',{className:'name',textContent:field.label});
      label.append(element('small',{textContent:name}));
      const resource = settings.resources[name];
      if (resource) label.append(element('small',{textContent:`${resource.kind} · ${resource.source}`,
        title:`${resource.producer} / ${resource.stage} / ${resource.encoding}`}));
      const control = element('div',{className:'control'});
      if (texture) {
        control.append(...textureControl(name,textures[name],async (value, replaced) => {
          pending++; buttons();
          try {
            await preview.replaceTexture(name,value);
            if (replaced) replacements[name] = value;
            else delete replacements[name];
            if (resource) label.lastChild.textContent = `${resource.kind} · ${replaced ? '临时替换' : resource.source}`;
            draw();
          } finally { pending--; buttons(); }
        }));
      } else {
        const value = structuredClone(sample.values[name] ?? defaults[name]);
        control.append(...parameterControl(name,field,value,v => { sample.values[name] = v; draw(); },states.get(name)));
      }
      row.append(label,control);
      panel.append(row);
    }
    panel.append(element('p',{id:'empty',textContent:'当前变体没有匹配的可调属性。'}));
    filter(); draw();
  }
  sequence.onchange = draw;
  model.onchange = () => {
    try { preview.setModel(model.value); showCarrier(); draw(); }
    catch (error) { model.value = settings.model; notify(error.message); }
  };
  seconds.oninput = () => {
    if (!Number.isFinite(seconds.valueAsNumber)) return;
    sample.time = seconds.valueAsNumber;
    draw();
  };
  $('#search').oninput = filter;
  for (const button of document.querySelectorAll('[data-tab]')) button.onclick = () => {
    tab = button.dataset.tab;
    for (const b of document.querySelectorAll('[data-tab]')) b.setAttribute('aria-pressed',String(b === button));
    filter();
  };
  for (const event of ['drop','dragover']) window.addEventListener(event,e => e.preventDefault());
  $('#reset').onclick = () => location.reload();
  select.onchange = async () => {
    for (const name of Object.keys(replacements)) {
      await preview.replaceTexture(name,textures[name]);
      delete replacements[name];
    }
    load();
  };
  $('#png').onclick = () => preview.canvas.toBlob(blob => download('preview.png',blob));
  $('#save').onclick = () => {
    const config = {...settings,time:sample.time ?? settings.time, textures:{...settings.textures,...replacements},
      uniforms:{...settings.uniforms,...sample.values}};
    config.resources = {...settings.resources};
    for (const name of Object.keys(replacements)) {
      if (config.resources[name]) config.resources[name] = {...config.resources[name], source:'synthetic',
        producer:'Inspector replacement', stage:'preview', encoding:'RGBA8'};
    }
    download('material.json',new Blob([JSON.stringify(config,null,2)],{type:'application/json'}));
  };
  load();
}
