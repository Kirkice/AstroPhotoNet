import * as THREE from './three.module.js';
import {link, meshInputs, reflect} from './bindings.js';
import {createCarrier} from './carriers.js';

function clearSurface(gl, bg, size, fixture) {
  gl.depthMask(true);
  gl.colorMask(true,true,true,true);
  gl.stencilMask(255);
  gl.clearStencil(0);
  gl.clearColor(bg[0]/255,bg[1]/255,bg[2]/255,1);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT | gl.STENCIL_BUFFER_BIT);
  if (!fixture) return;
  // Seed only stencil. The target's own stencil comparison controls visibility.
  const [x,y,right,top] = fixture.rect.map(v => Math.round(v*size));
  if (right <= x || top <= y) throw new Error('Stencil fixture is smaller than one pixel');
  gl.enable(gl.SCISSOR_TEST);
  gl.scissor(x,y,right-x,top-y);
  gl.clearStencil(fixture.value);
  gl.clear(gl.STENCIL_BUFFER_BIT);
  gl.disable(gl.SCISSOR_TEST);
}

function renderState(gl, variant, values) {
  const state = {...variant.state};
  for (const [key, name] of Object.entries(variant.stateProperties ?? {})) state[key] = values[name];
  const {cull, zWrite, zTest, src, dst, srcAlpha, dstAlpha} = state;
  const compare = [null, gl.NEVER, gl.LESS, gl.EQUAL, gl.LEQUAL, gl.GREATER, gl.NOTEQUAL, gl.GEQUAL, gl.ALWAYS];
  const factors = [gl.ZERO, gl.ONE, gl.DST_COLOR, gl.SRC_COLOR, gl.ONE_MINUS_DST_COLOR,
    gl.SRC_ALPHA, gl.ONE_MINUS_SRC_COLOR, gl.DST_ALPHA, gl.ONE_MINUS_DST_ALPHA,
    gl.SRC_ALPHA_SATURATE, gl.ONE_MINUS_SRC_ALPHA];
  if (state.alphaToMask || ![0,1,2].includes(cull) || ![0,1].includes(zWrite) || !(zTest in compare) ||
      [src,dst,srcAlpha,dstAlpha].some(x => !(x in factors))) throw new Error(`Unsupported render state ${JSON.stringify(state)}`);
  if (cull) {
    gl.enable(gl.CULL_FACE);
    gl.cullFace(cull === 1 ? gl.FRONT : gl.BACK);
  } else gl.disable(gl.CULL_FACE);
  gl.depthMask(Boolean(zWrite));
  if (zTest) { gl.enable(gl.DEPTH_TEST); gl.depthFunc(compare[zTest]); }
  else gl.disable(gl.DEPTH_TEST);
  const mask = state.colorMask ?? 15;
  if (!Number.isInteger(mask) || mask < 0 || mask > 15) throw new Error('Invalid ColorMask');
  gl.colorMask(mask & 8,mask & 4,mask & 2,mask & 1);
  if (state.stencilComp !== undefined) {
    const ops = [gl.KEEP,gl.ZERO,gl.REPLACE,gl.INCR,gl.DECR,gl.INVERT,gl.INCR_WRAP,gl.DECR_WRAP];
    const {stencilComp:comp,stencilRef:ref,stencilReadMask:read,stencilWriteMask:write,
      stencilFail:fail,stencilZFail:zFail,stencilPass:pass} = state;
    if (![ref,read,write].every(x=>Number.isInteger(x) && x>=0 && x<=255) ||
        !Number.isInteger(comp) || !(comp in compare) ||
        ![fail,zFail,pass].every(x=>Number.isInteger(x) && x in ops)) throw new Error('Invalid stencil state');
    if (comp) {
      gl.enable(gl.STENCIL_TEST);
      gl.stencilFunc(compare[comp],ref,read);
      gl.stencilMask(write);
      gl.stencilOp(ops[fail],ops[zFail],ops[pass]);
    } else gl.disable(gl.STENCIL_TEST);
  } else gl.disable(gl.STENCIL_TEST);
  gl.enable(gl.BLEND);
  gl.blendFuncSeparate(factors[src], factors[dst], factors[srcAlpha], factors[dstAlpha]);
  return state;
}

function cameraInputs(camera, size, seconds) {
  const view = camera.matrixWorldInverse, projection = camera.projectionMatrix;
  const vp = new THREE.Matrix4().multiplyMatrices(projection, view);
  const identity = new THREE.Matrix4();
  const matrices = {unity_ObjectToWorld:identity, unity_WorldToObject:identity, unity_MatrixV:view,
    unity_MatrixInvV:camera.matrixWorld, unity_MatrixVP:vp, unity_MatrixMV:view,
    unity_MatrixMVP:vp, glstate_matrix_projection:projection, unity_CameraProjection:projection,
    unity_CameraInvProjection:camera.projectionMatrixInverse, unity_CameraToWorld:camera.matrixWorld,
    unity_WorldToCamera:view, _MVP:vp};
  const angles = [seconds/8,seconds/4,seconds/2,seconds];
  const {near, far} = camera, z = far/near;
  const result = {
    _WorldSpaceCameraPos:camera.position.toArray(), _ScreenParams:[size,size,1+1/size,1+1/size],
    unity_OrthoParams:camera.isOrthographicCamera ? [camera.right-camera.left,camera.top-camera.bottom,0,1] : [0,0,0,0],
    _ProjectionParams:[1,near,far,1/far], _ZBufferParams:[1-z,z,(1-z)/far,z/far],
    _Time:[seconds/20,seconds,seconds*2,seconds*3], _SinTime:angles.map(Math.sin),
    _CosTime:angles.map(Math.cos), _TimeParameters:[seconds,Math.sin(seconds),Math.cos(seconds),0]
  };
  for (const [name, matrix] of Object.entries(matrices)) {
    result[name] = result['hlslcc_mtx4x4'+name] = matrix.elements;
  }
  return result;
}

function comparePixels(current, reference, size, tolerance) {
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = size;
  const ctx = canvas.getContext('2d'), diff = ctx.createImageData(size,size);
  let maxDelta = 0, changedPixels = 0;
  for (let i=0; i<current.length; i+=4) {
    const delta = Math.max(Math.abs(current[i]-reference[i]),Math.abs(current[i+1]-reference[i+1]),
      Math.abs(current[i+2]-reference[i+2]));
    maxDelta = Math.max(maxDelta, delta);
    if (delta > tolerance) changedPixels++;
    const j = (size-1-Math.floor(i/(size*4)))*size*4 + i%(size*4);
    diff.data[j] = diff.data[j+1] = diff.data[j+2] = delta;
    diff.data[j+3] = 255;
  }
  ctx.putImageData(diff,0,0);
  return {changedPixels,maxDelta,difference:canvas.toDataURL()};
}

function checkProbes(probes, pixels, size) {
  const index = u => Math.min(size-1, Math.floor(u*size));
  return probes.map(({x,y,rgb,tolerance}) => {
    const col = index(x), row = index(y), offset = 4*(row*size+col);
    const actual = Array.from(pixels.subarray(offset,offset+3));
    const maxDelta = Math.max(...actual.map((value,i) => Math.abs(value-rgb[i])));
    return {x,y,col,row,rgb,tolerance,actual,maxDelta,passed:maxDelta <= tolerance};
  });
}

export async function createPreview(request) {
  const {size, settings, samples, tolerance, target, baseline} = request;
  const usesStencil = variant => variant.state.stencilComp !== undefined;
  const stencil = target.some(usesStencil) || Boolean(baseline?.some(usesStencil));
  if (settings.stencilFixture && !target.some(usesStencil))
    throw new Error('stencilFixture requires a Stencil block in the target sequence');
  const renderer = new THREE.WebGLRenderer({preserveDrawingBuffer:true, alpha:false, antialias:false, stencil});
  renderer.setSize(size,size);
  const gl = renderer.getContext();
  if (stencil && !gl.getParameter(gl.STENCIL_BITS)) throw new Error('No WebGL stencil attachment');
  const metadata = {three:THREE.REVISION, webgl:gl.getParameter(gl.VERSION), programs:[]};
  let camera, carrier;
  // Three supplies geometry, camera, matrices and the render surface. Bind the real compiled
  // program directly so Unity's array names and reflected std140 offsets survive unchanged.
  async function prepare(variants, role) {
    const items = [];
    for (const variant of variants) {
      const program = link(gl,variant);
      const bindings = await reflect(gl,program,{...variant.properties,...settings.textures});
      const info = {role, pass:variant.pass, keywords:variant.keywords, blocks:bindings.blocks,
        samplers:bindings.samplers, uniforms:bindings.names, fallbackTextures:bindings.fallbackTextures,
        textures2D:bindings.textures2D};
      metadata.programs.push(info);
      items.push({variant, program, bindings, info});
    }
    return items;
  }
  const main = await prepare(target,'target');
  for (const name of Object.keys(settings.resources)) {
    if (!main.some(item => item.bindings.samplers.includes(name)))
      throw new Error('Required sampler is inactive: '+name);
  }
  const original = baseline && await prepare(baseline,'baseline');
  const programs = original ? main.concat(original) : main;
  // Keep destination alpha between passes even though the displayed canvas is opaque.
  let surface;
  if (main.length > 1) {
    surface = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER,surface);
    for (const [attachment,format] of [[gl.COLOR_ATTACHMENT0,gl.RGBA8],[gl.DEPTH_STENCIL_ATTACHMENT,gl.DEPTH24_STENCIL8]]) {
      const buffer = gl.createRenderbuffer();
      gl.bindRenderbuffer(gl.RENDERBUFFER,buffer);
      gl.renderbufferStorage(gl.RENDERBUFFER,format,size,size);
      gl.framebufferRenderbuffer(gl.FRAMEBUFFER,attachment,gl.RENDERBUFFER,buffer);
    }
    if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE)
      throw new Error('Incomplete multi-pass framebuffer');
  }
  function setModel(model) {
    const next = createCarrier(model);
    const mapping = {...next.attributes,...settings.attributes};
    const meshes = [];
    try {
      for (const item of programs) meshes.push(meshInputs(gl,item.program,next.geometry,mapping));
    } catch (error) {
      for (const mesh of meshes) mesh.dispose();
      throw error;
    }
    programs.forEach((item,i) => {
      item.mesh?.dispose();
      item.mesh = meshes[i];
      item.info.attributes = item.mesh.attributes;
      item.time = 0;
    });
    carrier = next;
    const ortho = model === 'ui' || model === 'sprite';
    camera = ortho ? new THREE.OrthographicCamera(-1.25,1.25,1.25,-1.25,.1,100) :
      new THREE.PerspectiveCamera(settings.fov,1,.1,100);
    camera.position.fromArray(settings.camera);
    camera.lookAt(0,0,0);
    camera.updateMatrixWorld();
    metadata.carrier = {model, projection:ortho ? 'orthographic' : 'perspective', ...carrier.evidence};
    settings.model = model;
  }
  setModel(settings.model);
  const bg = settings.background;
  let neutral, originalImage;
  function draw(items, sample, count = items.length) {
    const seconds = sample.time ?? settings.time;
    const inputs = cameraInputs(camera,size,seconds);
    if (surface) gl.bindFramebuffer(gl.FRAMEBUFFER,surface);
    clearSurface(gl,bg,size,settings.stencilFixture);
    const states = [];
    let changed;
    for (let i=0;i<count;i++) {
      const active = items[i], {variant,mesh,bindings} = active;
      const values = {...variant.properties,...inputs,...settings.uniforms,...sample.values};
      const state = renderState(gl,variant,values);
      bindings.bind(values);
      const update = seconds !== active.time && carrier.update;
      if (update && !changed) changed = carrier.update(seconds);
      mesh.draw(update ? changed : null);
      active.time = seconds;
      const error = gl.getError();
      if (error || gl.isContextLost()) throw new Error(variant.pass+': WebGL draw failed: '+error);
      states.push({pass:variant.pass,state,implicitZeros:[...bindings.implicit]});
    }
    if (surface) {
      gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER,null);
      gl.blitFramebuffer(0,0,size,size,0,0,size,size,gl.COLOR_BUFFER_BIT,gl.NEAREST);
      gl.bindFramebuffer(gl.READ_FRAMEBUFFER,null);
      if (gl.getError()) throw new Error('Multi-pass color resolve failed');
    }
    return {seconds,states};
  }
  function capture(index) {
    const isOriginal = baseline && index === 0;
    const n = isOriginal ? 0 : index - (baseline ? 1 : 0);
    const sample = samples[n];
    const active = isOriginal ? original : main;
    const {seconds,states} = draw(active,sample);
    const inactive = Object.keys(sample.values).filter(k => !active.some(({variant,bindings}) =>
      bindings.names.includes(k) || Object.values(variant.stateProperties).includes(k)));
    const pixels = new Uint8Array(size*size*4);
    gl.readPixels(0,0,size,size,gl.RGBA,gl.UNSIGNED_BYTE,pixels);
    const error = gl.getError();
    if (error || gl.isContextLost()) throw new Error(`WebGL draw failed: ${error}`);
    let visiblePixels = 0;
    for (let i=0;i<pixels.length;i+=4) {
      if (pixels[i]!==bg[0] || pixels[i+1]!==bg[1] || pixels[i+2]!==bg[2]) visiblePixels++;
    }
    const frame = {label:isOriginal ? 'baseline' : sample.label, time:seconds, values:sample.values,
      inactive, implicitZeros:[...new Set(states.flatMap(s=>s.implicitZeros))], visiblePixels,
      image:renderer.domElement.toDataURL()};
    if (states.length === 1) frame.state = states[0].state;
    else frame.passes = states;
    if (isOriginal) originalImage = pixels;
    else {
      const ref = n === 0 ? originalImage : neutral;
      if (ref) {
        frame.comparedTo = n === 0 ? 'baseline' : samples[0].label;
        frame.expect = n === 0 ? 'same' : sample.expect;
        Object.assign(frame,comparePixels(pixels,ref,size,tolerance));
        const changed = frame.changedPixels > 0;
        if ((frame.expect === 'same' && changed) || (frame.expect === 'changed' && !changed)) frame.failure = 'unexpected_pixel_response';
      }
      if (sample.probes?.length) {
        frame.probes = checkProbes(sample.probes,pixels,size);
        if (frame.probes.some(p=>!p.passed)) frame.failure ??= 'pixel_probe_mismatch';
      }
      if (n === 0) neutral = pixels;
    }
    if (!visiblePixels && (n === 0 || !sample.allowEmpty)) frame.failure = 'target_not_visible';
    return frame;
  }
  return {metadata, capture, setModel, canvas:renderer.domElement,
    redraw:(sample,count) => draw(main,sample,count),
    async replaceTexture(name,spec) {
      for (const {bindings} of main) if (bindings.textures2D.includes(name)) await bindings.replaceTexture(name,spec);
    }};
}
