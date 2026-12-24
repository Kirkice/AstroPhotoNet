import * as THREE from './three.module.js';

function stream(geometry, name, width) {
  const data = new Float32Array(geometry.attributes.position.count * width);
  const attribute = new THREE.BufferAttribute(data, width);
  geometry.setAttribute(name, attribute);
  return attribute;
}

function carrier(geometry, source, limitations, attributes = {}, update) {
  if (update) update(0);
  if (!geometry.attributes.tangent) geometry.computeTangents();
  const evidence = {synthetic:true, source, limitations, vertices:geometry.attributes.position.count,
    triangles:geometry.index.count / 3, dynamic:Boolean(update)};
  return {geometry, attributes, evidence, update};
}

function particles() {
  const colors = [[1,.35,.15,1], [.3,.8,1,.85], [.7,.4,1,.75], [.4,1,.55,.95]];
  const geometry = new THREE.BufferGeometry();
  const position = new THREE.BufferAttribute(new Float32Array(colors.length * 4 * 3), 3);
  geometry.setAttribute('position', position);
  const normal = stream(geometry, 'normal', 3), uv = stream(geometry, 'uv', 2);
  const color = stream(geometry, 'color', 4), custom = stream(geometry, 'custom', 4);
  const indices = [];
  for (let p = 0; p < colors.length; p++) {
    const first = p * 4;
    indices.push(first, first+1, first+2, first+2, first+1, first+3);
    for (let j = 0; j < 4; j++) {
      const i = first + j, u = j % 2, v = j >> 1;
      normal.setXYZ(i, 0, 0, 1);
      uv.setXY(i, ((p % 2) + u) / 2, ((p >> 1) + v) / 2);
      color.setXYZW(i, ...colors[p]);
      custom.setXYZW(i, u, v, 0, (p + .5) / colors.length);
    }
  }
  geometry.setIndex(indices);
  const changed = ['position', 'custom'];
  function update(seconds) {
    for (let p = 0; p < colors.length; p++) {
      const t = seconds / 4 + p / colors.length;
      const angle = 2 * Math.PI * (t - Math.floor(t));
      const x = (p % 2 - .5) + .09 * Math.cos(angle);
      const y = (p >> 1) - .5 + .11 * Math.sin(angle);
      const size = .8 + .09 * Math.sin(angle);
      for (let i = p * 4; i < p * 4 + 4; i++) {
        position.setXYZ(i, x + (custom.getX(i)-.5)*size, y + (custom.getY(i)-.5)*size, 0);
        custom.setZ(i, t - Math.floor(t));
      }
    }
    return changed;
  }
  return carrier(geometry, 'Four animated XY billboards, 2x2 atlas UVs, RGBA and custom (local U, local V, phase, seed)',
    ['Faces the default +Z camera only', 'No ParticleSystem simulation, sorting or instancing'],
    {COLOR0:'color', TEXCOORD1:'custom'}, update);
}

function ribbon(trail) {
  const geometry = new THREE.PlaneGeometry(2, 1, 96, 1);
  const {position, uv} = geometry.attributes;
  const color = stream(geometry, 'color', 4);
  for (let i = 0; i < position.count; i++) {
    const u = uv.getX(i), x = 2*u - 1;
    const y = trail ? .37 * Math.sin(Math.PI*x) : .43 - .89*x*x;
    const slope = trail ? .37 * Math.PI * Math.cos(Math.PI*x) : -1.78*x;
    const width = trail ? .055 + .31*u : .16 + .15*(1-x*x);
    const offset = (uv.getY(i)-.5) * width / Math.hypot(1, slope);
    position.setXYZ(i, x - slope*offset, y + offset, 0);
    color.setXYZW(i, .25 + .75*u, .85 - .4*u, 1 - .7*u, trail ? .1 + .9*u : 1);
  }
  return carrier(geometry, trail ? 'Tapered sine trail with fading tail' : 'Variable-width parabolic line',
    ['Static XY ribbon, UV by path parameter, no Unity renderer history, joins or caps'], {COLOR0:'color'});
}

function skinned() {
  const geometry = new THREE.PlaneGeometry(2, .58, 64, 1);
  const {position, uv} = geometry.attributes;
  const weights = stream(geometry, 'skinWeight', 4), indices = stream(geometry, 'skinIndex', 4);
  for (let i = 0; i < position.count; i++) {
    const w = THREE.MathUtils.smoothstep(uv.getX(i), .3, .7);
    weights.setXYZW(i, 1-w, w, 0, 0);
    indices.setXYZW(i, 0, 1, 0, 0);
  }
  const changed = ['position', 'tangent'];
  function update(seconds) {
    // The root stays fixed. Blend the child's hinge rotation from bind coordinates every frame.
    const angle = .85 * Math.sin(seconds * 1.6), c = Math.cos(angle), s = Math.sin(angle);
    for (let i = 0; i < position.count; i++) {
      const x = 2*uv.getX(i)-1, y = .58*(uv.getY(i)-.5);
      const a = weights.getX(i) + weights.getY(i)*c, b = weights.getY(i)*s;
      position.setXYZ(i, a*x - b*y, b*x + a*y, 0);
    }
    geometry.computeTangents();
    return changed;
  }
  return carrier(geometry, 'CPU two-bone linear blend skinning of an XY strip around a Z hinge',
    ['Positions already deformed; no GPU bone palette or Animator', 'Bone indices are float inputs only'],
    {BLENDWEIGHT0:'skinWeight', BLENDINDICES0:'skinIndex'}, update);
}

function terrain() {
  const geometry = new THREE.PlaneGeometry(1.92, 2, 64, 64);
  const {position, uv} = geometry.attributes;
  const uv1 = stream(geometry, 'uv1', 2);
  for (let i = 0; i < position.count; i++) {
    const x = position.getX(i), y = position.getY(i);
    position.setZ(i, .16*Math.sin(4*x + y)*Math.cos(3*y) + .09*y);
    uv1.setXY(i, .05 + .9*uv.getX(i), .05 + .9*uv.getY(i));
  }
  geometry.computeVertexNormals();
  geometry.rotateX(-.72);
  return carrier(geometry, 'Tilted procedural height field with slope normals and inset secondary UVs',
    ['No TerrainData, splat maps, LOD or baked lightmap'], {TEXCOORD1:'uv1'});
}

function canvasQuad(ui) {
  const geometry = ui ? new THREE.PlaneGeometry(2, 1.4, 3, 3) : new THREE.PlaneGeometry(1.8, 1.8);
  const {position, uv} = geometry.attributes;
  const color = stream(geometry, 'color', 4);
  const border = [0, .25, .75, 1], xs = [-1,-.8,.8,1], ys = [-.7,-.5,.5,.7];
  for (let i = 0; i < position.count; i++) {
    if (ui) {
      const col = i % 4, row = 3 - (i >> 2);
      position.setXYZ(i, xs[col], ys[row], 0);
      uv.setXY(i, border[col], border[row]);
    } else {
      uv.setXY(i, .25 + .5*uv.getX(i), .25 + .5*uv.getY(i));
    }
    color.setXYZW(i, 1, 1, 1, 1);
  }
  return carrier(geometry, ui ? 'Nine-slice grid with fixed borders' : 'Sprite quad with central atlas UVs [0.25, 0.75]',
    ui ? ['No Canvas layout, clipping or mask hierarchy'] : ['No packed rotation, tight mesh or SpriteRenderer sorting'],
    {COLOR0:'color'});
}

export function createCarrier(model) {
  let geometry;
  switch (model) {
    case 'sphere': geometry = new THREE.SphereGeometry(1,96,64); break;
    case 'cube': geometry = new THREE.BoxGeometry(1.45,1.45,1.45); break;
    case 'plane': geometry = new THREE.PlaneGeometry(2,2); break;
    case 'cylinder': geometry = new THREE.CylinderGeometry(.78,.78,1.65,64); break;
    case 'particle': return particles();
    case 'trail': case 'line': return ribbon(model === 'trail');
    case 'skinned': return skinned();
    case 'terrain': return terrain();
    case 'ui': case 'sprite': return canvasQuad(model === 'ui');
    default: throw new Error(`Unsupported preview carrier: ${model}`);
  }
  return carrier(geometry, `Three.js ${geometry.type}`, ['Procedural primitive, not a Unity mesh asset']);
}
