// Use the compiler's own GLES 3.0 fallback. Never rewrite a lighting expression.
export function link(gl, variant) {
  const program = gl.createProgram();
  for (const [stage, type] of [['vertex', gl.VERTEX_SHADER], ['fragment', gl.FRAGMENT_SHADER]]) {
    const source = variant[stage].replace(/^#define UNITY_SUPPORTS_UNIFORM_LOCATION 1\s*$/m,
      '#define UNITY_SUPPORTS_UNIFORM_LOCATION 0');
    if (!/^#version 300 es\b/.test(source)) throw new Error(`${stage}: WebGL2 needs GLSL ES 300`);
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(`${stage}: ${gl.getShaderInfoLog(shader)}`);
    gl.attachShader(program, shader);
    gl.deleteShader(shader);
  }
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program));
  return program;
}

export function meshInputs(gl, program, geometry, defaults) {
  const attributes = {};
  const constants = [], streams = [];
  const mapping = {POSITION0:'position', NORMAL0:'normal', TANGENT0:'tangent',
    TEXCOORD0:'uv', COLOR0:[1,1,1,1], ...defaults};
  const count = gl.getProgramParameter(program, gl.ACTIVE_ATTRIBUTES);
  for (let i = 0; i < count; i++) {
    const {name, type} = gl.getActiveAttrib(program, i);
    if (![gl.FLOAT, gl.FLOAT_VEC2, gl.FLOAT_VEC3, gl.FLOAT_VEC4].includes(type)) throw new Error(`Unsupported input: ${name}`);
    const location = gl.getAttribLocation(program, name);
    const source = mapping[name.replace(/^in_/, '')];
    attributes[name] = source;
    if (Array.isArray(source)) {
      if (source.length !== 4) throw new Error(`Expected four components for ${name}`);
      constants.push([location, source]);
      continue;
    }
    const attr = geometry.getAttribute(source);
    if (!attr?.isBufferAttribute) throw new Error(`No mesh data for ${name} (${source ?? 'unmapped'})`);
    streams.push({location, source, attr});
  }
  // Validate all active streams before allocating a replacement VAO in the inspector.
  const vao = gl.createVertexArray(), indices = gl.createBuffer();
  gl.bindVertexArray(vao);
  for (const stream of streams) {
    const {attr, location} = stream;
    stream.buffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, stream.buffer);
    gl.bufferData(gl.ARRAY_BUFFER, attr.array, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(location);
    gl.vertexAttribPointer(location, attr.itemSize, gl.FLOAT, false, 0, 0);
  }
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, indices);
  gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, geometry.index.array, gl.STATIC_DRAW);
  return {attributes, dispose() {
    gl.deleteVertexArray(vao);
    gl.deleteBuffer(indices);
    for (const stream of streams) gl.deleteBuffer(stream.buffer);
  }, draw(changed) {
    if (changed) for (const {source, buffer, attr} of streams) {
      if (!changed.includes(source)) continue;
      gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, attr.array);
    }
    gl.bindVertexArray(vao);
    for (const [index, value] of constants) gl.vertexAttrib4fv(index, value);
    gl.drawElements(gl.TRIANGLES, geometry.index.count,
      geometry.index.array instanceof Uint32Array ? gl.UNSIGNED_INT : gl.UNSIGNED_SHORT, 0);
  }};
}

const colors = {white: [255,255,255,255], black: [0,0,0,255], gray: [128,128,128,255],
  grey: [128,128,128,255], bump: [128,128,255,128], red: [255,0,0,255]};

async function makeTexture(gl, target, spec, name) {
  const source = typeof spec === 'string' && !spec.startsWith('data:') ? colors[spec] : spec;
  let width = 1, height = 1;
  let img;
  if (typeof source === 'string' && source.startsWith('data:image/') && target === gl.TEXTURE_2D) {
    img = new Image();
    img.src = source;
    await img.decode();
    width = img.naturalWidth;
    height = img.naturalHeight;
    if (Math.max(width, height) > gl.getParameter(gl.MAX_TEXTURE_SIZE)) throw new Error(`${name}: 贴图尺寸超出 GPU 限制`);
  } else if (!Array.isArray(source) || source.length !== 4 || source.some(v => !Number.isInteger(v) || v < 0 || v > 255)) {
    throw new Error(`Unsupported texture ${name}; supply RGBA8 or a local 2D image`);
  }
  const texture = gl.createTexture();
  gl.bindTexture(target, texture);
  if (img) {
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
    gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE);
    gl.texImage2D(target, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img);
  } else {
    const data = new Uint8Array(source);
    const faces = target === gl.TEXTURE_CUBE_MAP ? 6 : 1;
    for (let i = 0; i < faces; i++) gl.texImage2D(faces === 6 ? gl.TEXTURE_CUBE_MAP_POSITIVE_X + i : target,
      0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, data);
  }
  gl.texParameteri(target, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
  gl.generateMipmap(target);
  const error = gl.getError();
  if (error) {
    gl.deleteTexture(texture);
    throw new Error(`${name}: WebGL texture upload failed (${error})`);
  }
  return {texture, texelSize:[1/width, 1/height, width, height]};
}

export async function reflect(gl, program, textures) {
  const types = new Map();
  for (const [family, suffix, array] of [['FLOAT','f',Float32Array], ['INT','i',Int32Array],
    ['BOOL','i',Int32Array], ['UNSIGNED_INT','ui',Uint32Array]]) {
    for (let n = 1; n <= 4; n++) types.set(gl[n === 1 ? family : `${family}_VEC${n}`],
      {width:n, array, setter:`uniform${n}${suffix}v`});
  }
  for (let n = 2; n <= 4; n++) types.set(gl[`FLOAT_MAT${n}`],
    {width:n*n, columns:n, array:Float32Array, setter:`uniformMatrix${n}fv`});
  const blocks = [];
  for (let i = 0; i < gl.getProgramParameter(program, gl.ACTIVE_UNIFORM_BLOCKS); i++) {
    const buffer = gl.createBuffer();
    const data = new ArrayBuffer(gl.getActiveUniformBlockParameter(program, i, gl.UNIFORM_BLOCK_DATA_SIZE));
    gl.uniformBlockBinding(program, i, i);
    blocks.push({buffer, data, name:gl.getActiveUniformBlockName(program, i)});
  }
  const ids = Array.from({length:gl.getProgramParameter(program, gl.ACTIVE_UNIFORMS)}, (_, i) => i);
  const query = param => gl.getActiveUniforms(program, ids, param);
  const blockIds = query(gl.UNIFORM_BLOCK_INDEX), offsets = query(gl.UNIFORM_OFFSET);
  const strides = query(gl.UNIFORM_ARRAY_STRIDE), matrices = query(gl.UNIFORM_MATRIX_STRIDE);
  const rowMajor = query(gl.UNIFORM_IS_ROW_MAJOR);
  const slots = [], samplers = [], implicit = new Set(), defaults = Object.create(null);
  const fallbackTextures = {};
  for (const i of ids) {
    const info = gl.getActiveUniform(program, i);
    const name = info.name.replace(/\[0\]$/, '');
    const location = gl.getUniformLocation(program, info.name);
    if (info.type === gl.SAMPLER_2D || info.type === gl.SAMPLER_CUBE) {
      if (info.size !== 1) throw new Error(`Unsupported sampler array ${name}`);
      const target = info.type === gl.SAMPLER_2D ? gl.TEXTURE_2D : gl.TEXTURE_CUBE_MAP;
      const spec = textures[name];
      if (spec === undefined || spec === '') fallbackTextures[name] = target === gl.TEXTURE_CUBE_MAP ? 'black' : 'white';
      const {texture, texelSize} = await makeTexture(gl, target, fallbackTextures[name] ?? spec, name);
      defaults[`${name}_TexelSize`] = texelSize;
      samplers.push({name, location, texture, target});
      continue;
    }
    const type = types.get(info.type);
    if (!type || rowMajor[i]) throw new Error(`Unsupported uniform ${name} (type ${info.type})`);
    const block = blocks[blockIds[i]];
    const view = block && new type.array(block.data, offsets[i]);
    slots.push({name, size:info.size, location, view, type, stride:strides[i]/4, matrixStride:matrices[i]/4});
  }
  return {names:slots.map(s=>s.name), blocks:blocks.map(b=>b.name), samplers:samplers.map(s=>s.name), implicit,
    fallbackTextures, textures2D:samplers.filter(s => s.target === gl.TEXTURE_2D).map(s => s.name),
    async replaceTexture(name, spec) {
      const slot = samplers.find(s => s.name === name && s.target === gl.TEXTURE_2D);
      if (!slot) throw new Error(`Not a 2D sampler: ${name}`);
      const next = await makeTexture(gl, slot.target, spec, name);
      gl.deleteTexture(slot.texture);
      slot.texture = next.texture;
      defaults[`${name}_TexelSize`] = next.texelSize;
    },
    bind(values) {
      gl.useProgram(program);
      for (const {name, size, location, view, type, stride, matrixStride} of slots) {
        let value = values[name] ?? defaults[name];
        if (value === undefined) {
          if (name.endsWith('_ST')) value = [1,1,0,0];
          else {
            implicit.add(name);
            value = new Array(size * type.width).fill(0);
          }
        }
        const data = typeof value === 'number' ? [value] : value;
        const length = size * type.width;
        if (!Array.isArray(data) || data.length < length || !data.every(Number.isFinite)) throw new Error(`${name} needs ${length} finite components`);
        const vector = data.length === length ? data : data.slice(0, length);
        if (!view) {
          if (type.columns) gl[type.setter](location, false, vector);
          else gl[type.setter](location, vector);
        } else {
          // std140 arrays and mat2/mat3 columns can have padding. Always use reflected byte strides.
          const cols = type.columns ?? 1, rows = type.width / cols;
          for (let a = 0; a < size; a++) for (let c = 0; c < cols; c++) for (let r = 0; r < rows; r++) {
            view[a*stride + c*matrixStride + r] = vector[a*type.width + c*rows + r];
          }
        }
      }
      blocks.forEach(({buffer, data}, i) => {
        gl.bindBuffer(gl.UNIFORM_BUFFER, buffer);
        gl.bufferData(gl.UNIFORM_BUFFER, data, gl.DYNAMIC_DRAW);
        gl.bindBufferBase(gl.UNIFORM_BUFFER, i, buffer);
      });
      samplers.forEach(({texture, target, location}, i) => {
        gl.activeTexture(gl.TEXTURE0 + i);
        gl.bindTexture(target, texture);
        gl.uniform1i(location, i);
      });
    }
  };
}
