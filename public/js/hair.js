// Multi-View Photo-Textured 3D Hair Shell + 40,000 Gabor-Traced 3D Micro-Strands (WebGL 2)
//   - Subpass A: Opaque Hair Shell Core (depthMask=true) -> rock-solid 3D occlusion
//   - Subpass B: Feathered Hair Shell Edge (depthMask=false) -> melts into 4K UV scalp/hairline/nape
//   - Subpass C: 40,000 RK2 Gabor-Aligned 3D Micro-Strands (sub-pixel AA coverage clamping)
//   - Shading:   Energy-conserving photographic albedo + 2K micro-strand normal relief
//                + subtle dual-lobe Marschner / Kajiya-Kay anisotropic hair sheen
//   - Rigging:   GPU 2-joint hierarchical LBS (neck + head) + subtle damped tip inertia

function compileHairShader(gl, type, src) {
  const sh = gl.createShader(type);
  gl.shaderSource(sh, src);
  gl.compileShader(sh);
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
    const log = gl.getShaderInfoLog(sh);
    gl.deleteShader(sh);
    throw new Error(`Hair shader compile error:\n${log}`);
  }
  return sh;
}

function createHairProgram(gl, vsSrc, fsSrc) {
  const prog = gl.createProgram();
  const vs = compileHairShader(gl, gl.VERTEX_SHADER, vsSrc);
  const fs = compileHairShader(gl, gl.FRAGMENT_SHADER, fsSrc);
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    throw new Error(`Hair program link error:\n${gl.getProgramInfoLog(prog)}`);
  }
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  return prog;
}

// ---------- SHADER A/B: PHOTO-TEXTURED 3D HAIR SHELL (SCALP-ANCHORED) ----------
const SHELL_VS = `#version 300 es
precision highp float;

layout(location = 0) in vec3 a_off;       // rest offset from weighted 4-vertex scalp centroid
layout(location = 1) in vec3 a_norm;
layout(location = 2) in vec3 a_tang;
layout(location = 3) in vec2 a_uv;
layout(location = 4) in vec3 a_meta;      // x=wHead, y=alpha, z=tipFactor
layout(location = 5) in vec4 a_anchorIdx; // 4 GNM scalp anchor vertex indices
layout(location = 6) in vec4 a_anchorW;   // normalized Gaussian weights

uniform mat4 u_view;
uniform mat4 u_proj;
uniform mat3 u_Rneck;
uniform mat3 u_Rhead;
uniform sampler2D u_vertPosTex;

out vec3 v_worldPos;
out vec3 v_norm;
out vec3 v_tang;
out vec2 v_uv;
out float v_alpha;
out float v_tip;

vec3 fetchVert(float idF) {
  int id = int(idF + 0.5);
  return texelFetch(u_vertPosTex, ivec2(id & 255, id >> 8), 0).xyz;
}

void main() {
  float wH = a_meta.x;
  float wN = 1.0 - wH;
  float tip = a_meta.z;

  vec4 w = a_anchorW;
  w /= max(w.x + w.y + w.z + w.w, 1e-5);
  vec3 cLive = w.x * fetchVert(a_anchorIdx.x)
             + w.y * fetchVert(a_anchorIdx.y)
             + w.z * fetchVert(a_anchorIdx.z)
             + w.w * fetchVert(a_anchorIdx.w);

  vec3 rotOff = wN * (u_Rneck * a_off) + wH * (u_Rhead * a_off);
  vec3 worldPos = cLive + rotOff;

  vec3 nW = wN * (u_Rneck * a_norm) + wH * (u_Rhead * a_norm);
  vec3 tW = wN * (u_Rneck * a_tang) + wH * (u_Rhead * a_tang);

  v_worldPos = worldPos;
  v_norm = normalize(nW);
  v_tang = normalize(tW);
  v_uv = a_uv;
  v_alpha = a_meta.y;
  v_tip = tip;

  gl_Position = u_proj * u_view * vec4(worldPos, 1.0);
}`;

const SHELL_FS = `#version 300 es
precision highp float;

in vec3 v_worldPos;
in vec3 v_norm;
in vec3 v_tang;
in vec2 v_uv;
in float v_alpha;
in float v_tip;

uniform sampler2D u_texAlbedo;
uniform sampler2D u_texNormal;
uniform vec3 u_camPos;
uniform int u_pass; // 0=opaque core, 1=feathered transition edge

out vec4 fragColor;

mat3 computeTBN(vec3 N, vec3 p, vec2 uv) {
  vec3 dp1 = dFdx(p);
  vec3 dp2 = dFdy(p);
  vec2 duv1 = dFdx(uv);
  vec2 duv2 = dFdy(uv);
  vec3 dp2perp = cross(dp2, N);
  vec3 dp1perp = cross(N, dp1);
  vec3 T = dp2perp * duv1.x + dp1perp * duv2.x;
  vec3 B = dp2perp * duv1.y + dp1perp * duv2.y;
  float invmax = inversesqrt(max(dot(T, T), dot(B, B)) + 1e-8);
  return mat3(T * invmax, B * invmax, N);
}

float strandSpec(vec3 T, vec3 H, float power) {
  float td = dot(T, H);
  return pow(sqrt(max(0.0, 1.0 - td * td)), power);
}

void main() {
  if (u_pass == 0) {
    if (v_alpha < 0.80) discard;
  } else {
    if (v_alpha < 0.025 || v_alpha > 0.88) discard;
  }

  // Crisp 2K photographic hair sampling + subtle CAS micro-sharpening (matches 4K skin!)
  vec3 baseCol = texture(u_texAlbedo, v_uv, -0.35).rgb;
  vec2 px = vec2(1.0 / 2048.0);
  vec3 cN = texture(u_texAlbedo, v_uv + vec2(0.0, -px.y), -0.35).rgb;
  vec3 cS = texture(u_texAlbedo, v_uv + vec2(0.0,  px.y), -0.35).rgb;
  vec3 cE = texture(u_texAlbedo, v_uv + vec2( px.x, 0.0), -0.35).rgb;
  vec3 cW = texture(u_texAlbedo, v_uv + vec2(-px.x, 0.0), -0.35).rgb;
  vec3 avg4 = 0.25 * (cN + cS + cE + cW);
  vec3 mn = min(baseCol, min(min(cN, cS), min(cE, cW)));
  vec3 mx = max(baseCol, max(max(cN, cS), max(cE, cW)));
  vec3 col = clamp(baseCol + (baseCol - avg4) * 0.42, mn * 0.90, mx * 1.06);

  vec3 N = normalize(v_norm);
  if (!gl_FrontFacing) N = -N;
  vec3 V = normalize(u_camPos - v_worldPos);

  // Energy-conserving micro-strand tangent-space normal relief (preserves exact mv_4k exposure!)
  mat3 TBN = computeTBN(N, v_worldPos, v_uv);
  vec3 mapN = texture(u_texNormal, v_uv, -0.35).xyz * 2.0 - 1.0;
  vec3 Np = normalize(TBN * normalize(vec3(mapN.xy * 0.95, max(mapN.z, 0.22))));

  vec3 Lkey  = normalize(vec3(0.32, 0.66, 0.68));
  vec3 Lfill = normalize(vec3(-0.56, 0.34, 0.52));
  vec3 Lrim  = normalize(vec3(0.08, 0.45, -0.88));

  float dBase = max(dot(N, Lkey), 0.0);
  float dStrand = max(dot(Np, Lkey), 0.0);
  float relief = 1.0 + clamp((dStrand - dBase) * 0.55, -0.14, 0.14);
  col *= relief;

  // Subtle view-dependent silky sheen driven by EXACT Gabor-triangulated 3D tangent!
  vec3 T = normalize(v_tang);
  vec3 T_R   = normalize(T - Np * 0.07);
  vec3 T_TRT = normalize(T + Np * 0.12);
  vec3 Hkey  = normalize(Lkey + V);
  vec3 Hfill = normalize(Lfill + V);
  vec3 Hrim  = normalize(Lrim + V);

  float atten = smoothstep(-0.25, 0.50, dot(N, Lkey));
  float specR   = strandSpec(T_R,   Hkey,  82.0) * atten * 0.085;
  float specTRT = strandSpec(T_TRT, Hkey,  24.0) * atten * 0.048;
  float specF   = strandSpec(T_R,   Hfill, 60.0) * 0.025;
  float rim     = strandSpec(T_TRT, Hrim,  28.0) * (1.0 - max(dot(N, V), 0.0)) * 0.060;

  vec3 sheenR = mix(col * 2.2 + vec3(0.14, 0.10, 0.08), vec3(1.0, 0.96, 0.91), 0.45);
  vec3 sheenTRT = mix(col * 2.6 + vec3(0.18, 0.10, 0.06), vec3(0.90, 0.68, 0.50), 0.40);
  col += sheenR * (specR + specF) + sheenTRT * (specTRT + rim);

  float outA = (u_pass == 0) ? 1.0 : smoothstep(0.025, 0.85, v_alpha);
  fragColor = vec4(clamp(col, 0.0, 1.0), outA);
}`;

// ---------- SHADER C: 40,000 GABOR-TRACED 3D MICRO-STRANDS (SCALP-ANCHORED) ----------
const STRAND_VS = `#version 300 es
precision highp float;

layout(location = 0) in vec3 a_off;       // rest offset from weighted 4-vertex scalp centroid
layout(location = 1) in vec3 a_tan;
layout(location = 2) in vec3 a_rgb;
layout(location = 3) in vec4 a_meta;      // x=width_m, y=side(-1/+1), z=t_along(0..1), w=ao
layout(location = 4) in vec2 a_lbs;       // x=wHead, y=kind (0=edge, 1=surf, 2=fly)
layout(location = 5) in vec4 a_anchorIdx; // 4 GNM scalp anchor vertex indices
layout(location = 6) in vec4 a_anchorW;   // normalized Gaussian weights

uniform mat4 u_view;
uniform mat4 u_proj;
uniform vec3 u_camPos;
uniform vec2 u_viewport;
uniform mat3 u_Rneck;
uniform mat3 u_Rhead;
uniform sampler2D u_vertPosTex;

out vec3 v_worldPos;
out vec3 v_tang;
out vec3 v_col;
out float v_side;
out float v_t;
out float v_ao;
out float v_kind;
out float v_cov;

vec3 fetchVert(float idF) {
  int id = int(idF + 0.5);
  return texelFetch(u_vertPosTex, ivec2(id & 255, id >> 8), 0).xyz;
}

void main() {
  float wH = a_lbs.x;
  float wN = 1.0 - wH;
  float tAlong = a_meta.z;

  vec4 w = a_anchorW;
  w /= max(w.x + w.y + w.z + w.w, 1e-5);
  vec3 cLive = w.x * fetchVert(a_anchorIdx.x)
             + w.y * fetchVert(a_anchorIdx.y)
             + w.z * fetchVert(a_anchorIdx.z)
             + w.w * fetchVert(a_anchorIdx.w);

  vec3 rotOff = wN * (u_Rneck * a_off) + wH * (u_Rhead * a_off);
  vec3 worldPos = cLive + rotOff;

  vec3 T = normalize(wN * (u_Rneck * a_tan) + wH * (u_Rhead * a_tan));
  vec3 V = normalize(u_camPos - worldPos);
  vec3 right = normalize(cross(T, V) + vec3(1e-5, 0.0, 0.0));

  float wBase = a_meta.x * (1.0 - 0.56 * pow(tAlong, 1.45));
  vec4 pView = u_view * vec4(worldPos, 1.0);
  float dist = max(-pView.z, 0.08);
  float pxToWorld = (2.0 * dist) / max(u_proj[1][1] * u_viewport.y, 1.0);
  float rawPx = wBase / max(pxToWorld, 1e-6);
  float minPx = (a_lbs.y > 1.5) ? 1.00 : 1.08;
  float finalW = max(wBase, minPx * pxToWorld);
  float cov = clamp(rawPx / minPx, 0.24, 1.0);

  worldPos += right * (a_meta.y * 0.5 * finalW);

  v_worldPos = worldPos;
  v_tang = T;
  v_col = a_rgb;
  v_side = a_meta.y;
  v_t = tAlong;
  v_ao = a_meta.w;
  v_kind = a_lbs.y;
  v_cov = cov;

  gl_Position = u_proj * u_view * vec4(worldPos, 1.0);
}`;

const STRAND_FS = `#version 300 es
precision highp float;

in vec3 v_worldPos;
in vec3 v_tang;
in vec3 v_col;
in float v_side;
in float v_t;
in float v_ao;
in float v_kind;
in float v_cov;

uniform vec3 u_camPos;
uniform vec3 u_headCenter;
uniform float u_headRadius;

out vec4 fragColor;

float strandSpec(vec3 T, vec3 H, float p) {
  float td = dot(T, H);
  return pow(sqrt(max(0.0, 1.0 - td * td)), p);
}

void main() {
  float edge = 1.0 - v_side * v_side;
  if (edge <= 0.0) discard;
  float prof = pow(edge, 0.72);

  float rootFade = smoothstep(0.0, 0.14, v_t);
  float tipFade  = smoothstep(1.0, 0.62, v_t);
  // Subtle translucent fiber blending harmonizes smoothly over photo-baked Hair Shell!
  float kindAlpha = (v_kind > 1.5) ? 0.42 : ((v_kind < 0.5) ? 0.62 : 0.48);
  float alpha = prof * rootFade * tipFade * v_cov * kindAlpha;
  if (alpha < 0.020) discard;

  vec3 T = normalize(v_tang);
  vec3 V = normalize(u_camPos - v_worldPos);
  vec3 N = normalize(v_worldPos - u_headCenter);

  vec3 Lkey  = normalize(vec3(0.32, 0.66, 0.68));
  vec3 Lrim  = normalize(vec3(0.08, 0.45, -0.88));
  vec3 T_R   = normalize(T - N * 0.07);
  vec3 T_TRT = normalize(T + N * 0.13);
  vec3 Hkey  = normalize(Lkey + V);
  vec3 Hrim  = normalize(Lrim + V);

  float atten = smoothstep(-0.30, 0.50, dot(N, Lkey));
  float specR   = strandSpec(T_R,   Hkey, 108.0) * atten * 0.16;
  float specTRT = strandSpec(T_TRT, Hkey,  28.0) * atten * 0.09;
  float specRim = strandSpec(T_TRT, Hrim,  26.0) * (1.0 - max(dot(N, V), 0.0)) * 0.11;

  vec3 col = v_col * mix(0.86, 1.12, v_ao);
  vec3 tintTRT = mix(v_col * 2.4 + vec3(0.14, 0.08, 0.05), vec3(0.92, 0.68, 0.48), 0.45);
  col += vec3(0.98, 0.94, 0.88) * specR + tintTRT * (specTRT + specRim);

  fragColor = vec4(clamp(col, 0.0, 1.0), alpha);
}`;

function createTextureFromBmp(gl, bmp, anisoExt, maxAniso) {
  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, bmp);
  gl.generateMipmap(gl.TEXTURE_2D);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  if (anisoExt) {
    gl.texParameterf(gl.TEXTURE_2D, anisoExt.TEXTURE_MAX_ANISOTROPY_EXT, Math.min(16, maxAniso));
  }
  return tex;
}

export class FineHairGroom {
  constructor(gl, meta, binBuf, albedoBmp, normalBmp, anisoExt, maxAniso) {
    this.gl = gl;
    this.meta = meta;
    this.headCenter = Float32Array.from(meta.headCenter || [0, 0.055, -0.012]);
    this.headRadius = Number(meta.headRadius || 0.088);

    this.shellProg = createHairProgram(gl, SHELL_VS, SHELL_FS);
    this.strandProg = createHairProgram(gl, STRAND_VS, STRAND_FS);
    this._cacheUniforms();

    this.texAlbedo = createTextureFromBmp(gl, albedoBmp, anisoExt, maxAniso);
    this.texNormal = createTextureFromBmp(gl, normalBmp, anisoExt, maxAniso);

    this._initShellBuffers(meta, binBuf);
    this._initStrandBuffers(meta, binBuf);
  }

  static async load(gl, cacheBust = '12', anisoExt = null, maxAniso = 1) {
    const q = `?v=${cacheBust}`;
    const [metaRes, binRes] = await Promise.all([
      fetch(`/assets/hair_meta.json${q}`),
      fetch(`/assets/hair_groom.bin${q}`),
    ]);
    if (!metaRes.ok || !binRes.ok) {
      throw new Error('Could not load MV hair groom assets.');
    }
    const meta = await metaRes.json();
    const binBuf = await binRes.arrayBuffer();
    const [albRes, nrmRes] = await Promise.all([
      fetch(`${meta.textures.shellAlbedo}${q}`),
      fetch(`${meta.textures.shellNormal}${q}`),
    ]);
    if (!albRes.ok || !nrmRes.ok) {
      throw new Error('Could not load MV hair shell textures.');
    }
    const [albBmp, nrmBmp] = await Promise.all([
      albRes.blob().then(b => createImageBitmap(b)),
      nrmRes.blob().then(b => createImageBitmap(b)),
    ]);
    return new FineHairGroom(gl, meta, binBuf, albBmp, nrmBmp, anisoExt, maxAniso);
  }

  _cacheUniforms() {
    const gl = this.gl;
    const getLocs = (prog, names) => {
      const m = {};
      for (const n of names) m[n] = gl.getUniformLocation(prog, n);
      return m;
    };
    this.uShell = getLocs(this.shellProg, [
      'u_view', 'u_proj', 'u_Rneck', 'u_Rhead', 'u_vertPosTex',
      'u_texAlbedo', 'u_texNormal', 'u_camPos', 'u_pass',
    ]);
    this.uStrand = getLocs(this.strandProg, [
      'u_view', 'u_proj', 'u_camPos', 'u_viewport',
      'u_Rneck', 'u_Rhead', 'u_vertPosTex',
      'u_headCenter', 'u_headRadius',
    ]);
  }

  _initShellBuffers(meta, binBuf) {
    const gl = this.gl;
    const slice = (name, Ctor) => {
      const info = meta.layout[name];
      return new Ctor(binBuf, info.offset, info.byteLength / Ctor.BYTES_PER_ELEMENT);
    };
    const off = slice('shellOffset', Float32Array);
    const nrm = slice('shellNorm', Float32Array);
    const tan = slice('shellTang', Float32Array);
    const uv = slice('shellUv', Float32Array);
    const smeta = slice('shellMeta', Float32Array);
    const ancIdxU16 = slice('shellAnchorIdx', Uint16Array);
    const ancIdxF32 = Float32Array.from(ancIdxU16);
    const ancW = slice('shellAnchorW', Uint8Array);
    const idx = slice('shellIdx', Uint32Array);

    this.shellIndexCount = idx.length;
    this.shellVao = gl.createVertexArray();
    gl.bindVertexArray(this.shellVao);

    const makeVbo = (loc, data, size, type = gl.FLOAT, normalized = false) => {
      const b = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, b);
      gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, size, type, normalized, 0, 0);
    };
    makeVbo(0, off, 3);
    makeVbo(1, nrm, 3);
    makeVbo(2, tan, 3);
    makeVbo(3, uv, 2);
    makeVbo(4, smeta, 3);
    makeVbo(5, ancIdxF32, 4);
    makeVbo(6, ancW, 4, gl.UNSIGNED_BYTE, true);

    const ebo = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ebo);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, idx, gl.STATIC_DRAW);
    gl.bindVertexArray(null);
  }

  _initStrandBuffers(meta, binBuf) {
    const gl = this.gl;
    const slice = (name, Ctor) => {
      const info = meta.layout[name];
      return new Ctor(binBuf, info.offset, info.byteLength / Ctor.BYTES_PER_ELEMENT);
    };
    const S = meta.numStrands;
    const P = meta.strandPoints;
    const posI16 = slice('strandPos', Int16Array);
    const tanI8 = slice('strandTan', Int8Array);
    const rgbU8 = slice('strandRgb', Uint8Array);
    const attrU8 = slice('strandAttr', Uint8Array);
    const stAncIdxU16 = slice('strandAnchorIdx', Uint16Array);
    const stAncWU8 = slice('strandAnchorW', Uint8Array);
    const stAncC0 = slice('strandAnchorC0', Float32Array);
    const bmin = meta.strandBboxMin;
    const bmax = meta.strandBboxMax;
    const sx = (bmax[0] - bmin[0]) * 0.5 / 32767.0;
    const sy = (bmax[1] - bmin[1]) * 0.5 / 32767.0;
    const sz = (bmax[2] - bmin[2]) * 0.5 / 32767.0;
    const mx = (bmax[0] + bmin[0]) * 0.5;
    const my = (bmax[1] + bmin[1]) * 0.5;
    const mz = (bmax[2] + bmin[2]) * 0.5;

    const totalVerts = S * P * 2;
    const totalTris = S * (P - 1) * 2;
    const vOff = new Float32Array(totalVerts * 3);
    const vTan = new Float32Array(totalVerts * 3);
    const vRgb = new Uint8Array(totalVerts * 3);
    const vMeta = new Float32Array(totalVerts * 4);
    const vLbs = new Float32Array(totalVerts * 2);
    const vAncIdx = new Float32Array(totalVerts * 4);
    const vAncW = new Uint8Array(totalVerts * 4);
    const indices = new Uint32Array(totalTris * 3);

    const invP = 1.0 / (P - 1);
    let ip = 0;
    for (let s = 0; s < S; s++) {
      const s3 = s * 3, s4 = s * 4;
      const r = rgbU8[s3], g = rgbU8[s3 + 1], b = rgbU8[s3 + 2];
      const widthM = (attrU8[s4] / 255.0) * 0.001;
      const ao = attrU8[s4 + 1] / 255.0;
      const wHead = attrU8[s4 + 2] / 255.0;
      const kind = attrU8[s4 + 3];
      const c0x = stAncC0[s3], c0y = stAncC0[s3 + 1], c0z = stAncC0[s3 + 2];
      const a0 = stAncIdxU16[s4], a1 = stAncIdxU16[s4 + 1], a2 = stAncIdxU16[s4 + 2], a3 = stAncIdxU16[s4 + 3];
      const aw0 = stAncWU8[s4], aw1 = stAncWU8[s4 + 1], aw2 = stAncWU8[s4 + 2], aw3 = stAncWU8[s4 + 3];

      const vBase = s * P * 2;
      for (let p = 0; p < P; p++) {
        const src3 = (s * P + p) * 3;
        const ox = (mx + posI16[src3] * sx) - c0x;
        const oy = (my + posI16[src3 + 1] * sy) - c0y;
        const oz = (mz + posI16[src3 + 2] * sz) - c0z;
        const tx = tanI8[src3] / 127.0;
        const ty = tanI8[src3 + 1] / 127.0;
        const tz = tanI8[src3 + 2] / 127.0;
        const tAlong = p * invP;

        const v0 = vBase + p * 2;
        const v1 = v0 + 1;
        const o3a = v0 * 3, o3b = v1 * 3;
        const o4a = v0 * 4, o4b = v1 * 4;
        const o2a = v0 * 2, o2b = v1 * 2;

        vOff[o3a] = ox; vOff[o3a + 1] = oy; vOff[o3a + 2] = oz;
        vOff[o3b] = ox; vOff[o3b + 1] = oy; vOff[o3b + 2] = oz;
        vTan[o3a] = tx; vTan[o3a + 1] = ty; vTan[o3a + 2] = tz;
        vTan[o3b] = tx; vTan[o3b + 1] = ty; vTan[o3b + 2] = tz;
        vRgb[o3a] = r; vRgb[o3a + 1] = g; vRgb[o3a + 2] = b;
        vRgb[o3b] = r; vRgb[o3b + 1] = g; vRgb[o3b + 2] = b;
        vMeta[o4a] = widthM; vMeta[o4a + 1] = -1.0; vMeta[o4a + 2] = tAlong; vMeta[o4a + 3] = ao;
        vMeta[o4b] = widthM; vMeta[o4b + 1] =  1.0; vMeta[o4b + 2] = tAlong; vMeta[o4b + 3] = ao;
        vLbs[o2a] = wHead; vLbs[o2a + 1] = kind;
        vLbs[o2b] = wHead; vLbs[o2b + 1] = kind;
        vAncIdx[o4a] = a0; vAncIdx[o4a + 1] = a1; vAncIdx[o4a + 2] = a2; vAncIdx[o4a + 3] = a3;
        vAncIdx[o4b] = a0; vAncIdx[o4b + 1] = a1; vAncIdx[o4b + 2] = a2; vAncIdx[o4b + 3] = a3;
        vAncW[o4a] = aw0; vAncW[o4a + 1] = aw1; vAncW[o4a + 2] = aw2; vAncW[o4a + 3] = aw3;
        vAncW[o4b] = aw0; vAncW[o4b + 1] = aw1; vAncW[o4b + 2] = aw2; vAncW[o4b + 3] = aw3;

        if (p < P - 1) {
          indices[ip++] = v0;
          indices[ip++] = v0 + 2;
          indices[ip++] = v1;
          indices[ip++] = v1;
          indices[ip++] = v0 + 2;
          indices[ip++] = v1 + 2;
        }
      }
    }

    this.strandIndexCount = indices.length;
    this.strandVao = gl.createVertexArray();
    gl.bindVertexArray(this.strandVao);

    const makeVbo = (loc, data, size, type, normalized) => {
      const b = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, b);
      gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, size, type, normalized, 0, 0);
    };
    makeVbo(0, vOff, 3, gl.FLOAT, false);
    makeVbo(1, vTan, 3, gl.FLOAT, false);
    makeVbo(2, vRgb, 3, gl.UNSIGNED_BYTE, true);
    makeVbo(3, vMeta, 4, gl.FLOAT, false);
    makeVbo(4, vLbs, 2, gl.FLOAT, false);
    makeVbo(5, vAncIdx, 4, gl.FLOAT, false);
    makeVbo(6, vAncW, 4, gl.UNSIGNED_BYTE, true);

    const ebo = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ebo);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, indices, gl.STATIC_DRAW);
    gl.bindVertexArray(null);
  }

  render(view, proj, camPos, viewport, rig, texVertPos) {
    const gl = this.gl;
    const Rneck = rig.Rglobal[0];
    const Rhead = rig.Rglobal[1];

    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
    gl.disable(gl.CULL_FACE);

    // 1. Photo-Textured 3D Hair Shell (locked 100% to live deforming scalp!)
    gl.useProgram(this.shellProg);
    const uh = this.uShell;
    gl.uniformMatrix4fv(uh.u_view, false, view);
    gl.uniformMatrix4fv(uh.u_proj, false, proj);
    gl.uniformMatrix3fv(uh.u_Rneck, false, Rneck);
    gl.uniformMatrix3fv(uh.u_Rhead, false, Rhead);
    gl.uniform3fv(uh.u_camPos, camPos);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this.texAlbedo); gl.uniform1i(uh.u_texAlbedo, 0);
    gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, this.texNormal); gl.uniform1i(uh.u_texNormal, 1);
    gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, texVertPos);     gl.uniform1i(uh.u_vertPosTex, 2);

    gl.bindVertexArray(this.shellVao);

    // Subpass A: Opaque inner core writes clean depth
    gl.uniform1i(uh.u_pass, 0);
    gl.depthMask(true);
    gl.disable(gl.BLEND);
    gl.drawElements(gl.TRIANGLES, this.shellIndexCount, gl.UNSIGNED_INT, 0);

    // Subpass B: Feathered boundary transition melts invisibly into 4K UV scalp/hairline/nape
    gl.uniform1i(uh.u_pass, 1);
    gl.depthMask(false);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.drawElements(gl.TRIANGLES, this.shellIndexCount, gl.UNSIGNED_INT, 0);

    // 2. Subpass C: 40,000 RK2 Gabor-Traced 3D Micro-Strands (locked 100% to live deforming scalp!)
    gl.useProgram(this.strandProg);
    const us = this.uStrand;
    gl.uniformMatrix4fv(us.u_view, false, view);
    gl.uniformMatrix4fv(us.u_proj, false, proj);
    gl.uniform3fv(us.u_camPos, camPos);
    gl.uniform2f(us.u_viewport, viewport[0], viewport[1]);
    gl.uniformMatrix3fv(us.u_Rneck, false, Rneck);
    gl.uniformMatrix3fv(us.u_Rhead, false, Rhead);
    gl.uniform3fv(us.u_headCenter, this.headCenter);
    gl.uniform1f(us.u_headRadius, this.headRadius);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, texVertPos); gl.uniform1i(us.u_vertPosTex, 0);

    gl.bindVertexArray(this.strandVao);
    gl.drawElements(gl.TRIANGLES, this.strandIndexCount, gl.UNSIGNED_INT, 0);

    gl.bindVertexArray(null);
    gl.depthMask(true);
  }
}
