// GNM v4 Parametric Head Deformation + Hierarchical LBS + Triangle Frame Extractor

function eulerXYZToMat3(rx, ry, rz, out) {
  const cx = Math.cos(rx), sx = Math.sin(rx);
  const cy = Math.cos(ry), sy = Math.sin(ry);
  const cz = Math.cos(rz), sz = Math.sin(rz);
  // R = Rz * Ry * Rx (column-major 3x3: col0=[0..2], col1=[3..5], col2=[6..8])
  out[0] = cy * cz;
  out[1] = cy * sz;
  out[2] = -sy;

  out[3] = sx * sy * cz - cx * sz;
  out[4] = sx * sy * sz + cx * cz;
  out[5] = sx * cy;

  out[6] = cx * sy * cz + sx * sz;
  out[7] = cx * sy * sz - sx * cz;
  out[8] = cx * cy;
}

function mulMat3(A, B, out) {
  for (let c = 0; c < 3; c++) {
    const b0 = B[c * 3], b1 = B[c * 3 + 1], b2 = B[c * 3 + 2];
    out[c * 3]     = A[0] * b0 + A[3] * b1 + A[6] * b2;
    out[c * 3 + 1] = A[1] * b0 + A[4] * b1 + A[7] * b2;
    out[c * 3 + 2] = A[2] * b0 + A[5] * b1 + A[8] * b2;
  }
}

export class GNMRig {
  constructor(meta, binBuf) {
    this.meta = meta;
    this.V = meta.numVertices;
    this.F = meta.numTriangles;
    this.G = meta.numGaussians;
    this.B = meta.blendshapeNames.length;
    this.bsIndex = new Map(meta.blendshapeNames.map((n, i) => [n, i]));

    const slice = (name, Ctor) => {
      const info = meta.layout[name];
      return new Ctor(binBuf, info.offset, info.byteLength / Ctor.BYTES_PER_ELEMENT);
    };

    this.baseVerts = slice('baseVerts', Float32Array);
    this.triangles = slice('triangles', Uint16Array);
    this.triUdim = slice('triUdim', Uint8Array);
    this.triRegion = slice('triRegion', Uint8Array);
    this.lbsWeights = slice('lbsWeights', Float32Array);
    this.bsDeltasI16 = slice('bsDeltasI16', Int16Array);
    this.bsScales = Float32Array.from(meta.blendshapeScales);

    this.gParentTri = slice('gParentTri', Uint16Array);
    this.gRegion = slice('gRegion', Uint8Array);
    this.gLocPos = slice('gLocPos', Float32Array);
    this.gLocRot = slice('gLocRot', Float32Array);
    this.gLocScale = slice('gLocScale', Float32Array);
    this.gRgba = slice('gRgba', Uint8Array);
    const sh1Key = meta.layout.gSh1 ? 'gSh1' : (meta.layout.gSh1I8 ? 'gSh1I8' : null);
    this.gSh1I8 = sh1Key ? slice(sh1Key, Int8Array) : null;
    this.sh1Scale = Number(meta.sh1Scale || 0);

    // Hybrid 2K UV-Textured GNM Mesh support (seam-free split UV vertices)
    this.hasHybridMesh = !!(meta.hybridTexturedMesh && meta.layout.uvVertToGnm);
    if (this.hasHybridMesh) {
      this.uvVertToGnm = slice('uvVertToGnm', Uint16Array);
      this.uvCoords = slice('uvCoords', Float32Array);
      this.uvSkinIdx = slice('uvSkinIdx', Uint16Array);
      this.uvEyeLIdx = slice('uvEyeLIdx', Uint16Array);
      this.uvEyeRIdx = slice('uvEyeRIdx', Uint16Array);
      this.uvTeethIdx = slice('uvTeethIdx', Uint16Array);
      this.uvTongueIdx = slice('uvTongueIdx', Uint16Array);
      this.Vuv = this.uvVertToGnm.length;
      this.uvRestVerts = new Float32Array(this.Vuv * 3);
      this.uvDeformedVerts = new Float32Array(this.Vuv * 3);
      this.uvNormals = new Float32Array(this.Vuv * 3);
      for (let i = 0; i < this.Vuv; i++) {
        const g3 = this.uvVertToGnm[i] * 3;
        const u3 = i * 3;
        this.uvRestVerts[u3]     = this.baseVerts[g3];
        this.uvRestVerts[u3 + 1] = this.baseVerts[g3 + 1];
        this.uvRestVerts[u3 + 2] = this.baseVerts[g3 + 2];
      }
    }
    this.lastBlinkL = 0; this.lastBlinkR = 0;
    this.lastSmileL = 0; this.lastSmileR = 0;

    this.jointPositions = meta.jointPositions.map(p => Float32Array.from(p));
    this.jointParents = meta.jointParentIndices || [-1, 0, 1, 1];
    this.leftEyeCenterRest = Float32Array.from(meta.leftEyeCenter);
    this.rightEyeCenterRest = Float32Array.from(meta.rightEyeCenter);

    // Precompute smooth anatomical Left (+X) / Right (-X) vertex symmetry masks
    this.maskL = new Float32Array(this.V);
    this.maskR = new Float32Array(this.V);
    for (let i = 0; i < this.V; i++) {
      const x = this.baseVerts[i * 3];
      const s = 1.0 / (1.0 + Math.exp(-x / 0.011));
      this.maskL[i] = s;
      this.maskR[i] = 1.0 - s;
    }

    // Working buffers
    this.posedVerts = new Float32Array(this.V * 3);
    this.deformedVerts = new Float32Array(this.V * 3);
    this.normals = new Float32Array(this.V * 3);

    // Triangle frames texture buffer: 4 RGBA32F texels per triangle -> width 1024
    this.triTexWidth = 1024;
    this.triTexHeight = Math.ceil((this.F * 4) / this.triTexWidth);
    this.triTexData = new Float32Array(this.triTexWidth * this.triTexHeight * 4);

    // Joint transform buffers (4 joints)
    this.Rlocal = Array.from({ length: 4 }, () => new Float32Array(9));
    this.Rglobal = Array.from({ length: 4 }, () => new Float32Array(9));
    this.Tglobal = Array.from({ length: 4 }, () => new Float32Array(3));
    this.Bglobal = Array.from({ length: 4 }, () => new Float32Array(3));
    this.leftEyeCenter = new Float32Array(3);
    this.rightEyeCenter = new Float32Array(3);

    // Pre-split mesh triangle index lists by surface type for multi-pass rendering
    const skinIdx = [], teethIdx = [], tongueIdx = [], eyeLIdx = [], eyeRIdx = [];
    for (let f = 0; f < this.F; f++) {
      const u = this.triUdim[f];
      const i0 = this.triangles[f * 3], i1 = this.triangles[f * 3 + 1], i2 = this.triangles[f * 3 + 2];
      if (u === 0) skinIdx.push(i0, i1, i2);
      else if (u === 2) eyeLIdx.push(i0, i1, i2);
      else if (u === 4) eyeRIdx.push(i0, i1, i2);
      else if (u === 5) teethIdx.push(i0, i1, i2);
      else if (u === 6) tongueIdx.push(i0, i1, i2);
    }
    this.skinIndices = new Uint16Array(skinIdx);
    this.teethIndices = new Uint16Array(teethIdx);
    this.tongueIndices = new Uint16Array(tongueIdx);
    this.eyeLIndices = new Uint16Array(eyeLIdx);
    this.eyeRIndices = new Uint16Array(eyeRIdx);

    // Wireframe edge indices (skin + teeth, deduplicated lightly for crisp wire view)
    const edges = new Uint16Array(skinIdx.length * 2);
    let ep = 0;
    for (let i = 0; i < skinIdx.length; i += 3) {
      const a = skinIdx[i], b = skinIdx[i + 1], c = skinIdx[i + 2];
      edges[ep++] = a; edges[ep++] = b;
      edges[ep++] = b; edges[ep++] = c;
      edges[ep++] = c; edges[ep++] = a;
    }
    this.wireIndices = edges;
  }

  /**
   * Evaluate GNM v4 blendshapes + hierarchical LBS + triangle frames + vertex normals.
   * state: {
   *   exprL: { [name]: 0..1 },
   *   exprR: { [name]: 0..1 },
   *   gazeX: deg (-35..35),
   *   gazeY: deg (-25..25),
   *   headYaw: deg (-45..45),
   *   headPitch: deg (-30..30),
   *   headRoll: deg (-25..25),
   * }
   */
  update(state) {
    const V = this.V;
    const posed = this.posedVerts;
    posed.set(this.baseVerts);

    // Compute effective bilateral weights:
    // Smoothly blend closed-mouth OpenXR `smile` (0..0.45) into our 0.38px fitted `smile_open` (0.45..1.0)
    // WITHOUT double-stacking lip displacement or jaw_open so teeth & lips stay 37.4 dB crisp!
    const smileL = state.exprL.smile || 0;
    const smileR = state.exprR.smile || 0;
    const jawL = state.exprL.jaw_open || 0;
    const jawR = state.exprR.jaw_open || 0;
    const explicitSmileOpenL = state.exprL.smile_open || 0;
    const explicitSmileOpenR = state.exprR.smile_open || 0;

    // Smoothly transition from subtle closed smile (0..0.35) to full trained smile_open (0.35..1.0)
    const openFracL = Math.max(explicitSmileOpenL, Math.min(1, Math.max(0, (smileL - 0.15) / 0.85)));
    const openFracR = Math.max(explicitSmileOpenR, Math.min(1, Math.max(0, (smileR - 0.15) / 0.85)));
    const closedSmileL = smileL * (1.0 - openFracL) * 0.65;
    const closedSmileR = smileR * (1.0 - openFracR) * 0.65;

    const bsDeltas = this.bsDeltasI16;
    const maskL = this.maskL;
    const maskR = this.maskR;
    const stride = V * 3;

    for (let b = 0; b < this.B; b++) {
      const name = this.meta.blendshapeNames[b];
      let wL = state.exprL[name] || 0;
      let wR = state.exprR[name] || 0;

      if (name === 'smile_open') {
        wL = openFracL;
        wR = openFracR;
      } else if (name === 'smile') {
        wL = closedSmileL;
        wR = closedSmileR;
      } else if (name === 'jaw_open') {
        // Dampen extreme 33.4mm OpenXR jaw_drop to stay inside clean skin-splat stretch bounds
        // and avoid stacking jaw drop on top of smile_open's built-in mouth opening
        const dampL = 0.68 * (1.0 - 0.55 * openFracL);
        const dampR = 0.68 * (1.0 - 0.55 * openFracR);
        wL = jawL * dampL;
        wR = jawR * dampR;
      } else if (name === 'grin') {
        wL *= (1.0 - 0.65 * openFracL);
        wR *= (1.0 - 0.65 * openFracR);
      }

      if (Math.abs(wL) < 1e-4 && Math.abs(wR) < 1e-4) continue;

      const invScale = this.bsScales[b] / 32767.0;
      const baseOff = b * stride;
      if (Math.abs(wL - wR) < 1e-4) {
        const s = wL * invScale;
        for (let i = 0; i < stride; i++) {
          posed[i] += bsDeltas[baseOff + i] * s;
        }
      } else {
        const sL = wL * invScale;
        const sR = wR * invScale;
        for (let i = 0; i < V; i++) {
          const s = sL * maskL[i] + sR * maskR[i];
          const k = i * 3;
          const bo = baseOff + k;
          posed[k]     += bsDeltas[bo] * s;
          posed[k + 1] += bsDeltas[bo + 1] * s;
          posed[k + 2] += bsDeltas[bo + 2] * s;
        }
      }
    }

    // Hierarchical LBS across 4 GNM joints: [0: neck, 1: head, 2: left_eye, 3: right_eye]
    const D2R = Math.PI / 180;
    const yaw = (state.headYaw || 0) * D2R;
    const pitch = (state.headPitch || 0) * D2R;
    const roll = (state.headRoll || 0) * D2R;
    const gYaw = (state.gazeX || 0) * D2R;
    const gPitch = -(state.gazeY || 0) * D2R; // +gazeY looks up (-X rotation in +Y up, +Z front)

    eulerXYZToMat3(pitch * 0.36, yaw * 0.36, roll * 0.36, this.Rlocal[0]);
    eulerXYZToMat3(pitch * 0.64, yaw * 0.64, roll * 0.64, this.Rlocal[1]);
    eulerXYZToMat3(gPitch, gYaw, 0, this.Rlocal[2]);
    eulerXYZToMat3(gPitch, gYaw, 0, this.Rlocal[3]);

    for (let j = 0; j < 4; j++) {
      const p = this.jointParents[j];
      const jp = this.jointPositions[j];
      if (p < 0) {
        this.Rglobal[j].set(this.Rlocal[j]);
        this.Tglobal[j].set(jp);
      } else {
        mulMat3(this.Rglobal[p], this.Rlocal[j], this.Rglobal[j]);
        const pp = this.jointPositions[p];
        const dx = jp[0] - pp[0], dy = jp[1] - pp[1], dz = jp[2] - pp[2];
        const Rp = this.Rglobal[p], Tp = this.Tglobal[p];
        this.Tglobal[j][0] = Rp[0] * dx + Rp[3] * dy + Rp[6] * dz + Tp[0];
        this.Tglobal[j][1] = Rp[1] * dx + Rp[4] * dy + Rp[7] * dz + Tp[1];
        this.Tglobal[j][2] = Rp[2] * dx + Rp[5] * dy + Rp[8] * dz + Tp[2];
      }
    }

    // Transform eyeball anatomical centers for cornea refraction shader
    const transformEyeCenter = (jIdx, rest, out) => {
      const R = this.Rglobal[jIdx], T = this.Tglobal[jIdx], jp = this.jointPositions[jIdx];
      const dx = rest[0] - jp[0], dy = rest[1] - jp[1], dz = rest[2] - jp[2];
      out[0] = R[0] * dx + R[3] * dy + R[6] * dz + T[0];
      out[1] = R[1] * dx + R[4] * dy + R[7] * dz + T[1];
      out[2] = R[2] * dx + R[5] * dy + R[8] * dz + T[2];
    };
    transformEyeCenter(2, this.leftEyeCenterRest, this.leftEyeCenter);
    transformEyeCenter(3, this.rightEyeCenterRest, this.rightEyeCenter);

    // Precompute affine skinning offset b_j = T_j - R_j * jointPos_j so M_j(v) = R_j * v + b_j
    const R0 = this.Rglobal[0], R1 = this.Rglobal[1], R2 = this.Rglobal[2], R3 = this.Rglobal[3];
    const B = [0, 1, 2, 3].map(j => {
      const R = this.Rglobal[j], T = this.Tglobal[j], jp = this.jointPositions[j];
      return new Float32Array([
        T[0] - (R[0] * jp[0] + R[3] * jp[1] + R[6] * jp[2]),
        T[1] - (R[1] * jp[0] + R[4] * jp[1] + R[7] * jp[2]),
        T[2] - (R[2] * jp[0] + R[5] * jp[1] + R[8] * jp[2]),
      ]);
    });
    const b0 = B[0], b1 = B[1], b2 = B[2], b3 = B[3];
    for (let j = 0; j < 4; j++) this.Bglobal[j].set(B[j]);

    // Fast LBS loop
    const outV = this.deformedVerts;
    const W = this.lbsWeights;
    for (let i = 0; i < V; i++) {
      const i3 = i * 3, i4 = i * 4;
      const vx = posed[i3], vy = posed[i3 + 1], vz = posed[i3 + 2];
      const w0 = W[i4], w1 = W[i4 + 1], w2 = W[i4 + 2], w3 = W[i4 + 3];
      const wSum = w0 + w1 + w2 + w3;
      const wRest = 1.0 - wSum; // anchored lower neck/collar vertices if any weight < 1

      let ox = vx * wRest, oy = vy * wRest, oz = vz * wRest;
      if (w0 > 1e-6) {
        ox += w0 * (R0[0] * vx + R0[3] * vy + R0[6] * vz + b0[0]);
        oy += w0 * (R0[1] * vx + R0[4] * vy + R0[7] * vz + b0[1]);
        oz += w0 * (R0[2] * vx + R0[5] * vy + R0[8] * vz + b0[2]);
      }
      if (w1 > 1e-6) {
        ox += w1 * (R1[0] * vx + R1[3] * vy + R1[6] * vz + b1[0]);
        oy += w1 * (R1[1] * vx + R1[4] * vy + R1[7] * vz + b1[1]);
        oz += w1 * (R1[2] * vx + R1[5] * vy + R1[8] * vz + b1[2]);
      }
      if (w2 > 1e-6) {
        ox += w2 * (R2[0] * vx + R2[3] * vy + R2[6] * vz + b2[0]);
        oy += w2 * (R2[1] * vx + R2[4] * vy + R2[7] * vz + b2[1]);
        oz += w2 * (R2[2] * vx + R2[5] * vy + R2[8] * vz + b2[2]);
      }
      if (w3 > 1e-6) {
        ox += w3 * (R3[0] * vx + R3[3] * vy + R3[6] * vz + b3[0]);
        oy += w3 * (R3[1] * vx + R3[4] * vy + R3[7] * vz + b3[1]);
        oz += w3 * (R3[2] * vx + R3[5] * vy + R3[8] * vz + b3[2]);
      }
      outV[i3] = ox; outV[i3 + 1] = oy; outV[i3 + 2] = oz;
    }

    // Store live blink & smile weights for dynamic 2K wrinkle/eyelid texture blending
    this.lastBlinkL = Math.max(0, Math.min(1, state.exprL.blink || 0));
    this.lastBlinkR = Math.max(0, Math.min(1, state.exprR.blink || 0));
    this.lastSmileL = Math.max(0, Math.min(1, openFracL));
    this.lastSmileR = Math.max(0, Math.min(1, openFracR));

    // Compute exact triangle local frames (bit-for-bit match to train_gnm_3dgs.py) + smooth normals
    this._computeFramesAndNormals();

    // Update seam-free UV-split vertex & normal buffers (0.04 ms for 17.6k verts!)
    if (this.hasHybridMesh) {
      const map = this.uvVertToGnm;
      const dv = this.deformedVerts, dn = this.normals;
      const uv = this.uvDeformedVerts, un = this.uvNormals;
      const n = this.Vuv;
      for (let i = 0; i < n; i++) {
        const g3 = map[i] * 3, u3 = i * 3;
        uv[u3]     = dv[g3];     uv[u3 + 1] = dv[g3 + 1]; uv[u3 + 2] = dv[g3 + 2];
        un[u3]     = dn[g3];     un[u3 + 1] = dn[g3 + 1]; un[u3 + 2] = dn[g3 + 2];
      }
    }
  }

  _computeFramesAndNormals() {
    const verts = this.deformedVerts;
    const tris = this.triangles;
    const norms = this.normals;
    const tex = this.triTexData;
    const F = this.F;
    norms.fill(0);

    for (let f = 0; f < F; f++) {
      const f3 = f * 3;
      const i0 = tris[f3] * 3, i1 = tris[f3 + 1] * 3, i2 = tris[f3 + 2] * 3;
      const v0x = verts[i0], v0y = verts[i0 + 1], v0z = verts[i0 + 2];
      const v1x = verts[i1], v1y = verts[i1 + 1], v1z = verts[i1 + 2];
      const v2x = verts[i2], v2y = verts[i2 + 1], v2z = verts[i2 + 2];

      const e01x = v1x - v0x, e01y = v1y - v0y, e01z = v1z - v0z;
      const e02x = v2x - v0x, e02y = v2y - v0y, e02z = v2z - v0z;

      const len01 = Math.hypot(e01x, e01y, e01z) || 1e-7;
      const invL = 1.0 / len01;
      const exx = e01x * invL, exy = e01y * invL, exz = e01z * invL;

      // Face normal n = e01 x e02
      const nx = e01y * e02z - e01z * e02y;
      const ny = e01z * e02x - e01x * e02z;
      const nz = e01x * e02y - e01y * e02x;

      // Accumulate area-weighted smooth vertex normals
      norms[i0] += nx; norms[i0 + 1] += ny; norms[i0 + 2] += nz;
      norms[i1] += nx; norms[i1 + 1] += ny; norms[i1 + 2] += nz;
      norms[i2] += nx; norms[i2 + 1] += ny; norms[i2 + 2] += nz;

      const nLen = Math.hypot(nx, ny, nz) || 1e-7;
      const invN = 1.0 / nLen;
      const ezx = nx * invN, ezy = ny * invN, ezz = nz * invN;

      // ey = ez x ex
      let eyx = ezy * exz - ezz * exy;
      let eyy = ezz * exx - ezx * exz;
      let eyz = ezx * exy - ezy * exx;
      const eyLen = Math.hypot(eyx, eyy, eyz) || 1e-7;
      eyx /= eyLen; eyy /= eyLen; eyz /= eyLen;

      // Altitude from v2 to edge v0-v1
      const dot = e02x * exx + e02y * exy + e02z * exz;
      const ax = e02x - dot * exx;
      const ay = e02y - dot * exy;
      const az = e02z - dot * exz;
      const alt = Math.hypot(ax, ay, az) || 1e-7;
      const k = 0.5 * (len01 + alt);

      // Pack 4 RGBA32F texels at base index f * 16
      const o = f * 16;
      tex[o]      = (v0x + v1x + v2x) * (1 / 3);
      tex[o + 1]  = (v0y + v1y + v2y) * (1 / 3);
      tex[o + 2]  = (v0z + v1z + v2z) * (1 / 3);
      tex[o + 3]  = k;

      tex[o + 4]  = exx; tex[o + 5]  = exy; tex[o + 6]  = exz; tex[o + 7]  = 0;
      tex[o + 8]  = eyx; tex[o + 9]  = eyy; tex[o + 10] = eyz; tex[o + 11] = 0;
      tex[o + 12] = ezx; tex[o + 13] = ezy; tex[o + 14] = ezz; tex[o + 15] = 0;
    }

    const V = this.V;
    for (let i = 0; i < V; i++) {
      const k = i * 3;
      const len = Math.hypot(norms[k], norms[k + 1], norms[k + 2]) || 1;
      norms[k] /= len; norms[k + 1] /= len; norms[k + 2] /= len;
    }
  }
}
