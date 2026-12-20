// High-speed 16-bit O(N) Radix/Counting Depth Sorter for Triangle-Bound 3DGS
let G = 0;
let parentTri = null;
let locPos = null;
let triTexData = null;

// Preallocated sort buffers
let depths = null;
let counts = new Uint32Array(65536);

self.onmessage = (e) => {
  const msg = e.data;
  if (msg.type === 'init') {
    G = msg.numGaussians;
    parentTri = new Uint16Array(msg.parentTri);
    locPos = new Float32Array(msg.locPos);
    depths = new Float32Array(G);
    self.postMessage({ type: 'ready' });
    return;
  }

  if (msg.type === 'sort') {
    if (msg.triTexData) {
      triTexData = new Float32Array(msg.triTexData);
    }
    if (!triTexData || G === 0) return;

    // View matrix row 2 (z_view = m2*x + m6*y + m10*z + m14, OpenGL column-major!)
    const m2 = msg.viewZ[0];
    const m6 = msg.viewZ[1];
    const m10 = msg.viewZ[2];
    const m14 = msg.viewZ[3];

    let minZ = 1e9;
    let maxZ = -1e9;

    const pt = parentTri;
    const lp = locPos;
    const td = triTexData;
    const dArr = depths;

    // Compute exact world center per Gaussian from its live parent triangle frame
    for (let i = 0; i < G; i++) {
      const o = pt[i] * 16;
      const k = td[o + 3];
      const i3 = i * 3;
      const lx = lp[i3] * k;
      const ly = lp[i3 + 1] * k;
      const lz = lp[i3 + 2] * k;

      const wx = td[o]     + td[o + 4] * lx + td[o + 8]  * ly + td[o + 12] * lz;
      const wy = td[o + 1] + td[o + 5] * lx + td[o + 9]  * ly + td[o + 13] * lz;
      const wz = td[o + 2] + td[o + 6] * lx + td[o + 10] * ly + td[o + 14] * lz;

      // In OpenGL view space, camera looks down -Z, so farther objects have SMALLER (more negative) z_view.
      // Sorting ascending by z_view gives exact back-to-front order!
      const zv = m2 * wx + m6 * wy + m10 * wz + m14;
      dArr[i] = zv;
      if (zv < minZ) minZ = zv;
      if (zv > maxZ) maxZ = zv;
    }

    const span = Math.max(maxZ - minZ, 1e-5);
    const scale = 65535.0 / span;

    counts.fill(0);
    for (let i = 0; i < G; i++) {
      const bucket = ((dArr[i] - minZ) * scale) | 0;
      counts[bucket]++;
    }

    // Prefix sum (ascending: most negative z_view = farthest first -> back-to-front!)
    let sum = 0;
    for (let b = 0; b < 65536; b++) {
      const c = counts[b];
      counts[b] = sum;
      sum += c;
    }

    const sorted = new Uint32Array(G);
    for (let i = 0; i < G; i++) {
      const bucket = ((dArr[i] - minZ) * scale) | 0;
      sorted[counts[bucket]++] = i;
    }

    self.postMessage(
      { type: 'sorted', indices: sorted.buffer, reqId: msg.reqId },
      [sorted.buffer]
    );
  }
};
