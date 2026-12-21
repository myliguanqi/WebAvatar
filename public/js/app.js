import { GNMRig } from './rig.js';
import { StudioRenderer } from './renderer.js';
import { WebcamDriver } from './webcam.js';
import { FineHairGroom } from './hair.js';

// ---------- 4x4 MATRIX HELPERS (column-major OpenGL) ----------
function mat4Perspective(fovYRad, aspect, near, far) {
  const f = 1.0 / Math.tan(fovYRad * 0.5);
  const nf = 1.0 / (near - far);
  const out = new Float32Array(16);
  out[0] = f / aspect;
  out[5] = f;
  out[10] = (far + near) * nf;
  out[11] = -1;
  out[14] = 2 * far * near * nf;
  return out;
}

function mat4LookAt(eye, target, up) {
  let zx = eye[0] - target[0], zy = eye[1] - target[1], zz = eye[2] - target[2];
  let len = Math.hypot(zx, zy, zz) || 1;
  zx /= len; zy /= len; zz /= len;

  let xx = up[1] * zz - up[2] * zy;
  let xy = up[2] * zx - up[0] * zz;
  let xz = up[0] * zy - up[1] * zx;
  len = Math.hypot(xx, xy, xz) || 1;
  xx /= len; xy /= len; xz /= len;

  const yx = zy * xz - zz * xy;
  const yy = zz * xx - zx * xz;
  const yz = zx * xy - zy * xx;

  const out = new Float32Array(16);
  out[0] = xx; out[1] = yx; out[2] = zx; out[3] = 0;
  out[4] = xy; out[5] = yy; out[6] = zy; out[7] = 0;
  out[8] = xz; out[9] = yz; out[10] = zz; out[11] = 0;
  out[12] = -(xx * eye[0] + xy * eye[1] + xz * eye[2]);
  out[13] = -(yx * eye[0] + yy * eye[1] + yz * eye[2]);
  out[14] = -(zx * eye[0] + zy * eye[1] + zz * eye[2]);
  out[15] = 1;
  return out;
}

function projectPoint(p, view, proj, width, height) {
  const vx = view[0] * p[0] + view[4] * p[1] + view[8] * p[2] + view[12];
  const vy = view[1] * p[0] + view[5] * p[1] + view[9] * p[2] + view[13];
  const vz = view[2] * p[0] + view[6] * p[1] + view[10] * p[2] + view[14];
  if (vz >= -0.02) return null;
  const cx = proj[0] * vx + proj[4] * vy + proj[8] * vz + proj[12];
  const cy = proj[1] * vx + proj[5] * vy + proj[9] * vz + proj[13];
  const cw = proj[3] * vx + proj[7] * vy + proj[11] * vz + proj[15];
  const nx = cx / cw, ny = cy / cw;
  return {
    x: (nx * 0.5 + 0.5) * width,
    y: (0.5 - ny * 0.5) * height,
    z: -vz,
  };
}

// ---------- STUDIO PRESETS & SLIDER DEFINITIONS ----------
const PRIMARY_SLIDERS = [
  { key: 'smile',        label: 'Smile' },
  { key: 'jaw_open',     label: 'Jaw open' },
  { key: 'pucker',       label: 'Pucker' },
  { key: 'brow_lift',    label: 'Brow lift' },
  { key: 'brow_knit',    label: 'Brow knit' },
  { key: 'blink',        label: 'Blink' },
  { key: 'squint',       label: 'Squint' },
  { key: 'nose_wrinkle', label: 'Nose wrinkle' },
];

const EXTRA_SLIDERS = [
  { key: 'frown',       label: 'Frown' },
  { key: 'grin',        label: 'Grin' },
  { key: 'mouth_round', label: 'Mouth round' },
  { key: 'cheek_puff',  label: 'Cheek puff' },
  { key: 'lip_tight',   label: 'Lip press' },
  { key: 'jaw_left',    label: 'Jaw left' },
  { key: 'jaw_right',   label: 'Jaw right' },
];

const ALL_SLIDER_KEYS = [...PRIMARY_SLIDERS, ...EXTRA_SLIDERS].map(s => s.key);

// 12 Visual Expression Presets matching HumanOrbit Expression Studio
const PRESETS = [
  { id: 'rest',    label: 'Rest',    icon: 'M8 15h8', expr: {} },
  { id: 'smile',   label: 'Smile',   icon: 'M7 14c1.5 2.6 8.5 2.6 10 0', expr: { smile: 0.72, squint: 0.18 } },
  { id: 'grin',    label: 'Grin',    icon: 'M6.5 13.5c1.5 3.6 9.5 3.6 11 0Z', expr: { smile: 1.0, squint: 0.22 } },
  { id: 'open',    label: 'Open',    icon: 'M9 13.5c0 3 6 3 6 0c0-2-6-2-6 0Z', expr: { jaw_open: 0.80, brow_lift: 0.45 } },
  { id: 'round',   label: 'Round',   icon: 'M12 13a2.4 2.8 0 1 0 0.01 0Z', expr: { mouth_round: 0.95, jaw_open: 0.32 } },
  { id: 'pucker',  label: 'Pucker',  icon: 'M10 15c1-1.3 3-1.3 4 0c-1 1.3-3 1.3-4 0Z', expr: { pucker: 1.0 } },
  { id: 'frown',   label: 'Frown',   icon: 'M7.5 16.5c1.6-2.2 7.4-2.2 9 0', expr: { frown: 1.0, brow_knit: 0.45 } },
  { id: 'scrunch', label: 'Scrunch', icon: 'M7.5 15.5l2-1.2 2.5 1.2 2.5-1.2 2 1.2', expr: { nose_wrinkle: 0.95, squint: 0.75, brow_knit: 0.6 } },
  { id: 'squint',  label: 'Squint',  icon: 'M6.5 10l3.5 1M17.5 10l-3.5 1M9 15h6', expr: { squint: 1.0, smile: 0.2 } },
  { id: 'raise',   label: 'Raise',   icon: 'M6.5 8.5c1.5-1.6 3.5-1.6 4.5 0M13 8.5c1-1.6 3-1.6 4.5 0', expr: { brow_lift: 1.0, jaw_open: 0.12 } },
  { id: 'knit',    label: 'Knit',    icon: 'M6.5 8l4.5 2M17.5 8l-4.5 2', expr: { brow_knit: 1.0, lip_tight: 0.55 } },
  { id: 'blink',   label: 'Blink',   icon: 'M6.5 10.5c1.2 1.2 2.8 1.2 4 0M13.5 10.5c1.2 1.2 2.8 1.2 4 0', expr: { blink: 1.0 } },
];

const CAMERA_PRESETS = {
  head:     { yaw: 0,    pitch: 0.02, dist: 0.56, targetY: 0.015 },
  closeup:  { yaw: 0,    pitch: 0.03, dist: 0.38, targetY: 0.030 },
  left34:   { yaw: 0.52, pitch: 0.03, dist: 0.56, targetY: 0.015 },
  right34:  { yaw: -0.52, pitch: 0.03, dist: 0.56, targetY: 0.015 },
  profileL: { yaw: 1.42, pitch: 0.02, dist: 0.58, targetY: 0.015 },
  profileR: { yaw: -1.42, pitch: 0.02, dist: 0.58, targetY: 0.015 },
  backL34:  { yaw: 2.35, pitch: 0.05, dist: 0.58, targetY: 0.015 },
  backR34:  { yaw: -2.35, pitch: 0.05, dist: 0.58, targetY: 0.015 },
  back:     { yaw: Math.PI, pitch: 0.03, dist: 0.60, targetY: 0.015 },
  top:      { yaw: 0,    pitch: 0.92, dist: 0.56, targetY: 0.038 },
};

function makeEmptyPose() {
  const exprL = {}, exprR = {};
  for (const k of ALL_SLIDER_KEYS) { exprL[k] = 0; exprR[k] = 0; }
  return { exprL, exprR, gazeX: 0, gazeY: 0, headYaw: 0, headPitch: 0, headRoll: 0 };
}

function clonePose(p) {
  return {
    exprL: { ...p.exprL },
    exprR: { ...p.exprR },
    gazeX: p.gazeX,
    gazeY: p.gazeY,
    headYaw: p.headYaw,
    headPitch: p.headPitch,
    headRoll: p.headRoll,
  };
}

function lerpPose(a, b, t) {
  const out = makeEmptyPose();
  for (const k of ALL_SLIDER_KEYS) {
    out.exprL[k] = (a.exprL[k] || 0) + ((b.exprL[k] || 0) - (a.exprL[k] || 0)) * t;
    out.exprR[k] = (a.exprR[k] || 0) + ((b.exprR[k] || 0) - (a.exprR[k] || 0)) * t;
  }
  out.gazeX = a.gazeX + (b.gazeX - a.gazeX) * t;
  out.gazeY = a.gazeY + (b.gazeY - a.gazeY) * t;
  out.headYaw = a.headYaw + (b.headYaw - a.headYaw) * t;
  out.headPitch = a.headPitch + (b.headPitch - a.headPitch) * t;
  out.headRoll = a.headRoll + (b.headRoll - a.headRoll) * t;
  return out;
}

function makePresetPose(exprObj, extras = {}) {
  const p = makeEmptyPose();
  for (const [k, v] of Object.entries(exprObj)) {
    p.exprL[k] = v;
    p.exprR[k] = v;
  }
  return Object.assign(p, extras);
}

// Pre-authored 14s Demo Reel showing full GNM v4 + Constrained 3DGS expressiveness
const DEMO_KEYFRAMES = [
  { t: 0.0,  pose: makePresetPose({}, { headYaw: 0, headPitch: 0, gazeX: 0 }) },
  { t: 1.5,  pose: makePresetPose({ smile: 0.92, squint: 0.28 }, { headYaw: 10, headPitch: -3, gazeX: -8 }) },
  { t: 2.3,  pose: makePresetPose({ smile: 0.92, blink: 1.0 }, { headYaw: 12, headPitch: -3, gazeX: -8 }) },
  { t: 2.7,  pose: makePresetPose({ smile: 1.0, jaw_open: 0.30, grin: 0.45, squint: 0.35 }, { headYaw: 14, headPitch: -2, gazeX: -10 }) },
  { t: 4.5,  pose: makePresetPose({ brow_lift: 0.95, jaw_open: 0.55 }, { headYaw: -14, headPitch: 5, gazeX: 16, gazeY: 6 }) },
  { t: 6.5,  pose: makePresetPose({ pucker: 0.95 }, { headYaw: -8, headPitch: -4, headRoll: 8, gazeX: 6 }) },
  { t: 8.4,  pose: makePresetPose({ brow_knit: 0.9, squint: 0.6, nose_wrinkle: 0.55, frown: 0.5 }, { headYaw: 8, headPitch: 6, headRoll: -6, gazeX: -12, gazeY: -4 }) },
  { t: 10.2, pose: makePresetPose({ blink: 1.0 }, { headYaw: 0, headPitch: 4, headRoll: 0 }) },
  { t: 11.2, pose: makePresetPose({ smile: 0.82, squint: 0.2 }, { headYaw: -16, headPitch: -2, gazeX: 18 }) },
  { t: 12.8, pose: makePresetPose({ smile: 0.45 }, { headYaw: 4, headPitch: 0, gazeX: -4 }) },
  { t: 14.0, pose: makePresetPose({}, { headYaw: 0, headPitch: 0, gazeX: 0 }) },
];

// ---------- MAIN STUDIO APPLICATION ----------
class StudioApp {
  constructor() {
    this.canvas = document.getElementById('gl-canvas');
    this.vpPane = document.getElementById('viewport-pane');
    this.handlesLayer = document.getElementById('handles-layer');
    this.tooltip = document.getElementById('handle-tooltip');

    this.mode = 'portrait'; // 'portrait' | 'rig' | 'wire'
    this.hybridEyes = false; // Default to photographic UV eyeballs + wet catchlights
    this.hairMode = 'fine';  // 'fine' (Cards + 20k Strands) | '3dgs' | 'uv'
    this.showSplats = true;
    this.hdRetina = true;    // True native Retina 2x resolution toggle
    this._prevHeadYaw = 0;
    this._prevHeadPitch = 0;
    this._hairLag = [0, 0, 0];
    this.showHandles = true;
    this.mirrorHandles = true;
    this.autoAlive = true;
    this.eyesLookAtCam = false;
    this.symmetry = 'Both'; // 'L' | 'Both' | 'R'
    this.activePreset = 'rest';

    this.pose = makeEmptyPose();
    this.poseTarget = null;
    this.poseTransition = 1;
    this.poseStart = null;

    this.undoStack = [];
    this.redoStack = [];

    // Orbit camera state
    this.cam = { yaw: 0, pitch: 0.02, dist: 0.56, targetY: 0.015 };
    this.camTarget = { ...this.cam };
    this.fovY = 34 * (Math.PI / 180);

    // Timeline state (14s loop)
    this.duration = 14.0;
    this.time = 0.0;
    this.playing = false;
    this.perfMode = 'demo';
    this.customKeyframes = [{ t: 0, pose: makeEmptyPose() }];

    // Worker & dirty flags
    this.sortWorker = new Worker('/js/sortWorker.js');
    this.sortBusy = false;
    this.sortPending = false;
    this.meshDirty = true;
    this.sortNeedsTriUpdate = true;
    this.lastSortCamKey = '';
    this.reqId = 0;

    // Handle elements
    this.handleEls = [];
    this.hoveredHandle = null;
    this.draggingHandle = null;

    // Auto-alive idle clock
    this.nextBlinkAt = 2.6;
    this.blinkPhase = -1;

    // FPS tracking
    this.fpsFrames = 0;
    this.fpsLast = performance.now();

    this.init();
  }

  async init() {
    this._buildUI();
    this._bindEvents();

    const statusEl = document.getElementById('loading-status');
    try {
      statusEl.textContent = 'Loading metadata & 4K PBR GNM v4 binary bundle...';
      const [metaRes, binRes] = await Promise.all([
        fetch('/assets/avatar_meta.json?v=12'),
        fetch('/assets/avatar_bundle.bin?v=12'),
      ]);
      if (!metaRes.ok || !binRes.ok) throw new Error('Could not load avatar assets.');
      const meta = await metaRes.json();
      const binBuf = await binRes.arrayBuffer();

      const loadedTextures = {};
      if (meta.hybridTexturedMesh && meta.textures) {
        statusEl.textContent = 'Loading 4K PBR skin, micro-pore normal, roughness, wrinkle & iris maps...';
        const entries = Object.entries(meta.textures);
        await Promise.all(entries.map(async ([k, url]) => {
          const r = await fetch(`${url}?v=12`);
          if (!r.ok) throw new Error(`Failed loading texture ${url}`);
          const blob = await r.blob();
          loadedTextures[k] = await createImageBitmap(blob);
        }));
      }

      statusEl.textContent = `Initializing 4K PBR GNM + Multi-View Hair Reconstruction...`;
      this.rig = new GNMRig(meta, binBuf);
      this.renderer = new StudioRenderer(this.canvas, this.rig, loadedTextures);

      try {
        this.fineHair = await FineHairGroom.load(this.renderer.gl, '14', this.renderer.anisoExt, this.renderer.maxAniso);
        this.renderer.setFineHair(this.fineHair);
      } catch (hairErr) {
        console.warn('Fine 3D hair groom unavailable, falling back to 3DGS:', hairErr);
        this.fineHair = null;
        this.hairMode = '3dgs';
        const lbl = document.getElementById('splat-mode-label');
        if (lbl) lbl.textContent = '3DGS Hair';
      }

      document.getElementById('avatar-name').textContent = meta.name || 'Clara';
      this._meta = meta;
      this._updateModelBadge();

      this._createHandleDOM();

      // Initialize sort worker
      this.sortWorker.onmessage = (e) => {
        const msg = e.data;
        if (msg.type === 'ready') {
          this._triggerSort(true);
        } else if (msg.type === 'sorted') {
          this.renderer.uploadSortedIndices(new Uint32Array(msg.indices));
          this.sortBusy = false;
          if (this.sortPending) {
            this.sortPending = false;
            this._triggerSort(false);
          }
        }
      };

      // Send static Gaussian bindings to worker (copy buffers so main thread keeps its view)
      const ptCopy = new Uint16Array(this.rig.gParentTri);
      const lpCopy = new Float32Array(this.rig.gLocPos);
      this.sortWorker.postMessage(
        { type: 'init', numGaussians: this.rig.G, parentTri: ptCopy.buffer, locPos: lpCopy.buffer },
        [ptCopy.buffer, lpCopy.buffer]
      );

      // Initial pose evaluation + GPU upload
      this.rig.update(this.pose);
      this.renderer.uploadDeformedMesh();
      this.meshDirty = false;
      this.sortNeedsTriUpdate = true;

      // Hide loading overlay
      document.getElementById('loading-overlay').classList.add('hidden');
      this._renderTimelineKeys();

      // Start render loop
      this.lastFrameTime = performance.now();
      requestAnimationFrame((t) => this._frame(t));
    } catch (err) {
      statusEl.textContent = `Error: ${err.message}`;
      console.error(err);
    }
  }

  _buildUI() {
    // 12 Presets grid
    const grid = document.getElementById('preset-grid');
    grid.innerHTML = '';
    for (const pr of PRESETS) {
      const btn = document.createElement('button');
      btn.className = `preset-card${pr.id === 'rest' ? ' active' : ''}`;
      btn.dataset.preset = pr.id;
      btn.innerHTML = `
        <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round">
          <circle cx="12" cy="12" r="9" opacity="0.28"/>
          <circle cx="8.8" cy="10" r="0.9" fill="currentColor" stroke="none"/>
          <circle cx="15.2" cy="10" r="0.9" fill="currentColor" stroke="none"/>
          <path d="${pr.icon}"/>
        </svg>
        <span>${pr.label}</span>`;
      btn.addEventListener('click', () => this.applyPreset(pr.id));
      grid.appendChild(btn);
    }

    // Face sliders
    const addSliders = (containerId, list) => {
      const el = document.getElementById(containerId);
      el.innerHTML = '';
      for (const s of list) {
        const row = document.createElement('div');
        row.className = 'slider-item';
        row.innerHTML = `
          <div class="slider-head">
            <span>${s.label}</span>
            <span id="val-${s.key}">0%</span>
          </div>
          <input id="sl-${s.key}" type="range" min="0" max="100" step="1" value="0" />`;
        const input = row.querySelector('input');
        input.addEventListener('pointerdown', () => this._pushUndo());
        input.addEventListener('input', () => {
          const v = Number(input.value) / 100;
          if (this.symmetry === 'L' || this.symmetry === 'Both') this.pose.exprL[s.key] = v;
          if (this.symmetry === 'R' || this.symmetry === 'Both') this.pose.exprR[s.key] = v;
          this.activePreset = '';
          this.meshDirty = true;
          this._syncUIFromPose();
        });
        el.appendChild(row);
      }
    };
    addSliders('face-sliders', PRIMARY_SLIDERS);
    addSliders('extra-face-sliders', EXTRA_SLIDERS);

    // Timeline ruler ticks (0s .. 14s)
    const ruler = document.getElementById('tl-ruler');
    ruler.innerHTML = '';
    for (let s = 0; s <= 14; s += 2) {
      const sp = document.createElement('span');
      sp.textContent = `${s}s`;
      ruler.appendChild(sp);
    }
  }

  _createHandleDOM() {
    this.handlesLayer.innerHTML = '';
    this.handleEls = [];
    for (const h of this.rig.meta.handles) {
      const el = document.createElement('div');
      el.className = `face-handle${h.kind ? ' head-handle' : ''}`;
      el.title = `${h.label} (Press R to reset)`;

      el.addEventListener('pointerenter', () => {
        this.hoveredHandle = h;
        this._updateTooltip(h, el);
      });
      el.addEventListener('pointerleave', () => {
        if (this.draggingHandle !== h) {
          this.hoveredHandle = null;
          this.tooltip.classList.add('hidden');
        }
      });
      el.addEventListener('pointerdown', (ev) => {
        ev.stopPropagation();
        this._pushUndo();
        el.setPointerCapture(ev.pointerId);
        el.classList.add('active');
        this.draggingHandle = h;
        this.dragStart = {
          x: ev.clientX,
          y: ev.clientY,
          pose: clonePose(this.pose),
        };
        this.playing = false;
        this._updatePlayBtn();
        this._updateTooltip(h, el);
      });
      el.addEventListener('pointermove', (ev) => {
        if (this.draggingHandle !== h) return;
        const dx = ev.clientX - this.dragStart.x;
        const dy = ev.clientY - this.dragStart.y;
        this._applyHandleDrag(h, dx, dy, this.dragStart.pose);
        this._updateTooltip(h, el);
      });
      const endDrag = () => {
        if (this.draggingHandle === h) {
          this.draggingHandle = null;
          el.classList.remove('active');
          this.tooltip.classList.add('hidden');
        }
      };
      el.addEventListener('pointerup', endDrag);
      el.addEventListener('pointercancel', endDrag);

      this.handlesLayer.appendChild(el);
      this.handleEls.push({ def: h, el });
    }
  }

  _applyHandleDrag(h, dx, dy, base) {
    const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
    if (h.kind === 'head_pose') {
      this.pose.headYaw = clamp(base.headYaw + dx * 0.32, -45, 45);
      this.pose.headPitch = clamp(base.headPitch + dy * 0.24, -28, 28);
    } else if (h.kind === 'head_tilt') {
      this.pose.headRoll = clamp(base.headRoll - dx * 0.24, -25, 25);
    } else if (h.control) {
      let delta = 0;
      if (h.axis === 'y') delta = -dy / 75;
      else if (h.axis === '-y') delta = dy / 75;
      else if (h.axis === 'x') delta = -dx / 75;
      else if (h.axis === 'xy') delta = (dx - dy) / 95;
      else if (h.axis === '-xy') delta = (-dx - dy) / 95;

      const mirror = this.mirrorHandles || h.side === 'Both';
      if (mirror || h.side === 'L') {
        this.pose.exprL[h.control] = clamp((base.exprL[h.control] || 0) + delta, 0, 1);
      }
      if (mirror || h.side === 'R') {
        this.pose.exprR[h.control] = clamp((base.exprR[h.control] || 0) + delta, 0, 1);
      }
      this.activePreset = '';
    }
    this.meshDirty = true;
    this._syncUIFromPose();
  }

  _updateTooltip(h, el) {
    let text = h.label;
    if (h.kind === 'head_pose') {
      text = `Turn ${Math.round(this.pose.headYaw)}° · Nod ${Math.round(this.pose.headPitch)}°`;
    } else if (h.kind === 'head_tilt') {
      text = `Tilt ${Math.round(this.pose.headRoll)}°`;
    } else if (h.control) {
      const v = h.side === 'R' ? this.pose.exprR[h.control] : this.pose.exprL[h.control];
      text = `${h.label} ${Math.round((v || 0) * 100)}%`;
    }
    this.tooltip.textContent = text;
    this.tooltip.style.left = el.style.left;
    this.tooltip.style.top = el.style.top;
    this.tooltip.classList.remove('hidden');
  }

  _bindEvents() {
    // View mode switcher
    document.querySelectorAll('.mode-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('.mode-btn').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        this.mode = btn.dataset.mode;
      });
    });

    // Retina HD vs Fast quality toggle
    const btnQual = document.getElementById('btn-quality');
    btnQual.addEventListener('click', () => {
      this.hdRetina = !this.hdRetina;
      document.getElementById('quality-label').textContent = this.hdRetina ? 'HD 2×' : 'Fast 1.25×';
      btnQual.classList.toggle('active', this.hdRetina);
      btnQual.querySelector('.dot').classList.toggle('emerald', this.hdRetina);
      if (this.renderer) this.renderer.prepassDirty = true;
    });

    // Hybrid refractive eyes toggle (Two-Sphere Cornea Refraction vs Baked Photo Eyes)
    const btnEye = document.getElementById('btn-eye-mode');
    btnEye.addEventListener('click', () => {
      this.hybridEyes = !this.hybridEyes;
      document.getElementById('eye-mode-label').textContent = this.hybridEyes ? 'Eyes: Cornea' : 'Eyes: Photo';
      btnEye.classList.toggle('active', this.hybridEyes);
      btnEye.querySelector('.dot').classList.toggle('emerald', this.hybridEyes);
    });

    // Cycle hair rendering mode: Fine 3D Hair (Cards + 20k Strands) -> 3DGS Hair -> 4K UV Only
    const btnSplat = document.getElementById('btn-splat-mode');
    if (btnSplat) {
      btnSplat.addEventListener('click', () => {
        const order = this.fineHair ? ['fine', '3dgs', 'uv'] : ['3dgs', 'uv'];
        const nextIdx = (order.indexOf(this.hairMode) + 1) % order.length;
        this.hairMode = order[nextIdx];
        this.showSplats = this.hairMode !== 'uv';
        const labelMap = { fine: 'Fine 3D Hair', '3dgs': '3DGS Hair', uv: '4K UV Hair' };
        document.getElementById('splat-mode-label').textContent = labelMap[this.hairMode];
        btnSplat.classList.toggle('active', this.hairMode !== 'uv');
        btnSplat.querySelector('.dot').classList.toggle('emerald', this.hairMode === 'fine');
        this._updateModelBadge();
        if (this.renderer) this.renderer.prepassDirty = true;
      });
    }

    // Webcam live performance capture
    const videoEl = document.getElementById('webcam-video');
    const pipWrap = document.getElementById('webcam-preview-wrap');
    const btnCam = document.getElementById('btn-webcam');
    const camDot = document.getElementById('webcam-dot');
    const camLbl = document.getElementById('webcam-label');
    this.webcam = new WebcamDriver(
      videoEl,
      (p) => {
        // Smooth exponential filter for jitter-free webcam driving
        this.pose = lerpPose(this.pose, p, 0.45);
        this.meshDirty = true;
        this._syncUIFromPose();
      },
      (st) => {
        camLbl.textContent = st;
        const live = st === 'Live';
        btnCam.classList.toggle('active', live);
        camDot.classList.toggle('live', live);
        pipWrap.classList.toggle('hidden', !live);
      }
    );
    btnCam.addEventListener('click', () => {
      if (this.webcam.active) this.webcam.stop();
      else {
        this.playing = false;
        this._updatePlayBtn();
        this.webcam.start();
      }
    });

    // Undo / Redo / Export
    document.getElementById('btn-undo').addEventListener('click', () => this._undo());
    document.getElementById('btn-redo').addEventListener('click', () => this._redo());
    document.getElementById('btn-export').addEventListener('click', () => this._exportJSON());

    // Subtabs
    document.querySelectorAll('.subtab').forEach(tab => {
      tab.addEventListener('click', () => {
        document.querySelectorAll('.subtab').forEach(t => t.classList.remove('active'));
        document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
        tab.classList.add('active');
        document.getElementById(`tab-${tab.dataset.tab}`).classList.add('active');
      });
    });

    // Symmetry switcher
    document.querySelectorAll('.sym-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('.sym-btn').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        this.symmetry = btn.dataset.side;
        this._syncUIFromPose();
      });
    });

    // Gaze & Head sliders
    const bindScalar = (id, key, suffix = '°') => {
      const sl = document.getElementById(`sl-${id}`);
      sl.addEventListener('pointerdown', () => this._pushUndo());
      sl.addEventListener('input', () => {
        this.pose[key] = Number(sl.value);
        this.meshDirty = true;
        document.getElementById(`val-${id}`).textContent = `${Math.round(this.pose[key])}${suffix}`;
      });
    };
    bindScalar('gazeX', 'gazeX');
    bindScalar('gazeY', 'gazeY');
    bindScalar('headYaw', 'headYaw');
    bindScalar('headPitch', 'headPitch');
    bindScalar('headRoll', 'headRoll');

    document.getElementById('btn-reset-expr').addEventListener('click', () => {
      this._pushUndo();
      this.applyPreset('rest');
    });
    document.getElementById('btn-gaze-center').addEventListener('click', () => {
      this._pushUndo();
      this.pose.gazeX = 0; this.pose.gazeY = 0;
      this.meshDirty = true;
      this._syncUIFromPose();
    });
    document.getElementById('btn-head-center').addEventListener('click', () => {
      this._pushUndo();
      this.pose.headYaw = 0; this.pose.headPitch = 0; this.pose.headRoll = 0;
      this.meshDirty = true;
      this._syncUIFromPose();
    });
    document.getElementById('chk-lookat').addEventListener('change', (e) => {
      this.eyesLookAtCam = e.target.checked;
    });

    // Bottom-left viewport toggles
    const btnHandles = document.getElementById('btn-handles');
    btnHandles.addEventListener('click', () => {
      this.showHandles = !this.showHandles;
      btnHandles.classList.toggle('active', this.showHandles);
      this.handlesLayer.classList.toggle('hidden', !this.showHandles);
    });
    const btnMirror = document.getElementById('btn-mirror');
    btnMirror.addEventListener('click', () => {
      this.mirrorHandles = !this.mirrorHandles;
      btnMirror.classList.toggle('active', this.mirrorHandles);
    });
    const btnAlive = document.getElementById('btn-alive');
    btnAlive.addEventListener('click', () => {
      this.autoAlive = !this.autoAlive;
      btnAlive.classList.toggle('active', this.autoAlive);
    });

    // Camera preset, reset, zoom, fullscreen
    document.getElementById('cam-preset').addEventListener('change', (e) => {
      const p = CAMERA_PRESETS[e.target.value];
      if (p) this.camTarget = { ...p };
    });
    document.getElementById('btn-cam-reset').addEventListener('click', () => {
      document.getElementById('cam-preset').value = 'head';
      this.camTarget = { ...CAMERA_PRESETS.head };
    });
    document.getElementById('btn-zoom-in').addEventListener('click', () => {
      this.camTarget.dist = Math.max(0.28, this.camTarget.dist * 0.86);
    });
    document.getElementById('btn-zoom-out').addEventListener('click', () => {
      this.camTarget.dist = Math.min(1.15, this.camTarget.dist * 1.16);
    });
    document.getElementById('btn-fullscreen').addEventListener('click', () => {
      if (!document.fullscreenElement) this.vpPane.requestFullscreen?.();
      else document.exitFullscreen?.();
    });

    // Orbit camera dragging & wheel zoom on canvas
    let orbitDrag = null;
    this.canvas.addEventListener('pointerdown', (e) => {
      if (e.button !== 0 && e.button !== 1) return;
      this.canvas.setPointerCapture(e.pointerId);
      orbitDrag = { x: e.clientX, y: e.clientY, yaw: this.camTarget.yaw, pitch: this.camTarget.pitch, targetY: this.camTarget.targetY, pan: e.shiftKey || e.button === 1 };
    });
    this.canvas.addEventListener('pointermove', (e) => {
      if (!orbitDrag) return;
      const dx = e.clientX - orbitDrag.x;
      const dy = e.clientY - orbitDrag.y;
      if (orbitDrag.pan) {
        this.camTarget.targetY = Math.max(-0.14, Math.min(0.14, orbitDrag.targetY + dy * 0.0007));
      } else {
        this.camTarget.yaw = orbitDrag.yaw - dx * 0.0075;
        this.camTarget.pitch = Math.max(-1.05, Math.min(1.05, orbitDrag.pitch + dy * 0.0065));
      }
    });
    const endOrbit = () => { orbitDrag = null; };
    this.canvas.addEventListener('pointerup', endOrbit);
    this.canvas.addEventListener('pointercancel', endOrbit);
    this.canvas.addEventListener('wheel', (e) => {
      e.preventDefault();
      const factor = Math.exp(e.deltaY * 0.0012);
      this.camTarget.dist = Math.max(0.26, Math.min(1.2, this.camTarget.dist * factor));
    }, { passive: false });

    // Timeline controls
    document.getElementById('perf-select').addEventListener('change', (e) => {
      this.perfMode = e.target.value;
      this._renderTimelineKeys();
      this._evaluateTimelineAt(this.time);
    });
    document.getElementById('btn-play').addEventListener('click', () => {
      this.playing = !this.playing;
      this._updatePlayBtn();
    });
    document.getElementById('btn-set-key').addEventListener('click', () => {
      this.perfMode = 'custom';
      document.getElementById('perf-select').value = 'custom';
      const t = Math.round(this.time * 20) / 20;
      const idx = this.customKeyframes.findIndex(k => Math.abs(k.t - t) < 0.08);
      const item = { t, pose: clonePose(this.pose) };
      if (idx >= 0) this.customKeyframes[idx] = item;
      else this.customKeyframes.push(item);
      this.customKeyframes.sort((a, b) => a.t - b.t);
      this._renderTimelineKeys();
    });
    document.getElementById('btn-clear-keys').addEventListener('click', () => {
      this.perfMode = 'custom';
      document.getElementById('perf-select').value = 'custom';
      this.customKeyframes = [{ t: 0, pose: makeEmptyPose() }];
      this._renderTimelineKeys();
    });

    const tlTrack = document.getElementById('tl-track');
    let scrubbing = false;
    const scrubTo = (ev) => {
      const rect = tlTrack.getBoundingClientRect();
      const u = Math.max(0, Math.min(1, (ev.clientX - rect.left) / rect.width));
      this.time = u * this.duration;
      this._evaluateTimelineAt(this.time);
      this._updateTimelineUI();
    };
    tlTrack.addEventListener('pointerdown', (ev) => {
      scrubbing = true;
      this.playing = false;
      this._updatePlayBtn();
      tlTrack.setPointerCapture(ev.pointerId);
      scrubTo(ev);
    });
    tlTrack.addEventListener('pointermove', (ev) => { if (scrubbing) scrubTo(ev); });
    tlTrack.addEventListener('pointerup', () => { scrubbing = false; });

    // Keyboard shortcuts
    window.addEventListener('keydown', (e) => {
      if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT') return;
      if (e.code === 'Space') {
        e.preventDefault();
        this.playing = !this.playing;
        this._updatePlayBtn();
      } else if (e.key === 'r' || e.key === 'R') {
        if (this.hoveredHandle) {
          this._pushUndo();
          const h = this.hoveredHandle;
          if (h.kind === 'head_pose') { this.pose.headYaw = 0; this.pose.headPitch = 0; }
          else if (h.kind === 'head_tilt') { this.pose.headRoll = 0; }
          else if (h.control) {
            if (this.mirrorHandles || h.side === 'Both' || h.side === 'L') this.pose.exprL[h.control] = 0;
            if (this.mirrorHandles || h.side === 'Both' || h.side === 'R') this.pose.exprR[h.control] = 0;
          }
          this.meshDirty = true;
          this._syncUIFromPose();
        }
      } else if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'z') {
        e.preventDefault();
        if (e.shiftKey) this._redo(); else this._undo();
      }
    });
  }

  applyPreset(id) {
    const pr = PRESETS.find(p => p.id === id);
    if (!pr) return;
    this._pushUndo();
    this.activePreset = id;
    this.poseStart = clonePose(this.pose);
    this.poseTarget = makePresetPose(pr.expr, {
      gazeX: this.pose.gazeX,
      gazeY: this.pose.gazeY,
      headYaw: this.pose.headYaw,
      headPitch: this.pose.headPitch,
      headRoll: this.pose.headRoll,
    });
    this.poseTransition = 0;
    this.playing = false;
    this._updatePlayBtn();
    document.querySelectorAll('.preset-card').forEach(c => {
      c.classList.toggle('active', c.dataset.preset === id);
    });
  }

  _pushUndo() {
    this.undoStack.push(clonePose(this.pose));
    if (this.undoStack.length > 40) this.undoStack.shift();
    this.redoStack.length = 0;
    this._updateUndoButtons();
  }
  _undo() {
    if (!this.undoStack.length) return;
    this.redoStack.push(clonePose(this.pose));
    this.pose = this.undoStack.pop();
    this.meshDirty = true;
    this._syncUIFromPose();
    this._updateUndoButtons();
  }
  _redo() {
    if (!this.redoStack.length) return;
    this.undoStack.push(clonePose(this.pose));
    this.pose = this.redoStack.pop();
    this.meshDirty = true;
    this._syncUIFromPose();
    this._updateUndoButtons();
  }
  _updateUndoButtons() {
    document.getElementById('btn-undo').disabled = this.undoStack.length === 0;
    document.getElementById('btn-redo').disabled = this.redoStack.length === 0;
  }

  _syncUIFromPose() {
    for (const k of ALL_SLIDER_KEYS) {
      const v = this.symmetry === 'L' ? this.pose.exprL[k]
              : this.symmetry === 'R' ? this.pose.exprR[k]
              : 0.5 * ((this.pose.exprL[k] || 0) + (this.pose.exprR[k] || 0));
      const pct = Math.round((v || 0) * 100);
      const sl = document.getElementById(`sl-${k}`);
      const val = document.getElementById(`val-${k}`);
      if (sl) sl.value = pct;
      if (val) val.textContent = `${pct}%`;
    }
    for (const [id, key] of [['gazeX','gazeX'], ['gazeY','gazeY'], ['headYaw','headYaw'], ['headPitch','headPitch'], ['headRoll','headRoll']]) {
      const sl = document.getElementById(`sl-${id}`);
      const val = document.getElementById(`val-${id}`);
      if (sl) sl.value = this.pose[key];
      if (val) val.textContent = `${Math.round(this.pose[key])}°`;
    }
    document.querySelectorAll('.preset-card').forEach(c => {
      c.classList.toggle('active', c.dataset.preset === this.activePreset);
    });
  }

  _getKeyframes() {
    return this.perfMode === 'demo' ? DEMO_KEYFRAMES : this.customKeyframes;
  }

  _renderTimelineKeys() {
    const keysEl = document.getElementById('tl-keys');
    keysEl.innerHTML = '';
    for (const kf of this._getKeyframes()) {
      const d = document.createElement('div');
      d.className = 'tl-key';
      d.style.left = `${(kf.t / this.duration) * 100}%`;
      d.title = `Key @ ${kf.t.toFixed(2)}s`;
      d.addEventListener('click', (ev) => {
        ev.stopPropagation();
        this.time = kf.t;
        this.pose = clonePose(kf.pose);
        this.meshDirty = true;
        this._syncUIFromPose();
        this._updateTimelineUI();
      });
      keysEl.appendChild(d);
    }
  }

  _evaluateTimelineAt(t) {
    const kfs = this._getKeyframes();
    if (!kfs.length) return;
    if (t <= kfs[0].t) {
      this.pose = clonePose(kfs[0].pose);
    } else if (t >= kfs[kfs.length - 1].t) {
      this.pose = clonePose(kfs[kfs.length - 1].pose);
    } else {
      for (let i = 0; i < kfs.length - 1; i++) {
        if (t >= kfs[i].t && t <= kfs[i + 1].t) {
          const u = (t - kfs[i].t) / Math.max(1e-5, kfs[i + 1].t - kfs[i].t);
          const smooth = u * u * (3 - 2 * u); // cubic smoothstep
          this.pose = lerpPose(kfs[i].pose, kfs[i + 1].pose, smooth);
          break;
        }
      }
    }
    this.meshDirty = true;
    this._syncUIFromPose();
  }

  _updateTimelineUI() {
    document.getElementById('timecode').textContent =
      `${this.time.toFixed(2).padStart(5, '0')} / ${this.duration.toFixed(2)}`;
    document.getElementById('tl-playhead').style.left = `${(this.time / this.duration) * 100}%`;
  }

  _updatePlayBtn() {
    document.getElementById('btn-play').textContent = this.playing ? '❚❚' : '▶';
  }

  _exportJSON() {
    const payload = {
      avatar: this.rig.meta.name,
      model: this.rig.meta.model,
      pose: this.pose,
      keyframes: this._getKeyframes(),
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = `${(this.rig.meta.name || 'avatar').toLowerCase()}_expression_pose.json`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }

  _computeCamera() {
    const maxDpr = this.hdRetina ? 2.0 : 1.25;
    const dpr = Math.min(window.devicePixelRatio || 1, maxDpr);
    const cssW = this.vpPane.clientWidth;
    const cssH = this.vpPane.clientHeight;
    const w = Math.max(1, Math.round(cssW * dpr));
    const h = Math.max(1, Math.round(cssH * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }

    // Smooth camera damping
    const damp = 0.16;
    this.cam.yaw += (this.camTarget.yaw - this.cam.yaw) * damp;
    this.cam.pitch += (this.camTarget.pitch - this.cam.pitch) * damp;
    this.cam.dist += (this.camTarget.dist - this.cam.dist) * damp;
    this.cam.targetY += (this.camTarget.targetY - this.cam.targetY) * damp;

    const cp = Math.cos(this.cam.pitch);
    const sp = Math.sin(this.cam.pitch);
    const sy = Math.sin(this.cam.yaw);
    const cy = Math.cos(this.cam.yaw);
    const camPos = new Float32Array([
      this.cam.dist * cp * sy,
      this.cam.targetY + this.cam.dist * sp,
      this.cam.dist * cp * cy,
    ]);
    const target = [0, this.cam.targetY, 0];
    const view = mat4LookAt(camPos, target, [0, 1, 0]);
    const proj = mat4Perspective(this.fovY, w / h, 0.05, 10.0);

    document.getElementById('zoom-label').textContent = `${Math.round((0.56 / this.cam.dist) * 100)}%`;
    return { view, proj, camPos, cssW, cssH };
  }

  _triggerSort(force) {
    if (!this._lastView) return;
    const v = this._lastView;
    const viewZ = [v[2], v[6], v[10], v[14]];
    // Quantize camera direction lightly (~1 deg) to avoid redundant worker sorts during gentle micro-damping
    const camKey = `${Math.round(viewZ[0] * 60)},${Math.round(viewZ[1] * 60)},${Math.round(viewZ[2] * 60)}`;
    if (!force && !this.sortNeedsTriUpdate && camKey === this.lastSortCamKey) return;

    if (this.sortBusy) {
      this.sortPending = true;
      return;
    }
    this.sortBusy = true;
    this.lastSortCamKey = camKey;
    const req = { type: 'sort', viewZ, reqId: ++this.reqId };
    const transfers = [];
    if (this.sortNeedsTriUpdate) {
      const copy = new Float32Array(this.rig.triTexData);
      req.triTexData = copy.buffer;
      transfers.push(copy.buffer);
      this.sortNeedsTriUpdate = false;
    }
    this.sortWorker.postMessage(req, transfers);
  }

  _updateModelBadge() {
    if (!this._meta) return;
    const el = document.getElementById('meta-model');
    if (this.hairMode === 'fine' && this.fineHair) {
      const hm = this.fineHair.meta;
      el.textContent = `MV Hair · ${(hm.numStrands / 1000).toFixed(0)}k strands`;
    } else {
      const shortModel = (this._meta.model || 'GNM v4 · 3DGS').replace('GNM v4 · 4K PBR + SH-1 Hair', '4K PBR · SH-1');
      el.textContent = `${shortModel} · ${(this._meta.numGaussians / 1000).toFixed(1)}k`;
    }
  }

  _frame(now) {
    requestAnimationFrame((t) => this._frame(t));
    const dt = Math.min(0.05, (now - this.lastFrameTime) / 1000);
    this.lastFrameTime = now;

    // Smooth preset transition
    if (this.poseTarget && this.poseTransition < 1) {
      this.poseTransition = Math.min(1, this.poseTransition + dt * 4.5);
      const u = this.poseTransition;
      const ease = 1 - Math.pow(1 - u, 3);
      this.pose = lerpPose(this.poseStart, this.poseTarget, ease);
      this.meshDirty = true;
      this._syncUIFromPose();
      if (this.poseTransition >= 1) this.poseTarget = null;
    }

    // Timeline playback
    if (this.playing) {
      this.time = (this.time + dt) % this.duration;
      this._evaluateTimelineAt(this.time);
      this._updateTimelineUI();
    }

    const { view, proj, camPos, cssW, cssH } = this._computeCamera();
    this._lastView = view;

    // Compose live render pose (only dirty when pose actually changes — ZERO idle CPU/GPU stalls!)
    let renderPose = this.pose;
    let extraDirty = false;
    if (this.autoAlive && !this.playing && !this.webcam?.active && !this.draggingHandle) {
      const tSec = now * 0.001;
      if (this.blinkPhase < 0 && tSec >= this.nextBlinkAt) {
        this.blinkPhase = 0;
      }
      if (this.blinkPhase >= 0) {
        this.blinkPhase += dt / 0.22;
        if (this.blinkPhase >= 1) {
          this.blinkPhase = -1;
          this.nextBlinkAt = tSec + 3.4 + Math.random() * 2.6;
          extraDirty = true; // return cleanly to open eyes
        } else {
          renderPose = clonePose(this.pose);
          const b = Math.sin(this.blinkPhase * Math.PI);
          renderPose.exprL.blink = Math.max(renderPose.exprL.blink || 0, b);
          renderPose.exprR.blink = Math.max(renderPose.exprR.blink || 0, b);
          extraDirty = true;
        }
      }
    }

    if (this.eyesLookAtCam && !this.webcam?.active) {
      if (renderPose === this.pose) renderPose = clonePose(this.pose);
      const R2D = 180 / Math.PI;
      const desiredYaw = Math.max(-30, Math.min(30, this.cam.yaw * R2D - renderPose.headYaw * 0.75));
      const desiredPitch = Math.max(-20, Math.min(20, this.cam.pitch * R2D + renderPose.headPitch * 0.65));
      if (Math.abs(desiredYaw - (this._lastLookYaw || 0)) > 0.1 || Math.abs(desiredPitch - (this._lastLookPitch || 0)) > 0.1) {
        this._lastLookYaw = desiredYaw;
        this._lastLookPitch = desiredPitch;
        renderPose.gazeX = desiredYaw;
        renderPose.gazeY = desiredPitch;
        extraDirty = true;
      }
    }

    if (this.meshDirty || extraDirty) {
      this.rig.update(renderPose);
      this.renderer.uploadDeformedMesh();
      this.meshDirty = false;
      this.sortNeedsTriUpdate = true;
    }

    // Hair is 100% locked to the live deforming scalp (zero lag or detachment)
    this._hairLag[0] = 0;
    this._hairLag[1] = 0;
    this._hairLag[2] = 0;

    if (this.mode === 'portrait' && this.hairMode === '3dgs') {
      this._triggerSort(false);
    }

    this.renderer.render({
      view,
      proj,
      camPos,
      mode: this.mode,
      hybridEyes: this.hybridEyes,
      showSplats: this.showSplats,
      hairMode: this.hairMode,
    });

    // Update projected 2D on-face handle coordinates
    if (this.showHandles) {
      const verts = this.rig.deformedVerts;
      const frontVisible = Math.cos(this.cam.yaw - (renderPose.headYaw * Math.PI / 180)) > -0.15;
      for (const item of this.handleEls) {
        if (!frontVisible) {
          item.el.classList.add('hidden');
          continue;
        }
        const i3 = item.def.vert * 3;
        const p = [verts[i3], verts[i3 + 1], verts[i3 + 2]];
        const s = projectPoint(p, view, proj, cssW, cssH);
        if (!s || s.x < 0 || s.x > cssW || s.y < 0 || s.y > cssH) {
          item.el.classList.add('hidden');
        } else {
          item.el.classList.remove('hidden');
          item.el.style.left = `${s.x.toFixed(1)}px`;
          item.el.style.top = `${s.y.toFixed(1)}px`;
        }
      }
    }

    // FPS readout every 400ms
    this.fpsFrames++;
    if (now - this.fpsLast >= 400) {
      const fps = Math.round((this.fpsFrames * 1000) / (now - this.fpsLast));
      document.getElementById('fps-badge').textContent = `${fps} FPS`;
      this.fpsFrames = 0;
      this.fpsLast = now;
    }
  }
}

window.addEventListener('DOMContentLoaded', () => {
  window.studio = new StudioApp();
});
