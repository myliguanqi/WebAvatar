// Live Webcam Performance Capture via MediaPipe Face Landmarker (lazy-loaded on demand)

export class WebcamDriver {
  constructor(videoEl, onPose, onStatus) {
    this.videoEl = videoEl;
    this.onPose = onPose;
    this.onStatus = onStatus;
    this.active = false;
    this.landmarker = null;
    this.stream = null;
    this.rafId = 0;
    this.lastVideoTime = -1;
  }

  async start() {
    if (this.active) return;
    this.onStatus('Loading tracker...');
    try {
      if (!this.landmarker) {
        const vision = await import('https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/vision_bundle.mjs');
        const fileset = await vision.FilesetResolver.forVisionTasks(
          'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/wasm'
        );
        this.landmarker = await vision.FaceLandmarker.createFromOptions(fileset, {
          baseOptions: {
            modelAssetPath:
              'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task',
            delegate: 'GPU',
          },
          runningMode: 'VIDEO',
          numFaces: 1,
          outputFaceBlendshapes: true,
          outputFacialTransformationMatrixes: true,
        });
      }

      this.stream = await navigator.mediaDevices.getUserMedia({
        video: { width: 640, height: 480, facingMode: 'user' },
        audio: false,
      });
      this.videoEl.srcObject = this.stream;
      await this.videoEl.play();
      this.active = true;
      this.onStatus('Live');
      this._loop();
    } catch (err) {
      this.stop();
      this.onStatus('Webcam');
      alert(`Webcam tracker could not start: ${err.message || err}`);
    }
  }

  stop() {
    this.active = false;
    if (this.rafId) cancelAnimationFrame(this.rafId);
    this.rafId = 0;
    if (this.stream) {
      for (const t of this.stream.getTracks()) t.stop();
      this.stream = null;
    }
    this.videoEl.srcObject = null;
    this.onStatus('Webcam');
  }

  _loop() {
    if (!this.active) return;
    this.rafId = requestAnimationFrame(() => this._loop());
    if (this.videoEl.readyState < 2) return;
    const t = this.videoEl.currentTime;
    if (t === this.lastVideoTime) return;
    this.lastVideoTime = t;

    const res = this.landmarker.detectForVideo(this.videoEl, performance.now());
    if (!res.faceBlendshapes || !res.faceBlendshapes.length) return;

    const bs = {};
    for (const c of res.faceBlendshapes[0].categories) {
      bs[c.categoryName] = c.score;
    }

    // Map ARKit 52 blendshapes -> our GNM v4 bilateral Studio controls
    const clamp01 = (v) => Math.max(0, Math.min(1, v));
    const exprL = {
      smile: clamp01((bs.mouthSmileLeft || 0) * 1.15),
      jaw_open: clamp01((bs.jawOpen || 0) * 1.25),
      pucker: clamp01((bs.mouthPucker || 0) * 1.15),
      mouth_round: clamp01((bs.mouthFunnel || 0) * 1.15),
      frown: clamp01((bs.mouthFrownLeft || 0) * 1.2),
      brow_lift: clamp01(Math.max(bs.browInnerUp || 0, bs.browOuterUpLeft || 0) * 1.2),
      brow_knit: clamp01((bs.browDownLeft || 0) * 1.25),
      blink: clamp01((bs.eyeBlinkLeft || 0) * 1.15),
      squint: clamp01(Math.max(bs.eyeSquintLeft || 0, bs.cheekSquintLeft || 0) * 1.2),
      nose_wrinkle: clamp01((bs.noseSneerLeft || 0) * 1.3),
      grin: clamp01((bs.mouthStretchLeft || 0) * 1.1),
      cheek_puff: clamp01((bs.cheekPuff || 0) * 1.2),
      lip_tight: clamp01((bs.mouthPressLeft || 0) * 1.1),
      jaw_left: clamp01((bs.jawLeft || 0) * 1.2),
      jaw_right: clamp01((bs.jawRight || 0) * 1.2),
    };
    const exprR = {
      ...exprL,
      smile: clamp01((bs.mouthSmileRight || 0) * 1.15),
      frown: clamp01((bs.mouthFrownRight || 0) * 1.2),
      brow_lift: clamp01(Math.max(bs.browInnerUp || 0, bs.browOuterUpRight || 0) * 1.2),
      brow_knit: clamp01((bs.browDownRight || 0) * 1.25),
      blink: clamp01((bs.eyeBlinkRight || 0) * 1.15),
      squint: clamp01(Math.max(bs.eyeSquintRight || 0, bs.cheekSquintRight || 0) * 1.2),
      nose_wrinkle: clamp01((bs.noseSneerRight || 0) * 1.3),
      grin: clamp01((bs.mouthStretchRight || 0) * 1.1),
      lip_tight: clamp01((bs.mouthPressRight || 0) * 1.1),
    };

    // Eye gaze (deg)
    const lookL = ((bs.eyeLookOutLeft || 0) + (bs.eyeLookInRight || 0)) * 0.5;
    const lookR = ((bs.eyeLookInLeft || 0) + (bs.eyeLookOutRight || 0)) * 0.5;
    const lookU = ((bs.eyeLookUpLeft || 0) + (bs.eyeLookUpRight || 0)) * 0.5;
    const lookD = ((bs.eyeLookDownLeft || 0) + (bs.eyeLookDownRight || 0)) * 0.5;
    const gazeX = (lookL - lookR) * 32;
    const gazeY = (lookU - lookD) * 24;

    // Head pose from 4x4 facial transformation matrix
    let headYaw = 0, headPitch = 0, headRoll = 0;
    if (res.facialTransformationMatrixes && res.facialTransformationMatrixes.length) {
      const m = res.facialTransformationMatrixes[0].data; // column-major 4x4
      const R2D = 180 / Math.PI;
      headYaw = Math.max(-42, Math.min(42, Math.atan2(-m[2], m[10]) * R2D));
      headPitch = Math.max(-26, Math.min(26, Math.asin(Math.max(-1, Math.min(1, m[6]))) * R2D));
      headRoll = Math.max(-24, Math.min(24, -Math.atan2(m[4], m[5]) * R2D));
    }

    this.onPose({ exprL, exprR, gazeX, gazeY, headYaw, headPitch, headRoll });
  }
}
