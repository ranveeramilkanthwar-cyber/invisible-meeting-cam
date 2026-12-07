// Real-time GPU Vision Engine:
// - MediaPipe ImageSegmenter (selfie_segmenter_landscape, confidence mask)
// - MediaPipe HandLandmarker (Thanos Thumb+Middle Finger Snap detector)
// - Continuous Clean-Background Plate Learner + Unknown-Region Inpainting

const TASKS_VISION_URL =
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/vision_bundle.mjs";
const WASM_BASE_URL =
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/wasm";
const SEGMENTER_MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter_landscape/float16/latest/selfie_segmenter_landscape.tflite";
const HAND_MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task";

export class VisionEngine {
  constructor(width = 1280, height = 720) {
    this.width = width;
    this.height = height;
    this.segmenter = null;
    this.handLandmarker = null;
    this.ready = false;

    // Snap gesture state per hand index
    this.handStates = new Map();
    this.lastSnapTime = -9999;
    this.snapCooldownMs = 1500;
    this.snapStatus = "Ready"; // "Ready" | "Snap Cocked!" | "Cooldown"

    // Clean background plate (1280x720)
    this.bgCanvas = document.createElement("canvas");
    this.bgCanvas.width = width;
    this.bgCanvas.height = height;
    this.bgCtx = this.bgCanvas.getContext("2d", { willReadFrequently: true });
    this.bgData = this.bgCtx.createImageData(width, height);
    this.knownMask = new Uint8Array(width * height); // 0 = unknown, 1 = learned
    this.hasManualSnapshot = false;

    // Optional mic snap transient detector
    this.micEnabled = false;
    this.micAnalyser = null;
    this.micData = null;
    this.micRollingAvg = 0.02;
  }

  async init(onStatus) {
    onStatus?.("Loading GPU Selfie Segmenter & Hand Snap models…");
    const visionModule = await import(TASKS_VISION_URL);
    const { FilesetResolver, ImageSegmenter, HandLandmarker } = visionModule;
    const vision = await FilesetResolver.forVisionTasks(WASM_BASE_URL);

    const createSeg = async (delegate) =>
      ImageSegmenter.createFromOptions(vision, {
        baseOptions: { modelAssetPath: SEGMENTER_MODEL_URL, delegate },
        runningMode: "VIDEO",
        outputCategoryMask: false,
        outputConfidenceMasks: true,
      });

    const createHand = async (delegate) =>
      HandLandmarker.createFromOptions(vision, {
        baseOptions: { modelAssetPath: HAND_MODEL_URL, delegate },
        runningMode: "VIDEO",
        numHands: 2,
        minHandDetectionConfidence: 0.42,
        minHandPresenceConfidence: 0.42,
        minTrackingConfidence: 0.4,
      });

    try {
      [this.segmenter, this.handLandmarker] = await Promise.all([
        createSeg("GPU"),
        createHand("GPU"),
      ]);
    } catch {
      [this.segmenter, this.handLandmarker] = await Promise.all([
        createSeg("CPU"),
        createHand("CPU"),
      ]);
    }

    this.ready = true;
  }

  async enableMicSnap(enabled) {
    this.micEnabled = enabled;
    if (!enabled || this.micAnalyser) return;
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true, video: false });
      const ctx = new (window.AudioContext || window.webkitAudioContext)();
      const src = ctx.createMediaStreamSource(stream);
      this.micAnalyser = ctx.createAnalyser();
      this.micAnalyser.fftSize = 512;
      src.connect(this.micAnalyser);
      this.micData = new Uint8Array(this.micAnalyser.frequencyBinCount);
    } catch {
      this.micEnabled = false;
    }
  }

  _checkMicSnapTransient() {
    if (!this.micEnabled || !this.micAnalyser || !this.micData) return false;
    this.micAnalyser.getByteTimeDomainData(this.micData);
    let peak = 0;
    for (let i = 0; i < this.micData.length; i++) {
      const amp = Math.abs((this.micData[i] - 128) / 128);
      if (amp > peak) peak = amp;
    }
    const triggered = peak > Math.max(0.28, this.micRollingAvg * 4.2);
    this.micRollingAvg = this.micRollingAvg * 0.94 + peak * 0.06;
    return triggered;
  }

  captureCleanSnapshot(sourceCanvas) {
    this.bgCtx.drawImage(sourceCanvas, 0, 0, this.width, this.height);
    this.bgData = this.bgCtx.getImageData(0, 0, this.width, this.height);
    this.knownMask.fill(1);
    this.hasManualSnapshot = true;
  }

  // Learns clean room pixels whenever person confidence < 0.08
  updateBackgroundPlate(frameImageData, confMask, maskW, maskH, autoLearn = true) {
    if (!autoLearn && this.hasManualSnapshot) return;
    const src = frameImageData.data;
    const dst = this.bgData.data;
    const W = this.width;
    const H = this.height;
    const scaleX = maskW / W;
    const scaleY = maskH / H;

    for (let y = 0; y < H; y++) {
      const my = Math.min(maskH - 1, (y * scaleY) | 0);
      const mRow = my * maskW;
      const rowOff = y * W;
      for (let x = 0; x < W; x++) {
        const mx = Math.min(maskW - 1, (x * scaleX) | 0);
        const conf = confMask[mRow + mx];
        if (conf > 0.08) continue;

        const idx = rowOff + x;
        const p = idx * 4;
        if (this.knownMask[idx] === 0) {
          dst[p] = src[p];
          dst[p + 1] = src[p + 1];
          dst[p + 2] = src[p + 2];
          dst[p + 3] = 255;
          this.knownMask[idx] = 1;
        } else if (autoLearn) {
          dst[p] = (dst[p] * 0.93 + src[p] * 0.07) | 0;
          dst[p + 1] = (dst[p + 1] * 0.93 + src[p + 1] * 0.07) | 0;
          dst[p + 2] = (dst[p + 2] * 0.93 + src[p + 2] * 0.07) | 0;
          dst[p + 3] = 255;
        }
      }
    }
  }

  // Fills any remaining unseen background pixels (if user never moved before snapping)
  // by diffusing nearest learned room colors inward so there is no black cutout.
  inpaintUnknownBackground() {
    const W = this.width;
    const H = this.height;
    const dst = this.bgData.data;
    const known = this.knownMask;

    // Horizontal left->right and right->left fill pass
    for (let y = 0; y < H; y++) {
      const row = y * W;
      let lastKnown = -1;
      for (let x = 0; x < W; x++) {
        const i = row + x;
        if (known[i]) {
          lastKnown = i;
        } else if (lastKnown !== -1) {
          const sp = lastKnown * 4;
          const dp = i * 4;
          dst[dp] = dst[sp];
          dst[dp + 1] = dst[sp + 1];
          dst[dp + 2] = dst[sp + 2];
          dst[dp + 3] = 255;
          known[i] = 1;
        }
      }
      lastKnown = -1;
      for (let x = W - 1; x >= 0; x--) {
        const i = row + x;
        if (known[i]) {
          lastKnown = i;
        } else if (lastKnown !== -1) {
          const sp = lastKnown * 4;
          const dp = i * 4;
          dst[dp] = dst[sp];
          dst[dp + 1] = dst[sp + 1];
          dst[dp + 2] = dst[sp + 2];
          dst[dp + 3] = 255;
          known[i] = 1;
        }
      }
    }

    // Vertical fill pass for rows that were 100% occluded
    for (let x = 0; x < W; x++) {
      let lastKnown = -1;
      for (let y = 0; y < H; y++) {
        const i = y * W + x;
        if (known[i]) {
          lastKnown = i;
        } else if (lastKnown !== -1) {
          const sp = lastKnown * 4;
          const dp = i * 4;
          dst[dp] = dst[sp];
          dst[dp + 1] = dst[sp + 1];
          dst[dp + 2] = dst[sp + 2];
          dst[dp + 3] = 255;
          known[i] = 1;
        }
      }
    }
  }

  detectThanosSnap(hands, now, mirror = true) {
    if (now - this.lastSnapTime < this.snapCooldownMs) {
      this.snapStatus = "Cooldown…";
      return { snapped: false, handPos: null };
    }

    const micSpike = this._checkMicSnapTransient();
    let snapped = false;
    let cockedHandPos = null;

    hands.forEach((landmarks, idx) => {
      const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
      const wrist = landmarks[0];
      const thumbTip = landmarks[4];
      const indexPip = landmarks[6];
      const indexTip = landmarks[8];
      const middleMcp = landmarks[9];
      const middleTip = landmarks[12];

      const palmSize = Math.max(0.05, dist(wrist, middleMcp));
      const thumbMiddleRatio = dist(thumbTip, middleTip) / palmSize;
      const middleToPalmRatio = dist(middleTip, middleMcp) / palmSize;
      const indexExtended = dist(wrist, indexTip) > dist(wrist, indexPip) * 0.96;

      let st = this.handStates.get(idx);
      if (!st) {
        st = { cockedAt: 0, prevThumbMid: thumbMiddleRatio, lastMidToPalm: middleToPalmRatio };
        this.handStates.set(idx, st);
      }

      // Cocked Thanos snap pose: thumb + middle finger pinched together
      const isCockedPose = thumbMiddleRatio < 0.44 && indexExtended;
      if (isCockedPose) {
        st.cockedAt = now;
        cockedHandPos = {
          nx: mirror ? 1 - thumbTip.x : thumbTip.x,
          ny: thumbTip.y,
        };
      }

      // Snap release: was cocked within last 380ms and snapped open
      const recentlyCocked = now - st.cockedAt < 380 && st.cockedAt > 0;
      const rapidSeparation = thumbMiddleRatio - st.prevThumbMid > 0.14;
      const middleDropped = middleToPalmRatio < st.lastMidToPalm - 0.08;

      if (
        recentlyCocked &&
        ((thumbMiddleRatio > 0.64 && (rapidSeparation || middleDropped || now - st.cockedAt < 260)) ||
          micSpike)
      ) {
        snapped = true;
        st.cockedAt = 0;
        this.lastSnapTime = now;
      }

      st.prevThumbMid = thumbMiddleRatio;
      st.lastMidToPalm = middleToPalmRatio;
    });

    if (snapped) {
      this.snapStatus = "BLIP TRIGGERED!";
    } else if (cockedHandPos) {
      this.snapStatus = "Snap Cocked 👌";
    } else {
      this.snapStatus = "Ready";
    }

    return { snapped, handPos: cockedHandPos };
  }

  processFrame(video, now, mirror = true) {
    if (!this.ready || !video || video.readyState < 2) return null;

    const segResult = this.segmenter.segmentForVideo(video, now);
    const confMaskObj = segResult?.confidenceMasks?.[0];
    let confArray = null;
    let maskW = 0;
    let maskH = 0;

    if (confMaskObj) {
      maskW = confMaskObj.width;
      maskH = confMaskObj.height;
      // Copy float32 confidence mask before closing
      confArray = new Float32Array(confMaskObj.getAsFloat32Array());
      confMaskObj.close();
    }

    const handResult = this.handLandmarker.detectForVideo(video, now);
    const hands = handResult?.landmarks || [];
    const snapInfo = this.detectThanosSnap(hands, now, mirror);

    return {
      confArray,
      maskW,
      maskH,
      hands,
      snapped: snapInfo.snapped,
      cockedPos: snapInfo.handPos,
    };
  }
}
