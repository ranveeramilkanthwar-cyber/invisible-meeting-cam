import { probeHardware } from "./hardware.js";
import { VisionEngine } from "./vision.js";
import { BlipEffect } from "./blip_fx.js";
import { BlipAudio } from "./audio.js";

const WORK_W = 640;
const WORK_H = 360;
const OUT_W = 1280;
const OUT_H = 720;

class ThanosSnapApp {
  constructor() {
    this.cleanMode = new URLSearchParams(window.location.search).get("clean") === "1";
    if (this.cleanMode) {
      document.body.classList.add("clean-mode");
    }

    this.video = document.getElementById("webcam");
    this.outCanvas = document.getElementById("outputCanvas");
    this.outCtx = this.outCanvas.getContext("2d");

    // 640x360 scratch canvas for fast camera readback + background plate learning
    this.liveCanvas = document.createElement("canvas");
    this.liveCanvas.width = WORK_W;
    this.liveCanvas.height = WORK_H;
    this.liveCtx = this.liveCanvas.getContext("2d", { willReadFrequently: true });

    this.vision = new VisionEngine(WORK_W, WORK_H);
    this.blip = new BlipEffect(WORK_W, WORK_H, OUT_W, OUT_H);
    this.audio = new BlipAudio();

    this.el = {
      stateBadge: document.getElementById("stateBadge"),
      gpuBadge: document.getElementById("gpuBadge"),
      npuBadge: document.getElementById("npuBadge"),
      fpsBadge: document.getElementById("fpsBadge"),
      snapBadge: document.getElementById("snapBadge"),
      btnCaptureBg: document.getElementById("btnCaptureBg"),
      btnManualSnap: document.getElementById("btnManualSnap"),
      btnCleanPopup: document.getElementById("btnCleanPopup"),
      btnObsGuide: document.getElementById("btnObsGuide"),
      btnMute: document.getElementById("btnMute"),
      countdownOverlay: document.getElementById("countdownOverlay"),
      countdownNum: document.getElementById("countdownNum"),
      toast: document.getElementById("toast"),
      startModal: document.getElementById("startModal"),
      initStatus: document.getElementById("initStatus"),
      initText: document.getElementById("initText"),
      btnStart: document.getElementById("btnStart"),
      obsModal: document.getElementById("obsModal"),
      btnCopyCleanUrl: document.getElementById("btnCopyCleanUrl"),
      btnCloseObs: document.getElementById("btnCloseObs"),
      chkMirror: document.getElementById("chkMirror"),
      chkAutoBg: document.getElementById("chkAutoBg"),
      chkMicSnap: document.getElementById("chkMicSnap"),
      rngDust: document.getElementById("rngDust"),
      rngFeather: document.getElementById("rngFeather"),
    };

    this.running = false;
    this.mirror = true;
    this.autoLearnBg = true;
    this.lastVideoTime = -1;
    this.lastTime = performance.now();
    this.fps = 60;
    this.toastTimer = 0;
    this.bgCountdownTimer = 0;
    this.lastSegMask = null;
    this.lastMaskW = 0;
    this.lastMaskH = 0;
    this.lastCockedPos = null;

    this._bindUI();
    this._probeHW();

    if (this.cleanMode) {
      this.el.startModal.classList.add("hidden");
      this.start();
    }
  }

  async _probeHW() {
    const hw = await probeHardware();
    this.el.gpuBadge.textContent = hw.gpuLabel;
    this.el.npuBadge.textContent = hw.npuLabel;
  }

  _bindUI() {
    this.el.btnStart.addEventListener("click", () => this.start());
    this.el.btnManualSnap.addEventListener("click", () => this.triggerSnap());
    this.el.btnCaptureBg.addEventListener("click", () => this.startBgCountdown());

    this.el.btnCleanPopup.addEventListener("click", () => {
      const cleanUrl = `${window.location.origin}${window.location.pathname}?clean=1`;
      window.open(cleanUrl, "ThanosCleanFeed", "width=1280,height=720,menubar=no,toolbar=no");
    });

    this.el.btnObsGuide.addEventListener("click", () => {
      this.el.obsModal.classList.remove("hidden");
    });
    this.el.btnCloseObs.addEventListener("click", () => {
      this.el.obsModal.classList.add("hidden");
    });
    this.el.btnCopyCleanUrl.addEventListener("click", async () => {
      const cleanUrl = `${window.location.origin}${window.location.pathname}?clean=1`;
      await navigator.clipboard?.writeText(cleanUrl).catch(() => {});
      this.showToast("Copied Clean OBS URL!");
    });

    this.el.btnMute.addEventListener("click", () => {
      this.audio.muted = !this.audio.muted;
      this.el.btnMute.textContent = this.audio.muted ? "🔇" : "🔊";
    });

    this.el.chkMirror.addEventListener("change", (e) => {
      this.mirror = e.target.checked;
    });
    this.el.chkAutoBg.addEventListener("change", (e) => {
      this.autoLearnBg = e.target.checked;
    });
    this.el.chkMicSnap.addEventListener("change", (e) => {
      this.vision.enableMicSnap(e.target.checked);
    });
    this.el.rngDust.addEventListener("input", (e) => {
      this.blip.dustDensity = parseFloat(e.target.value);
    });
    this.el.rngFeather.addEventListener("input", (e) => {
      this.blip.feather = parseInt(e.target.value, 10);
    });

    window.addEventListener("keydown", (e) => {
      if (!this.running) return;
      if (e.code === "Space") {
        e.preventDefault();
        this.triggerSnap();
      } else if (e.key === "b" || e.key === "B") {
        this.startBgCountdown();
      }
    });
  }

  showToast(msg, duration = 2.0) {
    if (this.cleanMode) return;
    this.el.toast.textContent = msg;
    this.el.toast.classList.remove("hidden");
    this.toastTimer = duration;
  }

  startBgCountdown() {
    if (!this.running) return;
    this.bgCountdownTimer = 3.0;
    this.el.countdownOverlay.classList.remove("hidden");
    this.el.countdownNum.textContent = "3";
  }

  triggerSnap() {
    if (!this.running) return;
    if (this.blip.state === "VISIBLE" || this.blip.state === "REAPPEARING") {
      // Fill any unvisited spots behind the user before dissolving
      this.vision.inpaintUnknownBackground();
      this.blip.triggerSnap();
      this.audio.playDisintegrate();
      this.showToast("🫰 SNAP! Turning to dust…", 1.8);
    } else {
      this.blip.triggerSnap();
      this.audio.playReappear();
      this.showToast("🫰 SNAP! Re-materializing…", 1.8);
    }
  }

  async start() {
    this.el.initStatus.classList.remove("hidden");
    this.el.btnStart.disabled = true;

    try {
      this.el.initText.textContent = "Requesting camera access…";
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          width: { ideal: 1280 },
          height: { ideal: 720 },
          frameRate: { ideal: 60, min: 30 },
          facingMode: "user",
        },
        audio: false,
      });

      this.video.srcObject = stream;
      await new Promise((resolve) => {
        if (this.video.readyState >= 2) resolve();
        else this.video.onloadedmetadata = () => resolve();
      });
      await this.video.play();

      await this.vision.init((msg) => {
        this.el.initText.textContent = msg;
      });

      this.el.startModal.classList.add("hidden");
      this.el.initStatus.classList.add("hidden");
      this.running = true;
      this.lastTime = performance.now();
      this.showToast("Camera Ready! Step aside or click Capture Background, then Snap!", 3.2);
      requestAnimationFrame((t) => this._loop(t));
    } catch (err) {
      this.el.initText.textContent = `Camera error: ${err.message}`;
      this.el.btnStart.disabled = false;
    }
  }

  _drawLiveWorkFrame() {
    this.liveCtx.save();
    if (this.mirror) {
      this.liveCtx.translate(WORK_W, 0);
      this.liveCtx.scale(-1, 1);
    }
    this.liveCtx.drawImage(this.video, 0, 0, WORK_W, WORK_H);
    this.liveCtx.restore();
    return this.liveCtx.getImageData(0, 0, WORK_W, WORK_H);
  }

  _updateHUD() {
    if (this.cleanMode) return;
    this.el.fpsBadge.textContent = `${Math.round(this.fps)} FPS`;
    this.el.snapBadge.textContent = `Snap: ${this.vision.snapStatus}`;

    const vanished = this.blip.state === "INVISIBLE" || this.blip.state === "DISINTEGRATING";
    this.el.stateBadge.textContent =
      this.blip.state === "DISINTEGRATING"
        ? "BLIPPING…"
        : this.blip.state === "INVISIBLE"
        ? "INVISIBLE"
        : this.blip.state === "REAPPEARING"
        ? "RETURNING…"
        : "VISIBLE";
    this.el.stateBadge.className = `pill ${vanished ? "pill-vanished" : "pill-visible"}`;
  }

  _loop(now) {
    if (!this.running) return;

    const rawDt = Math.max(0.001, (now - this.lastTime) / 1000);
    const dt = Math.min(0.05, rawDt);
    this.lastTime = now;
    this.fps = this.fps * 0.9 + Math.min(120, 1 / rawDt) * 0.1;

    if (this.toastTimer > 0) {
      this.toastTimer -= dt;
      if (this.toastTimer <= 0) {
        this.el.toast.classList.add("hidden");
      }
    }

    // Background capture 3s countdown
    if (this.bgCountdownTimer > 0) {
      this.bgCountdownTimer -= dt;
      this.el.countdownNum.textContent = String(Math.max(1, Math.ceil(this.bgCountdownTimer)));
      if (this.bgCountdownTimer <= 0) {
        this.el.countdownOverlay.classList.add("hidden");
        this._drawLiveWorkFrame();
        this.vision.captureCleanSnapshot(this.liveCanvas);
        this.showToast("Clean Room Background Saved!", 2.2);
      }
    }

    const liveImg = this._drawLiveWorkFrame();

    if (this.video.currentTime !== this.lastVideoTime) {
      this.lastVideoTime = this.video.currentTime;
      const res = this.vision.processFrame(this.video, now, this.mirror);
      if (res) {
        if (res.confArray) {
          this.lastSegMask = res.confArray;
          this.lastMaskW = res.maskW;
          this.lastMaskH = res.maskH;

          // Only learn background while visible so dust/blank silhouettes don't corrupt plate
          if (this.blip.state === "VISIBLE") {
            this.vision.updateBackgroundPlate(
              liveImg,
              res.confArray,
              res.maskW,
              res.maskH,
              this.autoLearnBg
            );
          }
        }
        this.lastCockedPos = res.cockedPos;
        if (res.snapped) {
          this.triggerSnap();
        }
      }
    }

    this.blip.update(dt);
    this.blip.compositeAndDraw(
      this.outCtx,
      liveImg,
      this.vision.bgData,
      this.lastSegMask,
      this.lastMaskW,
      this.lastMaskH,
      this.lastCockedPos,
      this.cleanMode
    );

    this._updateHUD();
    requestAnimationFrame((t) => this._loop(t));
  }
}

window.addEventListener("DOMContentLoaded", () => {
  new ThanosSnapApp();
});
