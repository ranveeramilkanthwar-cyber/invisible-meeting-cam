// Procedural Web Audio API sound FX for the Thanos Snap & Avengers Blip

export class BlipAudio {
  constructor() {
    this.ctx = null;
    this.muted = false;
  }

  _ensureCtx() {
    if (this.muted) return null;
    if (!this.ctx) {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      if (!AudioCtx) return null;
      this.ctx = new AudioCtx();
    }
    if (this.ctx.state === "suspended") {
      this.ctx.resume().catch(() => {});
    }
    return this.ctx;
  }

  playDisintegrate() {
    const ctx = this._ensureCtx();
    if (!ctx) return;
    const now = ctx.currentTime;

    // 1. Sharp metallic/gauntlet finger snap transient
    const snapOsc = ctx.createOscillator();
    const snapGain = ctx.createGain();
    snapOsc.type = "triangle";
    snapOsc.frequency.setValueAtTime(1650, now);
    snapOsc.frequency.exponentialRampToValueAtTime(180, now + 0.065);
    snapGain.gain.setValueAtTime(0.28, now);
    snapGain.gain.exponentialRampToValueAtTime(0.001, now + 0.08);
    snapOsc.connect(snapGain).connect(ctx.destination);
    snapOsc.start(now);
    snapOsc.stop(now + 0.09);

    // 2. Deep cosmic sub-bass drop
    const subOsc = ctx.createOscillator();
    const subGain = ctx.createGain();
    subOsc.type = "sine";
    subOsc.frequency.setValueAtTime(140, now + 0.02);
    subOsc.frequency.exponentialRampToValueAtTime(36, now + 1.1);
    subGain.gain.setValueAtTime(0.24, now + 0.02);
    subGain.gain.exponentialRampToValueAtTime(0.001, now + 1.25);
    subOsc.connect(subGain).connect(ctx.destination);
    subOsc.start(now + 0.02);
    subOsc.stop(now + 1.3);

    // 3. Wind-blown ash noise shimmer
    const bufSize = Math.floor(ctx.sampleRate * 1.6);
    const noiseBuf = ctx.createBuffer(1, bufSize, ctx.sampleRate);
    const ch = noiseBuf.getChannelData(0);
    for (let i = 0; i < bufSize; i++) {
      ch[i] = (Math.random() * 2 - 1) * (1 - i / bufSize);
    }
    const noiseSrc = ctx.createBufferSource();
    noiseSrc.buffer = noiseBuf;
    const filter = ctx.createBiquadFilter();
    filter.type = "bandpass";
    filter.frequency.setValueAtTime(900, now);
    filter.frequency.exponentialRampToValueAtTime(2400, now + 1.4);
    filter.Q.value = 1.4;
    const nGain = ctx.createGain();
    nGain.gain.setValueAtTime(0.01, now);
    nGain.gain.linearRampToValueAtTime(0.16, now + 0.25);
    nGain.gain.exponentialRampToValueAtTime(0.001, now + 1.6);
    noiseSrc.connect(filter).connect(nGain).connect(ctx.destination);
    noiseSrc.start(now);
  }

  playReappear() {
    const ctx = this._ensureCtx();
    if (!ctx) return;
    const now = ctx.currentTime;

    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = "sine";
    osc.frequency.setValueAtTime(110, now);
    osc.frequency.exponentialRampToValueAtTime(520, now + 0.9);
    gain.gain.setValueAtTime(0.02, now);
    gain.gain.linearRampToValueAtTime(0.18, now + 0.55);
    gain.gain.exponentialRampToValueAtTime(0.001, now + 1.15);
    osc.connect(gain).connect(ctx.destination);
    osc.start(now);
    osc.stop(now + 1.2);
  }
}
