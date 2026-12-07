// Avengers: Infinity War / Endgame "Blip" dust disintegration & reassembly engine.
// Composites live camera vs. clean room background at 640x360 and spawns thousands
// of sampled ash, charcoal, and glowing ember particles on the 1280x720 output canvas.

export class BlipEffect {
  constructor(workW = 640, workH = 360, outW = 1280, outH = 720) {
    this.workW = workW;
    this.workH = workH;
    this.outW = outW;
    this.outH = outH;

    this.state = "VISIBLE"; // "VISIBLE" | "DISINTEGRATING" | "INVISIBLE" | "REAPPEARING"
    this.progress = 0; // 0 = visible, 1.2 = fully dusted/invisible
    this.dustDensity = 2; // 1..3
    this.feather = 3;

    // Offscreen compositing buffers
    this.workCanvas = document.createElement("canvas");
    this.workCanvas.width = workW;
    this.workCanvas.height = workH;
    this.workCtx = this.workCanvas.getContext("2d", { willReadFrequently: true });
    this.outImg = this.workCtx.createImageData(workW, workH);

    // Particles pool (up to 4500 dust/ash flakes)
    this.particles = [];
    this.maxParticles = 4500;

    // Precomputed organic directional dissolve noise map in [0..1.12]
    this.noiseMap = this._buildDissolveMap(workW, workH);
  }

  _buildDissolveMap(W, H) {
    // Coarse value noise grid for chunky ash/flake dissolve pattern
    const gridW = 80;
    const gridH = 45;
    const coarse = new Float32Array(gridW * gridH);
    for (let i = 0; i < coarse.length; i++) {
      coarse[i] = Math.random();
    }

    const map = new Float32Array(W * H);
    for (let y = 0; y < H; y++) {
      const gy = (y / H) * (gridH - 1);
      const y0 = Math.floor(gy);
      const y1 = Math.min(gridH - 1, y0 + 1);
      const ty = gy - y0;

      for (let x = 0; x < W; x++) {
        const gx = (x / W) * (gridW - 1);
        const x0 = Math.floor(gx);
        const x1 = Math.min(gridW - 1, x0 + 1);
        const tx = gx - x0;

        const n00 = coarse[y0 * gridW + x0];
        const n10 = coarse[y0 * gridW + x1];
        const n01 = coarse[y1 * gridW + x0];
        const n11 = coarse[y1 * gridW + x1];
        const n0 = n00 + (n10 - n00) * tx;
        const n1 = n01 + (n11 - n01) * tx;
        const smoothNoise = n0 + (n1 - n0) * ty;

        // Micro grain noise
        const fine = ((Math.sin(x * 12.9898 + y * 78.233) * 43758.5453) % 1 + 1) % 1;

        // Sweep from top-right to bottom-left like Endgame/Infinity War wind
        const dir = 0.52 * (1 - x / W) + 0.26 * (y / H);
        map[y * W + x] = dir + smoothNoise * 0.24 + fine * 0.1;
      }
    }
    return map;
  }

  triggerSnap() {
    if (this.state === "VISIBLE" || this.state === "REAPPEARING") {
      this.state = "DISINTEGRATING";
      return "DISINTEGRATING";
    }
    this.state = "REAPPEARING";
    return "REAPPEARING";
  }

  update(dt) {
    if (this.state === "DISINTEGRATING") {
      this.progress += dt * 0.62;
      if (this.progress >= 1.18) {
        this.progress = 1.18;
        this.state = "INVISIBLE";
      }
    } else if (this.state === "REAPPEARING") {
      this.progress -= dt * 0.72;
      if (this.progress <= 0) {
        this.progress = 0;
        this.state = "VISIBLE";
      }
    }

    // Update wind-blown ash particles
    const scaleX = this.outW / this.workW;
    for (let i = this.particles.length - 1; i >= 0; i--) {
      const p = this.particles[i];
      if (p.inward) {
        // Reassembly: rush back toward target anchor
        p.x += (p.tx - p.x) * Math.min(1, dt * 5.2);
        p.y += (p.ty - p.y) * Math.min(1, dt * 5.2);
        p.life -= dt * 1.4;
      } else {
        // Disintegration: drift right & upward in swirling wind turbulence
        p.vx += (45 + Math.sin(p.y * 0.03 + p.seed) * 60) * dt;
        p.vy += (-35 + Math.cos(p.x * 0.02 + p.seed) * 45) * dt;
        p.x += p.vx * dt * scaleX * 0.5;
        p.y += p.vy * dt * scaleX * 0.5;
        p.life -= p.decay * dt;
      }
      if (p.life <= 0) {
        this.particles.splice(i, 1);
      }
    }
  }

  _spawnAshParticle(wx, wy, r, g, b, ember, inward) {
    if (this.particles.length >= this.maxParticles) return;
    const ox = (wx / this.workW) * this.outW;
    const oy = (wy / this.workH) * this.outH;

    // Tint toward ash/charcoal or glowing Thanos ember
    const pr = ember ? 255 : Math.round(r * 0.55 + 65);
    const pg = ember ? 158 : Math.round(g * 0.52 + 56);
    const pb = ember ? 64 : Math.round(b * 0.48 + 48);

    this.particles.push({
      x: inward ? ox + 80 + Math.random() * 190 : ox,
      y: inward ? oy - 30 - Math.random() * 110 : oy,
      tx: ox,
      ty: oy,
      vx: 70 + Math.random() * 150,
      vy: -30 - Math.random() * 95,
      size: ember ? 2.5 + Math.random() * 3.5 : 1.8 + Math.random() * 3.2,
      r: pr,
      g: pg,
      b: pb,
      ember,
      inward,
      seed: Math.random() * 10,
      life: 1.0,
      decay: 0.65 + Math.random() * 0.75,
    });
  }

  compositeAndDraw(outCtx, liveImageData, bgImageData, confMask, maskW, maskH, cockedPos, cleanMode) {
    const W = this.workW;
    const H = this.workH;
    const live = liveImageData.data;
    const bg = bgImageData.data;
    const out = this.outImg.data;
    const scaleX = maskW / W;
    const scaleY = maskH / H;

    const prog = this.progress;
    const spawnChance = 0.045 * this.dustDensity;
    const featherGain = 1.0 + (this.feather - 3) * 0.14;

    if (this.state === "VISIBLE" || !confMask) {
      // Fast direct draw when 100% visible
      this.workCtx.putImageData(liveImageData, 0, 0);
    } else {
      for (let y = 0; y < H; y++) {
        const my = Math.min(maskH - 1, (y * scaleY) | 0);
        const mRow = my * maskW;
        const rowOff = y * W;

        for (let x = 0; x < W; x++) {
          const idx = rowOff + x;
          const p = idx * 4;
          const rawConf = confMask[mRow + Math.min(maskW - 1, (x * scaleX) | 0)];

          // Soft alpha for person silhouette
          let personAlpha = Math.max(0, Math.min(1, (rawConf - 0.14) * 2.2 * featherGain));

          if (personAlpha <= 0.01) {
            // Pure room background stays 100% live!
            out[p] = live[p];
            out[p + 1] = live[p + 1];
            out[p + 2] = live[p + 2];
            out[p + 3] = 255;
            continue;
          }

          if (this.state === "INVISIBLE") {
            // Completely vanished: blend clean background over person silhouette
            const inv = 1 - personAlpha;
            out[p] = (live[p] * inv + bg[p] * personAlpha) | 0;
            out[p + 1] = (live[p + 1] * inv + bg[p + 1] * personAlpha) | 0;
            out[p + 2] = (live[p + 2] * inv + bg[p + 2] * personAlpha) | 0;
            out[p + 3] = 255;
            continue;
          }

          // Active DISINTEGRATING or REAPPEARING sweep
          const nVal = this.noiseMap[idx];
          if (nVal < prog - 0.075) {
            // Already turned to dust -> show clean room background
            const inv = 1 - personAlpha;
            out[p] = (live[p] * inv + bg[p] * personAlpha) | 0;
            out[p + 1] = (live[p + 1] * inv + bg[p + 1] * personAlpha) | 0;
            out[p + 2] = (live[p + 2] * inv + bg[p + 2] * personAlpha) | 0;
            out[p + 3] = 255;
          } else if (nVal < prog + 0.035) {
            // Active crumbling ash & ember frontier
            const edgeT = (nVal - (prog - 0.075)) / 0.11;
            const isEmber = edgeT > 0.35 && edgeT < 0.72;
            const ashR = isEmber ? 255 : 78;
            const ashG = isEmber ? 148 : 66;
            const ashB = isEmber ? 58 : 56;

            out[p] = (bg[p] * (1 - personAlpha) + ashR * personAlpha) | 0;
            out[p + 1] = (bg[p + 1] * (1 - personAlpha) + ashG * personAlpha) | 0;
            out[p + 2] = (bg[p + 2] * (1 - personAlpha) + ashB * personAlpha) | 0;
            out[p + 3] = 255;

            if (Math.random() < spawnChance) {
              this._spawnAshParticle(
                x,
                y,
                live[p],
                live[p + 1],
                live[p + 2],
                isEmber || Math.random() < 0.22,
                this.state === "REAPPEARING"
              );
            }
          } else {
            // Still solid live person pixel
            out[p] = live[p];
            out[p + 1] = live[p + 1];
            out[p + 2] = live[p + 2];
            out[p + 3] = 255;
          }
        }
      }
      this.workCtx.putImageData(this.outImg, 0, 0);
    }

    // Scale composited 640x360 buffer crisply onto 1280x720 output canvas
    outCtx.imageSmoothingEnabled = true;
    outCtx.drawImage(this.workCanvas, 0, 0, this.outW, this.outH);

    // Draw 1280x720 ash & glowing ember particles on top
    if (this.particles.length > 0) {
      outCtx.save();
      for (const pt of this.particles) {
        outCtx.globalAlpha = Math.max(0, Math.min(1, pt.life));
        if (pt.ember) {
          outCtx.shadowColor = "#ff8c2e";
          outCtx.shadowBlur = 8;
        } else {
          outCtx.shadowBlur = 0;
        }
        outCtx.fillStyle = `rgb(${pt.r}, ${pt.g}, ${pt.b})`;
        outCtx.fillRect(pt.x, pt.y, pt.size, pt.size);
      }
      outCtx.restore();
    }

    // Subtle cocked-snap ring only in main UI (hidden in Clean OBS Output mode)
    if (!cleanMode && cockedPos) {
      outCtx.save();
      const cx = cockedPos.nx * this.outW;
      const cy = cockedPos.ny * this.outH;
      outCtx.strokeStyle = "#ffbe5c";
      outCtx.shadowColor = "#ff9130";
      outCtx.shadowBlur = 14;
      outCtx.lineWidth = 3;
      outCtx.beginPath();
      outCtx.arc(cx, cy, 24, 0, Math.PI * 2);
      outCtx.stroke();
      outCtx.fillStyle = "#ffe5b4";
      outCtx.font = "800 12px Inter, Segoe UI, sans-serif";
      outCtx.textAlign = "center";
      outCtx.fillText("SNAP READY", cx, cy - 32);
      outCtx.restore();
    }
  }
}
