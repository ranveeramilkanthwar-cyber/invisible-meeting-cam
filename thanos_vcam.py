"""
Native Windows DirectML (GPU + NPU) Pinch-Invisible Camera Engine
- Runs 100% natively (no browser) using local ONNX models on DirectML:
  * models/rvm_mobilenetv3_fp32.onnx (Robust Video Matting)
  * models/palm_detection.onnx (Palm Detector)
  * models/handpose_estimation.onnx (21-point Hand Landmark Estimation)
- Action: PINCH (thumb + index finger) to toggle INVISIBLE <-> VISIBLE
  with an Avengers: Endgame dust disintegration & reassembly animation.
- Motion-proof background analysis: even while INVISIBLE and moving around,
  a dilated + temporally-buffered person & shadow mask guarantees zero body
  leakage while cleanly updating surrounding room pixels.
- Streams cleanly to OBS Virtual Camera / UnityCapture for Zoom, Meet, Teams,
  Discord, and Windows Camera, plus shows a native local preview window.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections import deque
import numpy as np
import cv2
import onnxruntime as ort

try:
    import pyvirtualcam
except ImportError:
    pyvirtualcam = None


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
RVM_MODEL = os.path.join(MODELS_DIR, "rvm_mobilenetv3_fp32.onnx")
PALM_MODEL = os.path.join(MODELS_DIR, "palm_detection.onnx")
HAND_MODEL = os.path.join(MODELS_DIR, "handpose_estimation.onnx")

W, H = 1280, 720
WORK_W, WORK_H = 640, 360


def build_palm_anchors() -> np.ndarray:
    """Generates exact 2016 MediaPipe palm SSD anchors (24x24*2 + 12x12*6)."""
    anchors = []
    for grid, reps in ((24, 2), (12, 6)):
        step = 1.0 / grid
        for y in range(grid):
            cy = (y + 0.5) * step
            for x in range(grid):
                cx = (x + 0.5) * step
                for _ in range(reps):
                    anchors.append((cx, cy))
    return np.array(anchors, dtype=np.float32)


class DirectMLHandPinchDetector:
    """ONNX Runtime DirectML Palm + 21-Landmark Hand Pinch Detector."""

    def __init__(self, providers: list[str]):
        self.palm_sess = ort.InferenceSession(PALM_MODEL, providers=providers)
        self.hand_sess = ort.InferenceSession(HAND_MODEL, providers=providers)
        self.palm_in = self.palm_sess.get_inputs()[0].name
        self.hand_in = self.hand_sess.get_inputs()[0].name
        self.anchors = build_palm_anchors()

        # Pinch gesture hysteresis & stability state
        self.pinch_frames = 0
        self.armed = True
        self.last_toggle_time = -10.0
        self.last_pinch_ratio = 1.0
        self.last_hand_pt = None

    def _detect_palms(self, bgr: np.ndarray) -> np.ndarray:
        h, w = bgr.shape[:2]
        ratio = min(192.0 / h, 192.0 / w)
        nh, nw = int(h * ratio), int(w * ratio)
        resized = cv2.resize(bgr, (nw, nh))
        pad_h, pad_w = 192 - nh, 192 - nw
        top, left = pad_h // 2, pad_w // 2
        padded = cv2.copyMakeBorder(
            resized, top, pad_h - top, left, pad_w - left, cv2.BORDER_CONSTANT, value=(0, 0, 0)
        )
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        inp = rgb[np.newaxis, :, :, :]

        out_boxes, out_scores = self.palm_sess.run(None, {self.palm_in: inp})
        scores = 1.0 / (1.0 + np.exp(-np.clip(out_scores[0, :, 0], -30, 30)))
        mask = scores >= 0.55
        if not np.any(mask):
            return np.empty((0, 19), dtype=np.float32)

        raw = out_boxes[0, mask]
        anc = self.anchors[mask]
        scr = scores[mask]

        scale = float(max(w, h))
        pad_bias = np.array([left / ratio, top / ratio], dtype=np.float32)

        cxy = raw[:, :2] / 192.0 + anc
        wh = raw[:, 2:4] / 192.0
        xy1 = (cxy - wh * 0.5) * scale - pad_bias
        xy2 = (cxy + wh * 0.5) * scale - pad_bias
        boxes = np.concatenate([xy1, xy2], axis=1)

        keep = cv2.dnn.NMSBoxes(boxes.tolist(), scr.tolist(), 0.55, 0.3)
        if len(keep) == 0:
            return np.empty((0, 19), dtype=np.float32)
        keep = np.array(keep).flatten()[:2]

        lm = (raw[keep, 4:].reshape(-1, 7, 2) / 192.0 + anc[keep, None, :]) * scale
        lm -= pad_bias[None, None, :]
        return np.c_[boxes[keep], lm.reshape(-1, 14), scr[keep]]

    def _estimate_hand_landmarks(self, bgr: np.ndarray, palm: np.ndarray):
        h, w = bgr.shape[:2]
        palm_box = palm[0:4].reshape(2, 2).copy()
        wh = palm_box[1] - palm_box[0]
        center = (palm_box[0] + palm_box[1]) * 0.5
        half = wh * 2.0
        x1 = max(0, int(center[0] - half[0]))
        y1 = max(0, int(center[1] - half[1]))
        x2 = min(w, int(center[0] + half[0]))
        y2 = min(h, int(center[1] + half[1]))
        if x2 - x1 < 16 or y2 - y1 < 16:
            return None

        crop = cv2.cvtColor(bgr[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
        lm_pts = palm[4:18].reshape(7, 2) - np.array([x1, y1], dtype=np.float32)
        p1, p2 = lm_pts[0], lm_pts[2]
        rad = np.pi / 2.0 - np.arctan2(-(p2[1] - p1[1]), p2[0] - p1[0])
        angle = float(np.rad2deg(rad))

        rot_center = (crop.shape[1] * 0.5, crop.shape[0] * 0.5)
        rmat = cv2.getRotationMatrix2D(rot_center, angle, 1.0)
        rot_img = cv2.warpAffine(crop, rmat, (crop.shape[1], crop.shape[0]))

        hom = np.c_[lm_pts, np.ones(7, dtype=np.float32)]
        rot_lm = (hom @ rmat.T)
        rmin = rot_lm.min(axis=0)
        rmax = rot_lm.max(axis=0)
        rwh = rmax - rmin
        rcenter = (rmin + rmax) * 0.5 + np.array([0.0, -0.4]) * rwh
        rsize = max(16.0, float(max(rwh)) * 3.0)
        rx1 = int(rcenter[0] - rsize * 0.5)
        ry1 = int(rcenter[1] - rsize * 0.5)
        rx2 = int(rcenter[0] + rsize * 0.5)
        ry2 = int(rcenter[1] + rsize * 0.5)

        pad_l = max(0, -rx1)
        pad_t = max(0, -ry1)
        pad_r = max(0, rx2 - rot_img.shape[1])
        pad_b = max(0, ry2 - rot_img.shape[0])
        sub = rot_img[max(0, ry1):min(rot_img.shape[0], ry2), max(0, rx1):min(rot_img.shape[1], rx2)]
        if sub.size == 0:
            return None
        sub = cv2.copyMakeBorder(sub, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        blob = (cv2.resize(sub, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0)[None, ...]

        lm_out, conf_out, _, _ = self.hand_sess.run(None, {self.hand_in: blob})
        if float(conf_out[0, 0]) < 0.65:
            return None

        pts = lm_out[0].reshape(21, 3)[:, :2].copy()
        pts = (pts - 112.0) * (rsize / 224.0) + rcenter
        inv_r = cv2.getRotationMatrix2D(rot_center, -angle, 1.0)
        pts_world = (np.c_[pts, np.ones(21, dtype=np.float32)] @ inv_r.T) + np.array([x1, y1], dtype=np.float32)
        return pts_world

    def update(self, work_bgr: np.ndarray, now: float) -> bool:
        """Returns True on frame when a clean PINCH action toggles invisibility."""
        palms = self._detect_palms(work_bgr)
        min_ratio = 9.9
        hand_pt = None

        for palm in palms:
            pts = self._estimate_hand_landmarks(work_bgr, palm)
            if pts is None:
                continue
            wrist, thumb_tip, index_tip, mid_mcp = pts[0], pts[4], pts[8], pts[9]
            palm_size = max(18.0, float(np.hypot(wrist[0] - mid_mcp[0], wrist[1] - mid_mcp[1])))
            pinch_dist = float(np.hypot(thumb_tip[0] - index_tip[0], thumb_tip[1] - index_tip[1]))
            ratio = pinch_dist / palm_size
            if ratio < min_ratio:
                min_ratio = ratio
                hand_pt = (
                    int((thumb_tip[0] + index_tip[0]) * 0.5 * (W / WORK_W)),
                    int((thumb_tip[1] + index_tip[1]) * 0.5 * (H / WORK_H)),
                )

        self.last_pinch_ratio = min_ratio
        self.last_hand_pt = hand_pt

        # Must open fingers (> 0.55) to re-arm after a toggle
        if not self.armed:
            if min_ratio > 0.55 or len(palms) == 0:
                self.armed = True
            self.pinch_frames = 0
            return False

        # Hold pinch (< 0.38) for 2 frames + 1.4s cooldown to toggle cleanly
        if min_ratio < 0.38:
            self.pinch_frames += 1
        else:
            self.pinch_frames = 0

        if self.pinch_frames >= 2 and (now - self.last_toggle_time) > 1.4:
            self.armed = False
            self.pinch_frames = 0
            self.last_toggle_time = now
            return True
        return False


class AvengersBlipEngine:
    """RVM DirectML Person Matting + Motion-Proof Background + Endgame Dust Particles."""

    def __init__(self, providers: list[str]):
        self.rvm_sess = ort.InferenceSession(RVM_MODEL, providers=providers)
        self.rec = [np.zeros((1, 1, 1, 1), dtype=np.float32)] * 4
        self.dsr = np.array([0.45], dtype=np.float32)

        self.bg_plate: np.ndarray | None = None
        self.known_mask = np.zeros((WORK_H, WORK_W), dtype=bool)
        self.mask_history: deque[np.ndarray] = deque(maxlen=5)
        self.close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
        self.dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23))
        self.shadow_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (37, 37))

        self.state = "VISIBLE"  # VISIBLE | DISINTEGRATING | INVISIBLE | REAPPEARING
        self.dissolve = 0.0

        # Organic Endgame diagonal + flake dissolve map
        coarse = np.random.rand(45, 80).astype(np.float32)
        smooth_n = cv2.resize(coarse, (WORK_W, WORK_H), interpolation=cv2.INTER_CUBIC)
        fine_n = np.random.rand(WORK_H, WORK_W).astype(np.float32)
        yy, xx = np.mgrid[0:WORK_H, 0:WORK_W].astype(np.float32)
        self.noise_map = 0.52 * (1.0 - xx / WORK_W) + 0.25 * (yy / WORK_H) + 0.25 * smooth_n + 0.08 * fine_n

        # Vectorized dust/ash particle arrays (fast at 60fps!)
        self.max_particles = 5000
        self.p_x = np.zeros(0, dtype=np.float32)
        self.p_y = np.zeros(0, dtype=np.float32)
        self.p_tx = np.zeros(0, dtype=np.float32)
        self.p_ty = np.zeros(0, dtype=np.float32)
        self.p_vx = np.zeros(0, dtype=np.float32)
        self.p_vy = np.zeros(0, dtype=np.float32)
        self.p_col = np.zeros((0, 3), dtype=np.uint8)
        self.p_life = np.zeros(0, dtype=np.float32)
        self.p_inward = np.zeros(0, dtype=bool)

    def segment_person(self, work_bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        src = np.transpose(rgb, (2, 0, 1))[np.newaxis, ...]
        _, pha, r1o, r2o, r3o, r4o = self.rvm_sess.run(
            None,
            {
                "src": src,
                "r1i": self.rec[0],
                "r2i": self.rec[1],
                "r3i": self.rec[2],
                "r4i": self.rec[3],
                "downsample_ratio": self.dsr,
            },
        )
        self.rec = [r1o, r2o, r3o, r4o]
        return np.clip(pha[0, 0], 0.0, 1.0)

    def capture_clean_background(self, full_bgr: np.ndarray):
        self.bg_plate = cv2.resize(full_bgr, (WORK_W, WORK_H)).astype(np.float32)
        self.known_mask.fill(True)

    def inpaint_missing_background(self):
        if self.bg_plate is None or np.all(self.known_mask):
            return
        missing = (~self.known_mask).astype(np.uint8) * 255
        if np.any(missing):
            u8 = np.clip(self.bg_plate, 0, 255).astype(np.uint8)
            filled = cv2.inpaint(u8, missing, 7, cv2.INPAINT_TELEA)
            self.bg_plate = filled.astype(np.float32)
            self.known_mask.fill(True)

    def update_background_and_guard(self, work_bgr: np.ndarray, pha: np.ndarray) -> np.ndarray:
        """
        Learns clean background pixels strictly outside a dilated + temporally
        buffered safety zone around the person so moving while invisible NEVER
        leaks body parts, hands, or shadows into the background plate.
        """
        if self.bg_plate is None:
            self.bg_plate = work_bgr.astype(np.float32)

        raw_person = (pha > 0.035).astype(np.uint8)
        closed = cv2.morphologyEx(raw_person, cv2.MORPH_CLOSE, self.close_kernel)
        dilated = cv2.dilate(closed, self.dilate_kernel, iterations=1)
        self.mask_history.append(dilated)

        # Union across last 5 frames prevents flicker during fast movement
        temporal_guard = self.mask_history[0].copy()
        for m in self.mask_history:
            np.maximum(temporal_guard, m, out=temporal_guard)

        # Expand shadow-guard zone to catch moving cast shadows & fast limbs
        shadow_zone = cv2.dilate(temporal_guard, self.shadow_kernel, iterations=1) > 0
        diff = np.abs(work_bgr.astype(np.float32) - self.bg_plate).mean(axis=2)
        shadow_pixels = shadow_zone & (diff > 12.0)

        strict_person_or_shadow = (temporal_guard > 0) | shadow_pixels
        if self.state in ("INVISIBLE", "DISINTEGRATING"):
            # Extra motion-proof shield: any foreground object differing strongly from clean room
            # is masked out even if a fast hand/limb moves outside the neural mask
            motion_fg = cv2.dilate((diff > 24.0).astype(np.uint8), self.dilate_kernel, iterations=1) > 0
            strict_person_or_shadow = strict_person_or_shadow | motion_fg

        pure_bg = (~strict_person_or_shadow) & (diff <= 24.0)

        # Only update pixels confirmed to be pure room background
        if np.any(pure_bg):
            newly_revealed = pure_bg & (~self.known_mask)
            if np.any(newly_revealed):
                self.bg_plate[newly_revealed] = work_bgr[newly_revealed].astype(np.float32)
                self.known_mask[newly_revealed] = True

            adapt = pure_bg & self.known_mask
            self.bg_plate[adapt] = self.bg_plate[adapt] * 0.96 + work_bgr[adapt].astype(np.float32) * 0.04

        # Solid 1.0 inside person/shadow/motion guard, softly feathered only on outer edge
        guard_f = cv2.GaussianBlur(
            strict_person_or_shadow.astype(np.float32), (11, 11), 0
        )
        combined = np.maximum(pha, guard_f)
        return np.clip(combined * 1.12, 0.0, 1.0)

    def toggle_snap(self):
        if self.state in ("VISIBLE", "REAPPEARING"):
            self.inpaint_missing_background()
            self.state = "DISINTEGRATING"
        else:
            self.state = "REAPPEARING"

    def _spawn_particles(self, xs: np.ndarray, ys: np.ndarray, colors: np.ndarray, inward: bool):
        if len(xs) == 0:
            return
        room = self.max_particles - len(self.p_x)
        if room <= 0:
            return
        if len(xs) > min(room, 180):
            sel = np.random.choice(len(xs), size=min(room, 180), replace=False)
            xs, ys, colors = xs[sel], ys[sel], colors[sel]

        n = len(xs)
        ox = xs.astype(np.float32) * (W / WORK_W)
        oy = ys.astype(np.float32) * (H / WORK_H)

        # Mix real clothing/skin color with ash & glowing orange Thanos embers
        ember = np.random.rand(n) < 0.34
        p_col = (colors.astype(np.float32) * 0.55 + 55).clip(0, 255).astype(np.uint8)
        p_col[ember] = np.array([58, 152, 255], dtype=np.uint8)  # BGR glowing ember

        if inward:
            sx = ox + np.random.uniform(70, 240, n).astype(np.float32)
            sy = oy - np.random.uniform(20, 120, n).astype(np.float32)
        else:
            sx, sy = ox, oy

        self.p_x = np.concatenate([self.p_x, sx])
        self.p_y = np.concatenate([self.p_y, sy])
        self.p_tx = np.concatenate([self.p_tx, ox])
        self.p_ty = np.concatenate([self.p_ty, oy])
        self.p_vx = np.concatenate([self.p_vx, np.random.uniform(80, 230, n).astype(np.float32)])
        self.p_vy = np.concatenate([self.p_vy, np.random.uniform(-140, -25, n).astype(np.float32)])
        self.p_col = np.vstack([self.p_col, p_col])
        self.p_life = np.concatenate([self.p_life, np.ones(n, dtype=np.float32)])
        self.p_inward = np.concatenate([self.p_inward, np.full(n, inward, dtype=bool)])

    def _step_and_draw_particles(self, out_full: np.ndarray, dt: float):
        if len(self.p_x) == 0:
            return
        inw = self.p_inward
        outw = ~inw
        if np.any(inw):
            k = min(1.0, dt * 5.5)
            self.p_x[inw] += (self.p_tx[inw] - self.p_x[inw]) * k
            self.p_y[inw] += (self.p_ty[inw] - self.p_y[inw]) * k
            self.p_life[inw] -= dt * 1.35
        if np.any(outw):
            self.p_vx[outw] += 70.0 * dt
            self.p_vy[outw] -= 35.0 * dt
            self.p_x[outw] += self.p_vx[outw] * dt
            self.p_y[outw] += self.p_vy[outw] * dt
            self.p_life[outw] -= dt * 0.85

        alive = (self.p_life > 0) & (self.p_x >= 0) & (self.p_x < W - 3) & (self.p_y >= 0) & (self.p_y < H - 3)
        self.p_x = self.p_x[alive]
        self.p_y = self.p_y[alive]
        self.p_tx = self.p_tx[alive]
        self.p_ty = self.p_ty[alive]
        self.p_vx = self.p_vx[alive]
        self.p_vy = self.p_vy[alive]
        self.p_col = self.p_col[alive]
        self.p_life = self.p_life[alive]
        self.p_inward = self.p_inward[alive]

        if len(self.p_x) == 0:
            return
        ix = self.p_x.astype(np.int32)
        iy = self.p_y.astype(np.int32)
        # Render crisp 3x3 dust flakes vectorized
        for dy in range(3):
            for dx in range(3):
                out_full[iy + dy, ix + dx] = self.p_col

    def render_frame(self, full_bgr: np.ndarray, work_bgr: np.ndarray, pha: np.ndarray, dt: float) -> np.ndarray:
        if self.state == "DISINTEGRATING":
            self.dissolve += dt * 0.62
            if self.dissolve >= 1.18:
                self.dissolve = 1.18
                self.state = "INVISIBLE"
        elif self.state == "REAPPEARING":
            self.dissolve -= dt * 0.72
            if self.dissolve <= 0.0:
                self.dissolve = 0.0
                self.state = "VISIBLE"

        guard_alpha = self.update_background_and_guard(work_bgr, pha)

        if self.state == "VISIBLE":
            out_full = full_bgr.copy()
        elif self.state == "INVISIBLE":
            # Blend dilated + temporally guarded silhouette 100% into clean room background
            bg_full = cv2.resize(np.clip(self.bg_plate, 0, 255).astype(np.uint8), (W, H))
            a = cv2.resize(guard_alpha, (W, H))[:, :, None]
            out_full = (full_bgr.astype(np.float32) * (1.0 - a) + bg_full.astype(np.float32) * a).astype(np.uint8)
        else:
            # Active DISINTEGRATING or REAPPEARING Avengers Blip sweep
            bg_u8 = np.clip(self.bg_plate, 0, 255).astype(np.uint8)
            person = pha > 0.16
            dusted = person & (self.noise_map < self.dissolve - 0.07)
            frontier = person & (self.noise_map >= self.dissolve - 0.07) & (self.noise_map < self.dissolve + 0.03)

            comp = work_bgr.copy()
            comp[dusted] = bg_u8[dusted]

            # Charred ash & glowing orange ember edge
            ember_band = frontier & (self.noise_map > self.dissolve - 0.025)
            ash_band = frontier & (~ember_band)
            comp[ash_band] = (58, 62, 72)
            comp[ember_band] = (54, 148, 255)

            ys, xs = np.where(frontier)
            if len(xs) > 0:
                self._spawn_particles(xs, ys, work_bgr[ys, xs], inward=(self.state == "REAPPEARING"))

            out_full = cv2.resize(comp, (W, H), interpolation=cv2.INTER_LINEAR)

        self._step_and_draw_particles(out_full, dt)
        return out_full


def main():
    parser = argparse.ArgumentParser(description="Thanos Pinch-Invisible Camera (DirectML GPU+NPU)")
    parser.add_argument("--meetings", action="store_true", help="Meetings Virtual Camera mode (requires OBS Virtual Camera / UnityCapture)")
    parser.add_argument("--no-preview", action="store_true", help="Run headless without local preview window (use Ctrl+C to stop)")
    parser.add_argument("--capture-bg", action="store_true", help="Start 3s clean room background capture countdown on launch")
    args = parser.parse_args()

    avail = ort.get_available_providers()
    providers = ["DmlExecutionProvider", "CPUExecutionProvider"] if "DmlExecutionProvider" in avail else ["CPUExecutionProvider"]
    print(f"[DirectML] Active ONNX Runtime Providers: {providers}")

    vcam = None
    if pyvirtualcam is not None:
        try:
            vcam = pyvirtualcam.Camera(width=W, height=H, fps=30)
            print(f"[VirtualCam] Streaming LIVE on: {vcam.device}")
            print("[VirtualCam] Select this camera in Zoom, Google Meet, Microsoft Teams, Discord, or Windows Camera!")
        except Exception as exc:
            if args.meetings:
                print(f"[VirtualCam] No Windows Virtual Camera driver detected ({exc}).")
                sys.exit(2)
            print(f"[VirtualCam] No Windows Virtual Camera driver detected yet ({exc}).")
            print("[VirtualCam] Running local camera window. Run Run_For_Meetings.bat or Install_Virtual_Cam_Driver.bat for Zoom/Meet/Teams!")
    elif args.meetings:
        print("[ERROR] pyvirtualcam is missing.")
        sys.exit(2)

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
    cap.set(cv2.CAP_PROP_FPS, 30)
    if not cap.isOpened():
        print("[ERROR] Could not open Integrated Camera (index 0).")
        if vcam is not None:
            vcam.close()
        sys.exit(1)

    pinch_detector = DirectMLHandPinchDetector(providers)
    blip = AvengersBlipEngine(providers)

    print("[Controls] PINCH thumb+index = Vanish / Reappear | B = Capture clean room | Space = Manual toggle | H = Toggle HUD | Q = Quit")

    show_hud = True
    last_t = time.perf_counter()
    fps_smooth = 30.0
    bg_capture_at = (last_t + 3.0) if args.capture_bg else None
    win_name = "Thanos Meetings Cam Monitor (Minimize anytime)" if args.meetings else "Thanos Pinch Invisible Cam (Native DirectML)"

    try:
        while True:
            ok, raw_bgr = cap.read()
            if not ok:
                continue

            full_bgr = cv2.flip(raw_bgr, 1)
            if full_bgr.shape[1] != W or full_bgr.shape[0] != H:
                full_bgr = cv2.resize(full_bgr, (W, H))

            work_bgr = cv2.resize(full_bgr, (WORK_W, WORK_H), interpolation=cv2.INTER_AREA)

            now = time.perf_counter()
            dt = min(0.05, max(0.001, now - last_t))
            last_t = now
            fps_smooth = fps_smooth * 0.9 + (1.0 / dt) * 0.1

            # Handle 3s background capture countdown
            if bg_capture_at is not None and now >= bg_capture_at:
                blip.capture_clean_background(full_bgr)
                bg_capture_at = None
                print("[BG] Clean room background captured!")

            # 1) Segment person (RVM DirectML GPU/NPU)
            pha = blip.segment_person(work_bgr)

            # 2) Detect PINCH gesture on raw input (works even while INVISIBLE!)
            if pinch_detector.update(work_bgr, now):
                blip.toggle_snap()
                print(f"[PINCH] -> {blip.state}")

            # 3) Composite clean background + Avengers Blip animation (zero HUD in virtual cam!)
            clean_out = blip.render_frame(full_bgr, work_bgr, pha, dt)

            if vcam is not None:
                vcam.send(cv2.cvtColor(clean_out, cv2.COLOR_BGR2RGB))
                vcam.sleep_until_next_frame()

            if not args.no_preview:
                preview = clean_out.copy()
                if show_hud:
                    if bg_capture_at is not None:
                        rem = max(1, int(np.ceil(bg_capture_at - now)))
                        cv2.putText(
                            preview,
                            f"STEP OUT OF FRAME: {rem}",
                            (380, 360),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1.4,
                            (92, 190, 255),
                            4,
                        )
                    status_col = (155, 245, 66) if blip.state == "VISIBLE" else (255, 110, 210)
                    vcam_txt = f" | VCam: {vcam.device}" if vcam is not None else " | Preview Only"
                    cv2.rectangle(preview, (14, 12), (930, 52), (16, 18, 30), -1)
                    cv2.putText(
                        preview,
                        f"{blip.state} | {int(fps_smooth)} FPS | DirectML{vcam_txt} | Pinch=Toggle B=Bg H=HUD Q=Quit",
                        (24, 38),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.54,
                        status_col,
                        2,
                    )
                    if pinch_detector.last_hand_pt and blip.state == "VISIBLE":
                        cv2.circle(preview, pinch_detector.last_hand_pt, 12, (92, 190, 255), 2)

                if args.meetings:
                    preview = cv2.resize(preview, (640, 360), interpolation=cv2.INTER_AREA)

                cv2.imshow(win_name, preview)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord(" "):
                    blip.toggle_snap()
                elif key == ord("b"):
                    bg_capture_at = now + 3.0
                    print("[BG] Step out of frame! Capturing in 3s...")
                elif key == ord("h"):
                    show_hud = not show_hud
    finally:
        cap.release()
        if vcam is not None:
            vcam.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
