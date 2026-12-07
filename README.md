# Invisible Meeting Cam — DirectML GPU/NPU Pinch-to-Vanish Virtual Camera

A real-time Windows AI camera filter powered by **`onnxruntime-directml` (`DmlExecutionProvider` for GPU & NPU)** and local ONNX neural models. Pinch your thumb and index finger anywhere on camera to disintegrate into *Avengers: Endgame*-style ash & dust particles and leave **only your clean room background** visible — even if you move around while invisible! Pinch again to reappear.

Works **system-wide across all Windows cameras & video meetings** (Zoom, Google Meet, Microsoft Teams, Discord, and Windows Camera) via **OBS Virtual Camera** with one-click `.bat` launchers.

---

## Key Features

- **Pinch Gesture Toggle**:
  - **Pinch (`Thumb + Index`)** to dissolve into swirling ash & glowing orange ember particles (`VISIBLE → DISINTEGRATING → INVISIBLE`).
  - **Pinch again** anytime (hand detection still runs on raw camera frames while invisible) to swirl particles back together (`INVISIBLE → REAPPEARING → VISIBLE`).
- **Motion-Proof Background Guard**:
  - Uses **Robust Video Matting (`rvm_mobilenetv3_fp32.onnx`)** with recurrent temporal memory (`r1–r4`) for clean hair, shoulder, and hand edges.
  - Combines morphological closing (`25×25`), mask dilation (`23×23`), a 5-frame temporal max-union, cast-shadow suppression, and a foreground motion guard (`diff > 24.0`) so **moving around while invisible never reveals your body, limbs, or shadows**.
  - Continuously updates only verified background pixels and uses Telea inpainting (`cv2.inpaint`) for any previously occluded region.
- **DirectML GPU + NPU Hardware Acceleration**:
  - Runs all three local ONNX models (`rvm_mobilenetv3_fp32.onnx`, `palm_detection.onnx`, `handpose_estimation.onnx`) through `DmlExecutionProvider` for low-latency, real-time performance.
- **Zero-HUD Meeting Feed**:
  - Streams spotless, HUD-free `1280×720` video to **OBS Virtual Camera** while keeping an optional local monitor window for status & hotkeys.

---

## Quick Start (Windows)

### 1. Local Camera Window
Double-click **`Run_Thanos_Cam.bat`**
- Automatically detects Python 3.12 and installs dependencies from `requirements.txt` into `vendor/` if missing.
- Opens the native DirectML preview window (and streams to Virtual Camera if installed).

### 2. Meetings & All-Apps Mode (Zoom, Google Meet, Teams, Discord, Windows Camera)
1. Double-click **`Run_For_Meetings.bat`** (or run **`Install_Virtual_Cam_Driver.bat`** once to install OBS Studio's Windows Virtual Camera driver).
2. In Zoom, Google Meet, Microsoft Teams, Discord, or Windows Camera, select **`OBS Virtual Camera`** as your camera.
3. Press **`B`** to step out for a 3-second clean room background capture (or let it learn automatically), then **Pinch** to vanish and reappear!

---

## Controls & CLI Options

| Control / Flag | Action |
|---|---|
| **Pinch (`Thumb + Index`)** | Toggle Invisible / Visible with Blip animation |
| **`B`** | 3-second countdown to capture a clean background snapshot |
| **`Space`** | Manual Vanish / Reappear toggle |
| **`H`** | Show / Hide HUD overlay on local preview window |
| **`Q`** | Quit |
| `--meetings` | Require Virtual Camera & open compact `640×360` monitor window |
| `--no-preview` | Run headless without local preview window |
| `--capture-bg` | Start 3-second clean room background capture immediately on launch |

---

## Project Structure

```text
invisible-meeting-cam/
├── thanos_vcam.py                 # Main DirectML GPU/NPU engine & Virtual Camera streamer
├── Run_Thanos_Cam.bat             # One-click local camera launcher
├── Run_For_Meetings.bat           # One-click meetings & all-apps Virtual Camera launcher
├── Install_Virtual_Cam_Driver.bat # One-time OBS Virtual Camera driver installer
├── setup_virtual_cam.ps1          # PowerShell dependency & driver setup helper
├── requirements.txt               # Python dependencies (onnxruntime-directml, opencv, numpy, pyvirtualcam)
├── models/
│   ├── rvm_mobilenetv3_fp32.onnx  # Robust Video Matting ONNX model
│   ├── palm_detection.onnx        # Palm detector ONNX model
│   └── handpose_estimation.onnx   # 21-landmark hand pose ONNX model
└── web-preview/                   # Optional browser WebGPU / WebNN preview version
```

---

## Manual Setup (Optional)

```powershell
python -m pip install --target vendor -r requirements.txt
python thanos_vcam.py
```

## License & Model Credits
- Robust Video Matting ONNX (`rvm_mobilenetv3_fp32.onnx`) from [PeterL1n/RobustVideoMatting](https://github.com/PeterL1n/RobustVideoMatting)
- Palm & Handpose ONNX (`palm_detection.onnx`, `handpose_estimation.onnx`) from [OpenCV Zoo / MediaPipe ONNX](https://huggingface.co/opencv)
