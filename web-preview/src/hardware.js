// Hardware accelerator probe: detects high-performance WebGPU GPU,
// WebGL2 GPU renderer string, and WebNN NPU / DirectML contexts.

export async function probeHardware() {
  const info = {
    gpuLabel: "WebGL2 GPU",
    gpuReady: false,
    npuLabel: "NPU: Unavailable in Browser",
    npuReady: false,
    npuContext: null,
    webgpuAdapter: null,
  };

  // 1) WebGPU GPU detection (high-performance selects discrete GPU)
  if ("gpu" in navigator && navigator.gpu) {
    try {
      const adapter = await navigator.gpu.requestAdapter({
        powerPreference: "high-performance",
      });
      if (adapter) {
        info.webgpuAdapter = adapter;
        info.gpuReady = true;
        const desc = adapter.info || (await adapter.requestAdapterInfo?.()) || {};
        const name = desc.description || desc.device || desc.architecture || "WebGPU Discrete";
        info.gpuLabel = `GPU: ${name}`;
      }
    } catch {
      // Fallback to WebGL2 debug renderer info
    }
  }

  // 2) WebGL2 fallback renderer string
  if (!info.gpuReady) {
    try {
      const c = document.createElement("canvas");
      const gl = c.getContext("webgl2", { powerPreference: "high-performance" });
      if (gl) {
        info.gpuReady = true;
        const dbg = gl.getExtension("WEBGL_debug_renderer_info");
        const renderer = dbg
          ? gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL)
          : "WebGL2 GPU";
        info.gpuLabel = `GPU: ${String(renderer).replace(/ANGLE \(|, Direct3D.*\)/g, "").slice(0, 34)}`;
      }
    } catch {
      info.gpuLabel = "GPU: Fallback CPU";
    }
  }

  // 3) WebNN NPU detection (Windows 11 DirectML / Ryzen AI NPU when exposed by browser)
  if ("ml" in navigator && navigator.ml?.createContext) {
    try {
      const npuCtx = await navigator.ml.createContext({ deviceType: "npu" });
      if (npuCtx) {
        info.npuContext = npuCtx;
        info.npuReady = true;
        info.npuLabel = "NPU: WebNN Active";
      }
    } catch {
      try {
        const gpuMl = await navigator.ml.createContext({ deviceType: "gpu" });
        if (gpuMl) {
          info.npuContext = gpuMl;
          info.npuLabel = "NPU: WebNN GPU Bridge (DirectML)";
        }
      } catch {
        info.npuLabel = "NPU: DirectML via thanos_vcam.py";
      }
    }
  } else {
    info.npuLabel = "NPU: DirectML via thanos_vcam.py";
  }

  return info;
}
