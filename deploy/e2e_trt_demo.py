import ctypes
import time
from pathlib import Path

import cv2
import numpy as np
import tensorrt as trt

BASE_DIR = Path(__file__).resolve().parent
ENG_DIR = BASE_DIR / "trt_engines"
CALIB_DIR = BASE_DIR / "calib_images"
OUT_VIS_DIR = BASE_DIR / "orin_e2e_vis"

cudart = ctypes.CDLL("libcudart.so")
cudart.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
cudart.cudaMalloc.restype = ctypes.c_int
cudart.cudaMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
cudart.cudaMemcpy.restype = ctypes.c_int
cudart.cudaFree.argtypes = [ctypes.c_void_p]
cudart.cudaDeviceSynchronize.restype = ctypes.c_int

MEMCPY_H2D = 1
MEMCPY_D2H = 2

def letterbox_640(bgr: np.ndarray):
    h, w = bgr.shape[:2]
    scale = min(640.0 / w, 640.0 / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    dw, dh = (640 - nw) / 2.0, (640 - nh) / 2.0
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    canvas = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    blob = np.ascontiguousarray(np.transpose(rgb, (2, 0, 1))[None, ...])
    return blob, scale, left, top

def maxpool_3x3_safe(prob_40x40: np.ndarray) -> np.ndarray:
    """与训练/白盒审计严格一致的 3x3 MaxPool 边界保护先验"""
    pad = np.pad(prob_40x40, ((1, 1), (1, 1)), mode="constant", constant_values=0.0)
    out = np.zeros_like(prob_40x40)
    for dy in range(3):
        for dx in range(3):
            out = np.maximum(out, pad[dy : dy + 40, dx : dx + 40])
    return out

class TRTInferencer:
    def __init__(self, engine_path: Path):
        logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, "rb") as f, trt.Runtime(logger) as runtime:
            self.engine = runtime.deserialize_cuda_engine(f.read())
        self.context = self.engine.create_execution_context()

        self.inputs = {}
        self.outputs = {}
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            shape = tuple(self.engine.get_tensor_shape(name))
            dtype = trt.nptype(self.engine.get_tensor_dtype(name))
            host_buf = np.empty(shape, dtype=dtype)
            dev_ptr = ctypes.c_void_p()
            cudart.cudaMalloc(ctypes.byref(dev_ptr), host_buf.nbytes)
            self.context.set_tensor_address(name, dev_ptr.value)
            entry = {"name": name, "shape": shape, "dtype": dtype, "host": host_buf, "dev": dev_ptr}
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.inputs[name] = entry
            else:
                self.outputs[name] = entry

    def infer(self, blob_fp32: np.ndarray) -> dict[str, np.ndarray]:
        inp = next(iter(self.inputs.values()))
        arr = blob_fp32.astype(inp["dtype"], copy=False)
        np.copyto(inp["host"], arr)
        cudart.cudaMemcpy(inp["dev"], inp["host"].ctypes.data_as(ctypes.c_void_p), inp["host"].nbytes, MEMCPY_H2D)
        self.context.execute_async_v3(0)
        for out in self.outputs.values():
            cudart.cudaMemcpy(out["host"].ctypes.data_as(ctypes.c_void_p), out["dev"], out["host"].nbytes, MEMCPY_D2H)
        cudart.cudaDeviceSynchronize()
        return {k: v["host"].copy() for k, v in self.outputs.items()}

    def close(self):
        for v in list(self.inputs.values()) + list(self.outputs.values()):
            if v["dev"]:
                cudart.cudaFree(v["dev"])

def run_e2e_test(engine_name: str, save_vis: bool = True):
    eng_path = ENG_DIR / engine_name
    if not eng_path.exists():
        print(f"[跳过] 未找到引擎: {eng_path}")
        return

    runner = TRTInferencer(eng_path)
    imgs = sorted(CALIB_DIR.glob("*.jpg"))
    r01 = BASE_DIR / "edge_strong_clutter__DJI_0153_T__f000343.jpg"
    if r01.exists():
        imgs.append(r01)

    # 预热 10 次
    warm_bgr = cv2.imread(str(imgs[0]))
    for _ in range(10):
        b, _, _, _ = letterbox_640(warm_bgr)
        _ = runner.infer(b)

    t_pre_list, t_gpu_list, t_post_list = [], [], []
    OUT_VIS_DIR.mkdir(parents=True, exist_ok=True)

    for idx, p in enumerate(imgs):
        bgr = cv2.imread(str(p))
        h0, w0 = bgr.shape[:2]

        t0 = time.perf_counter()
        blob, scale, pad_x, pad_y = letterbox_640(bgr)
        t1 = time.perf_counter()

        outs = runner.infer(blob)
        t2 = time.perf_counter()

        det = outs["det_out"][0]  # (300, 6): x1, y1, x2, y2, score, cls
        has_prior = "pv_prior_40x40" in outs
        if has_prior:
            prior_40 = outs["pv_prior_40x40"][0, 0].astype(np.float32)
            safe_40 = maxpool_3x3_safe(prior_40)
            safe_640 = cv2.resize(safe_40, (640, 640), interpolation=cv2.INTER_LINEAR)

        valid_boxes = []
        for row in det:
            x1, y1, x2, y2, score, cid = row
            if score < 0.25:
                continue
            if has_prior:
                ix1, iy1 = max(0, min(639, int(x1))), max(0, min(639, int(y1)))
                ix2, iy2 = max(ix1 + 1, min(640, int(x2))), max(iy1 + 1, min(640, int(y2)))
                m_box = float(safe_640[iy1:iy2, ix1:ix2].mean())
                score = float(score) * (0.25 + 0.75 * m_box)
                if score < 0.25:
                    continue
            ox1 = max(0, min(w0, int((x1 - pad_x) / scale)))
            oy1 = max(0, min(h0, int((y1 - pad_y) / scale)))
            ox2 = max(0, min(w0, int((x2 - pad_x) / scale)))
            oy2 = max(0, min(h0, int((y2 - pad_y) / scale)))
            valid_boxes.append((ox1, oy1, ox2, oy2, float(score)))
        t3 = time.perf_counter()

        t_pre_list.append((t1 - t0) * 1000.0)
        t_gpu_list.append((t2 - t1) * 1000.0)
        t_post_list.append((t3 - t2) * 1000.0)

        if save_vis and (idx < 3 or p.name == r01.name):
            vis = bgr.copy()
            if has_prior:
                heat_640 = cv2.applyColorMap(np.clip(prior_40 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
                heat_640 = cv2.resize(heat_640, (640, 640), interpolation=cv2.INTER_LINEAR)
                nh, nw = int(round(h0 * scale)), int(round(w0 * scale))
                heat_crop = heat_640[pad_y : pad_y + nh, pad_x : pad_x + nw]
                heat_orig = cv2.resize(heat_crop, (w0, h0), interpolation=cv2.INTER_LINEAR)
                vis = cv2.addWeighted(vis, 0.65, heat_orig, 0.35, 0)
            for (bx1, by1, bx2, by2, sc) in valid_boxes:
                cv2.rectangle(vis, (bx1, by1), (bx2, by2), (0, 255, 0), 2)
                cv2.putText(vis, f"{sc:.2f}", (bx1, max(12, by1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
            cv2.imwrite(str(OUT_VIS_DIR / f"{eng_path.stem}__{p.name}"), vis)
            if p.name == r01.name:
                print(f"    [M2EA rank01 实板检出框数] {engine_name} -> {len(valid_boxes)} 框")

    pre_ms, gpu_ms, post_ms = np.mean(t_pre_list), np.mean(t_gpu_list), np.mean(t_post_list)
    tot_ms = pre_ms + gpu_ms + post_ms
    print(
        f"  [{engine_name:<34s}] E2E Total={tot_ms:5.2f} ms ({1000.0/tot_ms:5.1f} FPS) | "
        f"Pre={pre_ms:.2f}ms + GPU={gpu_ms:.2f}ms + Post={post_ms:.2f}ms"
    )
    runner.close()

def main():
    print("=== Jetson Orin Nano Super 全链路端到端推理实测 (含前后处理 + 3x3保护校准) ===")
    for eng in [
        "yolo26n_baseline_pvhstd_fp16.engine",
        "pv_yolo26_final_pvhstd_fp16.engine",
        "pv_yolo26_zerofp_pvhstd_fp16.engine",
    ]:
        run_e2e_test(eng, save_vis=True)

if __name__ == "__main__":
    main()
