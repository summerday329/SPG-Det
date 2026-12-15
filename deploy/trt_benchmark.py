import re
import subprocess
import threading
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
ONNX_DIR = BASE_DIR / "onnx_models"
ENG_DIR = BASE_DIR / "trt_engines"
ENG_DIR.mkdir(exist_ok=True)
TRTEXEC = "/usr/src/tensorrt/bin/trtexec"

class PowerMonitor:
    """后台采集 Jetson Orin Nano Super 实测整板功耗 (VDD_IN, 单位 W)"""

    def __init__(self, interval_ms: int = 200):
        self.interval_ms = interval_ms
        self.watts = []
        self._stop = False
        self._proc = None
        self._thread = None

    def _reader(self):
        pat = re.compile(r"VDD_IN\s+(\d+)mW")
        for line in self._proc.stdout:
            if self._stop:
                break
            m = pat.search(line)
            if m:
                self.watts.append(int(m.group(1)) / 1000.0)

    def start(self):
        self.watts = []
        self._stop = False
        self._proc = subprocess.Popen(
            ["tegrastats", "--interval", str(self.interval_ms)],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()

    def stop(self) -> float:
        self._stop = True
        if self._proc:
            self._proc.terminate()
            self._proc.wait(timeout=3)
        if self._thread:
            self._thread.join(timeout=2)
        return sum(self.watts) / len(self.watts) if self.watts else -1.0

def run_trtexec(onnx_path: Path, precision: str) -> dict:
    eng_path = ENG_DIR / f"{onnx_path.stem}_{precision}.engine"
    if not eng_path.exists():
        build_cmd = [TRTEXEC, f"--onnx={onnx_path}", f"--saveEngine={eng_path}"]
        if precision == "fp16":
            build_cmd.append("--fp16")
        elif precision == "int8":
            build_cmd.extend(["--fp16", "--int8"])
        print(f"[构建引擎] {eng_path.name} ...")
        subprocess.run(build_cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)

    pm = PowerMonitor(interval_ms=200)
    pm.start()
    bench_cmd = [TRTEXEC, f"--loadEngine={eng_path}", "--warmUp=2000", "--duration=15", "--iterations=200", "--avgRuns=100"]
    proc = subprocess.run(bench_cmd, capture_output=True, text=True, check=True)
    avg_w = pm.stop()

    out = proc.stdout + "\n" + proc.stderr
    m_lat = re.search(r"GPU Compute Time:.*?mean\s*=\s*([\d.]+)\s*ms", out)
    m_thr = re.search(r"Throughpu./data", out)
    lat_ms = float(m_lat.group(1)) if m_lat else -1.0
    fps = float(m_thr.group(1)) if m_thr else (1000.0 / lat_ms if lat_ms > 0 else -1.0)
    eff = fps / avg_w if (fps > 0 and avg_w > 0) else -1.0
    return {"model": onnx_path.stem, "prec": precision.upper(), "lat_ms": lat_ms, "fps": fps, "power_w": avg_w, "fps_per_w": eff}

def main():
    onnx_files = sorted(ONNX_DIR.glob("*.onnx"))
    print(f"扫描到 {len(onnx_files)} 个 ONNX 模型，开始 Jetson Orin Nano Super 实机压测...")
    rows = []
    for f in onnx_files:
        for prec in ("fp16", "int8"):
            try:
                r = run_trtexec(f, prec)
                rows.append(r)
                print(
                    f"  -> {r['model']:<30s} [{r['prec']}] | Latency={r['lat_ms']:5.2f} ms | "
                    f"FPS={r['fps']:6.1f} | Power={r['power_w']:4.2f} W | Eff={r['fps_per_w']:5.1f} FPS/W"
                )
            except Exception as e:
                print(f"  -> [跳过] {f.name} ({prec}): {e}")

    md = [
        "| Model | Precision | GPU Latency (ms) | Throughput (FPS) | Avg Power (W) | Energy Eff (FPS/W) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        md.append(f"| {r['model']} | {r['prec']} | {r['lat_ms']:.2f} | {r['fps']:.1f} | {r['power_w']:.2f} | {r['fps_per_w']:.1f} |")
    out_md = BASE_DIR / "ORIN_BENCHMARK_RESULT.md"
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\n压测完成！论文表格已写入: {out_md}")

if __name__ == "__main__":
    main()
