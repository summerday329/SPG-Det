import sys
from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import sys
from pathlib import Path

PROJECT_ROOT = Path(r"./data")
LOCAL_YOLO26_DIR = PROJECT_ROOT / "YOLO26"
if (LOCAL_YOLO26_DIR / "ultralytics").exists() and str(LOCAL_YOLO26_DIR) not in sys.path:
    sys.path.insert(0, str(LOCAL_YOLO26_DIR))

import torch
import models.spg_modules as pv_yolo26_modules  # noqa: F401  自动注册 SPDP2Down 等自定义模块
from models.spg_modules import build_smart_init_ckpt
from ultralytics import YOLO
from ultralytics.utils.torch_utils import get_flops
from utils.metrics_logger import append_log

EXP_TAG = "M1_spdp2f"
YAML_PATH = PROJECT_ROOT / "cfg_pv" / "yolo26n_M1_spdp2f.yaml"
INIT_CKPT_PATH = PROJECT_ROOT / "runs" / "ablation" / "_init_weights" / "init_yolo26n_M1_spdp2f.pt"

# 与 Step 1.1 严格锁定的超参数（确保消融实验绝对公平）
TRAIN_KWARGS = {
    "epochs": 150,
    "imgsz": 640,
    "batch": 32,
    "workers": 4,
    "device": 0,
    "seed": 42,
    "deterministic": True,
    "close_mosaic": 10,
    "patience": 50,
    "amp": True,
    "cache": "ram",
}

# Step 1.1 独立测试集基线锚点（用于自动打印增益 delta）
BASELINE_TEST = {
    "PV-HSD-2025": {"P": 0.7116, "R": 0.6870, "mAP50": 0.7096, "mAP50_95": 0.2938},
    "ThermoSolar-PV": {"P": 0.6745, "R": 0.6653, "mAP50": 0.6865, "mAP50_95": 0.5104},
}

# 原版 yolo26.yaml 层号 -> M1 yaml 层号映射（公平继承 backbone + head 预训练权重）
M1_LAYER_MAP = {
    **{i: i for i in range(15)},  # 0..14 完全一致
    16: 17,  # P3 C3k2 (内部模块权重迁移)
    17: 18,  # Conv down P3->P4
    19: 20,  # P4 C3k2
    20: 21,  # Conv down P4->P5
    22: 23,  # P5 C3k2
    23: 24,  # Detect (回归分支迁移)
}

DATASETS = ["PV-HSD-2025", "ThermoSolar-PV"]

def find_pretrained_yolo26n() -> str:
    for cand in [
        PROJECT_ROOT / "yolo26n.pt",
        LOCAL_YOLO26_DIR / "yolo26n.pt",
        PROJECT_ROOT / "weights" / "yolo26n.pt",
    ]:
        if cand.exists():
            return str(cand)
    return "yolo26n.pt"

def find_dataset_yaml(ds_name: str) -> Path:
    ds_dir = PROJECT_ROOT / "datasets_clean" / ds_name
    for cand in [
        ds_dir / "data.yaml",
        ds_dir / "dataset.yaml",
        ds_dir / f"{ds_name}.yaml",
        PROJECT_ROOT / "datasets_clean" / f"{ds_name}.yaml",
    ]:
        if cand.exists():
            return cand
    yamls = sorted(ds_dir.glob("*.yaml"))
    if yamls:
        return yamls[0]
    raise FileNotFoundError(f"未在 {ds_dir} 找到数据集 YAML 配置文件")

def safe_model_complexity(yolo_model: YOLO) -> tuple[float, float]:
    m = yolo_model.model
    params_m = sum(p.numel() for p in m.parameters()) / 1e6
    try:
        gflops = float(get_flops(m, imgsz=640))
    except Exception:
        gflops = -1.0
    return params_m, gflops

def format_metrics(split_tag: str, res, names: dict) -> tuple[list[str], dict]:
    p = float(res.box.mp)
    r = float(res.box.mr)
    map50 = float(res.box.map50)
    map50_95 = float(res.box.map)
    sp = res.speed
    lines = [
        f"  [{split_tag:4s}] P={p:.4f} | R={r:.4f} | mAP@0.5={map50:.4f} | mAP@0.5:0.95={map50_95:.4f}",
        f"        Speed(ms/img): preprocess={sp.get('preprocess', 0):.2f}, "
        f"inference={sp.get('inference', 0):.2f}, postprocess={sp.get('postprocess', 0):.2f}",
    ]
    if len(names) > 1 and hasattr(res.box, "ap50") and hasattr(res.box, "ap"):
        lines.append("        Per-Class AP50 / AP50-95:")
        for idx, cname in names.items():
            ap50_i = float(res.box.ap50[idx]) if idx < len(res.box.ap50) else 0.0
            ap_i = float(res.box.ap[idx]) if idx < len(res.box.ap) else 0.0
            lines.append(f"          - {idx}:{cname:<24s} AP50={ap50_i:.4f} | AP50-95={ap_i:.4f}")
    return lines, {"P": p, "R": r, "mAP50": map50, "mAP50_95": map50_95}

def main():
    pre_pt = find_pretrained_yolo26n()
    init_pt = build_smart_init_ckpt(YAML_PATH, pre_pt, INIT_CKPT_PATH, M1_LAYER_MAP)

    for ds_name in DATASETS:
        data_yaml = find_dataset_yaml(ds_name)
        run_name = f"yolo26n_{EXP_TAG}_{ds_name}"
        print(f"\n================ 开始训练 {run_name} ({data_yaml}) ================")

        model = YOLO(str(init_pt))
        train_res = model.train(
            data=str(data_yaml),
            project=str(PROJECT_ROOT / "runs" / "ablation"),
            name=run_name,
            exist_ok=True,
            **TRAIN_KWARGS,
        )

        best_pt = Path(train_res.save_dir) / "weights" / "best.pt"
        eval_model = YOLO(str(best_pt))
        params_m, gflops = safe_model_complexity(eval_model)

        val_res = eval_model.val(data=str(data_yaml), split="val", imgsz=640, batch=32, device=0, plots=False)
        test_res = eval_model.val(data=str(data_yaml), split="test", imgsz=640, batch=32, device=0, plots=True)

        val_lines, _ = format_metrics("VAL", val_res, eval_model.names)
        test_lines, test_m = format_metrics("TEST", test_res, eval_model.names)

        base = BASELINE_TEST[ds_name]
        delta_line = (
            f"  [Δ vs Step1.1 TEST] "
            f"ΔP={test_m['P']-base['P']:+.4f} | "
            f"ΔR={test_m['R']-base['R']:+.4f} | "
            f"ΔmAP@0.5={test_m['mAP50']-base['mAP50']:+.4f} | "
            f"ΔmAP@0.5:0.95={test_m['mAP50_95']-base['mAP50_95']:+.4f}"
        )

        report = "\n".join([
            f"[Step 3.1] yolo26n_{EXP_TAG} @ {ds_name} 消融训练与独立测试集评估",
            f"- 配置文件: {YAML_PATH}",
            f"- 权重产物: {best_pt}",
            f"- 锁定超参数: {TRAIN_KWARGS}",
            f"- 模型复杂度: Params = {params_m:.3f} M | GFLOPs = {gflops:.2f}",
            "",
            *val_lines,
            *test_lines,
            delta_line,
        ])
        print("\n" + report)
        append_log(f"Step 3.1 - yolo26n_{EXP_TAG} @ {ds_name} 消融结果", report)

        del model, eval_model
        torch.cuda.empty_cache()

if __name__ == "__main__":
    main()
