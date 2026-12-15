import sys
from pathlib import Path
import torch

from utils.metrics_logger import append_log

PROJECT_ROOT = Path(r"./data")
LOCAL_YOLO26_DIR = PROJECT_ROOT / "YOLO26"

# 如果 ./data 下有本地 ultralytics 源码，优先加载，确保后续魔改源码无缝生效
if (LOCAL_YOLO26_DIR / "ultralytics").exists():
    sys.path.insert(0, str(LOCAL_YOLO26_DIR))

import ultralytics
from ultralytics import YOLO

# 选择要运行的基线模型：先跑 yolo26n，跑通后可改为 "yolo26s.pt" 再跑一轮对比
# 如果权重已下载到本地（例如 ./data
MODEL_WEIGHTS = "yolo26n.pt"
MODEL_TAG = "yolo26n_baseline"

# 要顺序训练并评估的数据集列表（先跑主库 PV-HSD-2025，也可两库一起无人值守连跑）
DATASETS = [
    ("PV-HSD-2025", PROJECT_ROOT / "datasets_clean" / "PV-HSD-2025" / "data.yaml"),
    ("ThermoSolar-PV", PROJECT_ROOT / "datasets_clean" / "ThermoSolar-PV" / "data.yaml"),
]

# 全局锁定超参数（后续所有消融实验与竞品对比严格沿用）
TRAIN_CFG = dict(
    epochs=150,
    imgsz=640,
    batch=32,          # 若显存紧张可降为 16
    workers=4,         # Windows 多进程稳妥值
    device=0,
    seed=42,
    deterministic=True,
    close_mosaic=10,
    patience=50,
    amp=True,
    cache="ram",
)

def get_model_complexity(model: YOLO) -> tuple[float, float]:
    """安全提取模型参数量 (M) 与计算量 (GFLOPs)"""
    try:
        info = model.info(detailed=False, verbose=False)
        if isinstance(info, tuple) and len(info) >= 4:
            params_m = float(info[1]) / 1e6
            gflops = float(info[3])
            return params_m, gflops
    except Exception:
        pass
    params_m = sum(p.numel() for p in model.model.parameters()) / 1e6
    return params_m, -1.0

def format_metrics(tag: str, metrics, class_names: dict) -> list[str]:
    """格式化单次评估（val / test）的核心指标"""
    box = metrics.box
    speed = getattr(metrics, "speed", {}) or {}
    lines = [
        f"  [{tag}] P={box.mp:.4f} | R={box.mr:.4f} | mAP@0.5={box.map50:.4f} | mAP@0.5:0.95={box.map:.4f}",
        f"        Speed(ms/img): preprocess={speed.get('preprocess', 0):.2f}, "
        f"inference={speed.get('inference', 0):.2f}, postprocess={speed.get('postprocess', 0):.2f}",
    ]
    # 多类别数据集同时记录每一类的 AP50 与 AP50-95（论文细粒度分析必备）
    if len(class_names) > 1 and hasattr(box, "ap50") and hasattr(box, "ap"):
        lines.append("        Per-Class AP50 / AP50-95:")
        for idx, ap50_val in enumerate(box.ap50):
            cname = class_names.get(idx, str(idx))
            ap_val = box.ap[idx] if idx < len(box.ap) else 0.0
            lines.append(f"          - {idx}:{cname:<24s} AP50={ap50_val:.4f} | AP50-95={ap_val:.4f}")
    return lines

def run_one_dataset(ds_name: str, data_yaml: Path):
    if not data_yaml.exists():
        print(f"[跳过] 找不到数据集配置: {data_yaml}")
        return

    run_project = PROJECT_ROOT / "runs" / "baseline"
    run_name = f"{MODEL_TAG}_{ds_name}"

    print(f"\n{'='*70}")
    print(f"开始基线训练: {MODEL_TAG} @ {ds_name}")
    print(f"Ultralytics 路径: {ultralytics.__file__} (v{ultralytics.__version__})")
    print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    print(f"{'='*70}\n")

    model = YOLO(MODEL_WEIGHTS)
    train_results = model.train(
        data=str(data_yaml),
        project=str(run_project),
        name=run_name,
        exist_ok=True,
        **TRAIN_CFG,
    )

    save_dir = Path(train_results.save_dir)
    best_pt = save_dir / "weights" / "best.pt"
    assert best_pt.exists(), f"未找到训练产物 best.pt: {best_pt}"

    # 加载最佳权重，分别在 val 和严格独立的 test 集上评估
    best_model = YOLO(str(best_pt))
    params_m, gflops = get_model_complexity(best_model)

    print(f"\n>>> 正在评估 best.pt [{ds_name}] - VAL 集...")
    val_metrics = best_model.val(
        data=str(data_yaml),
        split="val",
        imgsz=TRAIN_CFG["imgsz"],
        batch=TRAIN_CFG["batch"],
        device=TRAIN_CFG["device"],
        workers=TRAIN_CFG["workers"],
        project=str(run_project),
        name=f"{run_name}_eval_val",
        exist_ok=True,
    )

    print(f"\n>>> 正在评估 best.pt [{ds_name}] - 独立 TEST 集...")
    test_metrics = best_model.val(
        data=str(data_yaml),
        split="test",
        imgsz=TRAIN_CFG["imgsz"],
        batch=TRAIN_CFG["batch"],
        device=TRAIN_CFG["device"],
        workers=TRAIN_CFG["workers"],
        project=str(run_project),
        name=f"{run_name}_eval_test",
        exist_ok=True,
    )

    class_names = best_model.names if isinstance(best_model.names, dict) else {
        i: n for i, n in enumerate(best_model.names)
    }

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    log_lines = [
        f"[Step 1.1] {MODEL_TAG} @ {ds_name} 基线训练与独立测试集评估",
        f"- 环境: Python {sys.version.split()[0]} | PyTorch {torch.__version__} | Ultralytics {ultralytics.__version__} | GPU: {gpu_name}",
        f"- Ultralytics 加载路径: {ultralytics.__file__}",
        f"- 权重产物: {best_pt}",
        f"- 锁定超参数: {TRAIN_CFG}",
        f"- 模型复杂度: Params = {params_m:.3f} M | GFLOPs = {gflops:.2f}",
        "",
    ]
    log_lines.extend(format_metrics("VAL ", val_metrics, class_names))
    log_lines.extend(format_metrics("TEST", test_metrics, class_names))

    report = "\n".join(log_lines)
    print("\n" + report + "\n")
    append_log(f"Step 1.1 - {MODEL_TAG} @ {ds_name} 原版基线结果", report)

def main():
    for ds_name, data_yaml in DATASETS:
        run_one_dataset(ds_name, data_yaml)

if __name__ == "__main__":
    main()
