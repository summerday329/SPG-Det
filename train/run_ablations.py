import sys
from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import sys
from pathlib import Path

import cv2
import numpy as np
import torch

PROJECT_ROOT = Path(r"./data")
LOCAL_YOLO26_DIR = PROJECT_ROOT / "YOLO26"
if (LOCAL_YOLO26_DIR / "ultralytics").exists() and str(LOCAL_YOLO26_DIR) not in sys.path:
    sys.path.insert(0, str(LOCAL_YOLO26_DIR))

import models.spg_modules as pv_yolo26_modules  # noqa: F401
from models.spg_modules import PVPriorGateP3, PVSoftGateRef, bind_pv_prior_bus, build_smart_init_ckpt
from models.spg_trainer import PVE2ELoss, PVDetectionTrainer, PVYOLODataset
from ultralytics import YOLO
from ultralytics.cfg import get_cfg
from ultralytics.data.utils import check_det_dataset
from ultralytics.utils.torch_utils import get_flops
from utils.metrics_logger import append_log

# 建议先设 ONLY_SANITY_CHECK = False 直接跑；如果想先看 5 秒自检图再开训，改为 True
ONLY_SANITY_CHECK = False

# 按论文消融重要度排序，可按需删减或分批跑
RUN_EXPS = [
    "M3_nwd",              # 仅 M3 (像素空间 CIoU-NWD, 零推理开销)
    "M2_pvpgm_gate",       # 仅 M2-Gate (单阶段光伏阵列软门控)
    "Full_PV_YOLO26",      # 主打完整版: M1 (SPD-P2F) + M2-Gate + M3 (CIoU-NWD)
    #"M2_pvpgm_aux",        # 仅 M2-Aux (仅训练期先验蒸馏, 推理严格零增耗对照)
   # "Full_PV_YOLO26_Aux",  # 极速完整版: M1 + M2-Aux + M3 (端侧零门控增耗对照)
]

DATASETS = ["PV-HSD-2025", "ThermoSolar-PV"]

# 与 Step 1.1 严格锁定一致的超参数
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

BASELINE_TEST = {
    "PV-HSD-2025": {"P": 0.7116, "R": 0.6870, "mAP50": 0.7096, "mAP50_95": 0.2938},
    "ThermoSolar-PV": {"P": 0.6745, "R": 0.6653, "mAP50": 0.6865, "mAP50_95": 0.5104},
}

M2EA_ORIG_FRAME_DIR = PROJECT_ROOT / "datasets_clean" / "Unseen_M2EA_TestFrames" / "images"

# 公平预训练权重层索引映射 (yolo26.yaml -> 消融 YAML)
LAYER_MAPS = {
    "native": {i: i for i in range(24)},
    "M2_gate": {**{i: i for i in range(17)}, 17: 18, 19: 20, 20: 22, 22: 24, 23: 26},
    "M2_aux": {**{i: i for i in range(17)}, 17: 18, 19: 20, 20: 21, 22: 23, 23: 24},
    "Full_gate": {**{i: i for i in range(15)}, 16: 17, 17: 19, 19: 21, 20: 23, 22: 25, 23: 27},
    "Full_aux": {**{i: i for i in range(15)}, 16: 17, 17: 19, 19: 21, 20: 22, 22: 24, 23: 25},
}

EXP_SPECS = {
    "M3_nwd": {
        "yaml": LOCAL_YOLO26_DIR / "ultralytics" / "cfg" / "models" / "26" / "yolo26.yaml",
        "map_key": "native",
        "pv_cfg": {"use_pv_prior": False, "pv_loss_gain": 0.0, "use_nwd": True, "nwd_iou_ratio": 0.5, "nwd_constant": 12.8},
    },
    "M2_pvpgm_gate": {
        "yaml": PROJECT_ROOT / "cfg_pv" / "yolo26n_M2_pvpgm_gate.yaml",
        "map_key": "M2_gate",
        "pv_cfg": {"use_pv_prior": True, "pv_loss_gain": 1.5, "use_nwd": False, "nwd_iou_ratio": 0.5, "nwd_constant": 12.8},
    },
    "M2_pvpgm_aux": {
        "yaml": PROJECT_ROOT / "cfg_pv" / "yolo26n_M2_pvpgm_aux.yaml",
        "map_key": "M2_aux",
        "pv_cfg": {"use_pv_prior": True, "pv_loss_gain": 1.5, "use_nwd": False, "nwd_iou_ratio": 0.5, "nwd_constant": 12.8},
    },
    "Full_PV_YOLO26": {
        "yaml": PROJECT_ROOT / "cfg_pv" / "yolo26n_Full_M1M2Gate.yaml",
        "map_key": "Full_gate",
        "pv_cfg": {"use_pv_prior": True, "pv_loss_gain": 1.5, "use_nwd": True, "nwd_iou_ratio": 0.5, "nwd_constant": 12.8},
    },
    "Full_PV_YOLO26_Aux": {
        "yaml": PROJECT_ROOT / "cfg_pv" / "yolo26n_Full_M1M2Aux.yaml",
        "map_key": "Full_aux",
        "pv_cfg": {"use_pv_prior": True, "pv_loss_gain": 1.5, "use_nwd": True, "nwd_iou_ratio": 0.5, "nwd_constant": 12.8},
    },
}

def find_pretrained_yolo26n() -> str:
    for cand in [PROJECT_ROOT / "yolo26n.pt", LOCAL_YOLO26_DIR / "yolo26n.pt", PROJECT_ROOT / "weights" / "yolo26n.pt"]:
        if cand.exists():
            return str(cand)
    return "yolo26n.pt"

def find_dataset_yaml(ds_name: str) -> Path:
    ds_dir = PROJECT_ROOT / "datasets_clean" / ds_name
    for cand in [ds_dir / "data.yaml", ds_dir / "dataset.yaml", ds_dir / f"{ds_name}.yaml", PROJECT_ROOT / "datasets_clean" / f"{ds_name}.yaml"]:
        if cand.exists():
            return cand
    yamls = sorted(ds_dir.glob("*.yaml"))
    if yamls:
        return yamls[0]
    raise FileNotFoundError(f"未在 {ds_dir} 找到数据集 YAML")

def run_sanity_check():
    """5 秒前置自检：导出 4 张 Mosaic 同步增强核验图 + 跑通 Full_PV_YOLO26 一轮前向反向"""
    print("=== [Sanity Check] 验证 Mosaic/仿射 掩码同步对齐 & Full_PV_YOLO26 前向反向 ===")
    out_dir = PROJECT_ROOT / "runs" / "ablation" / "_sanity_check_sync"
    out_dir.mkdir(parents=True, exist_ok=True)

    data_yaml = find_dataset_yaml("PV-HSD-2025")
    data_dict = check_det_dataset(str(data_yaml))
    hyp = get_cfg(overrides={"imgsz": 640, "epochs": 150, "mosaic": 1.0, "fliplr": 0.5})

    ds = PVYOLODataset(
        img_path=data_dict["train"],
        imgsz=640,
        batch_size=4,
        augment=True,
        hyp=hyp,
        rect=False,
        cache=None,
        stride=32,
        data=data_dict,
    )

    samples = [ds[i] for i in range(4)]
    for idx, s in enumerate(samples):
        img_rgb = s["img"].permute(1, 2, 0).numpy()  # CHW RGB -> HWC
        bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        prob_u8 = s["pv_prob"].numpy()
        valid_u8 = s["pv_valid"].numpy()

        vis = bgr.copy()
        fg = (prob_u8 >= 128) & (valid_u8 > 0)
        vis[fg] = (vis[fg].astype(np.float32) * 0.6 + np.array([0, 220, 0], dtype=np.float32) * 0.4).astype(np.uint8)
        # 青色轮廓标出 IoA 有效监督区 (valid==1)，方便确认填充边/未过质检象限已屏蔽
        cnts, _ = cv2.findContours(valid_u8 * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, cnts, -1, (255, 255, 0), 2)
        # 红色框标出同步变换后的热斑 GT 框
        h, w = vis.shape[:2]
        for box in s["bboxes"].numpy():
            xc, yc, bw, bh = box[0] * w, box[1] * h, box[2] * w, box[3] * h
            cv2.rectangle(vis, (int(xc - bw / 2), int(yc - bh / 2)), (int(xc + bw / 2), int(yc + bh / 2)), (0, 0, 255), 2)
        ok, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        if ok:
            buf.tofile(str(out_dir / f"mosaic_sync_{idx}.jpg"))

    # 模拟 1 步完整前向 + 反向（测试 M1 + M2-Gate + M3 联合梯度）
    batch = PVYOLODataset.collate_fn(samples)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            batch[k] = v.to(device)
    batch["img"] = batch["img"].float() / 255.0
    batch["pv_prob"] = batch["pv_prob"].float() / 255.0
    batch["pv_valid"] = batch["pv_valid"].float()

    y = YOLO(str(EXP_SPECS["Full_PV_YOLO26"]["yaml"]))
    m = y.model.to(device).train()
    m.args = hyp
    crit = PVE2ELoss(m, use_pv_prior=True, pv_loss_gain=1.5, use_nwd=True, nwd_iou_ratio=0.5, nwd_constant=12.8)
    preds = m(batch["img"])
    loss, _ = crit(preds, batch)
    loss_scalar = loss.sum() if loss.ndim > 0 else loss
    loss_scalar.backward()
    print(f"  [自检通过] Forward+Backward 零报错 (loss={loss_scalar.item():.4f}) | 4 张 Mosaic 对齐核验图 -> {out_dir}\n")
    del y, m, crit, preds, loss
    torch.cuda.empty_cache()

def inspect_gate_alphas(model: torch.nn.Module) -> str:
    alphas = []
    for name, m in model.named_modules():
        if isinstance(m, PVPriorGateP3):
            a = float(torch.sigmoid(m.alpha_logit).item())
            alphas.append(f"P3(gate={m.gate_enabled}, alpha={a:.3f})")
        elif isinstance(m, PVSoftGateRef):
            a = float(torch.sigmoid(m.alpha_logit).item())
            alphas.append(f"Ref_s{m.stride_ratio}(alpha={a:.3f})")
    return ", ".join(alphas) if alphas else "None"

def probe_m2ea_non_pv_fp(eval_model: YOLO) -> str:
    """快速复测 M2EA 纯非光伏重灾场景 (DJI_0153_T, 40帧) 与 rank01 帧的板外误报变化"""
    if not M2EA_ORIG_FRAME_DIR.exists():
        return "未找到 M2EA 实拍帧目录，跳过误报复测"
    dji153_imgs = sorted(M2EA_ORIG_FRAME_DIR.glob("edge_strong_clutter__DJI_0153_T__*.jpg"))
    if not dji153_imgs:
        return "未找到 DJI_0153_T 实拍帧"

    total_boxes = 0
    triggered = 0
    rank01_boxes = -1
    max_conf = 0.0
    for p in dji153_imgs:
        res = eval_model.predict(source=str(p), imgsz=640, conf=0.25, device=0, verbose=False)[0]
        nb = len(res.boxes) if res.boxes is not None else 0
        total_boxes += nb
        if nb > 0:
            triggered += 1
            c_max = float(res.boxes.conf.max().item())
            max_conf = max(max_conf, c_max)
        if p.name.endswith("f000343.jpg"):
            rank01_boxes = nb

    return (
        f"M2EA 非光伏重灾区 DJI_0153_T (40帧, 基线=131框/rank01=32框): "
        f"触发帧={triggered}/40 | 总误报框={total_boxes} (Δ={total_boxes - 131:+d}) | "
        f"rank01误报={rank01_boxes} (Δ={rank01_boxes - 32:+d}) | 最高置信度={max_conf:.3f}"
    )

def format_metrics(split_tag: str, res, names: dict) -> tuple[list[str], dict]:
    p, r, map50, map50_95 = float(res.box.mp), float(res.box.mr), float(res.box.map50), float(res.box.map)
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
    run_sanity_check()
    if ONLY_SANITY_CHECK:
        print("ONLY_SANITY_CHECK=True，请先打开 runs\\ablation\\_sanity_check_sync 查看 4 张对齐图后再开训。")
        return

    pre_pt = find_pretrained_yolo26n()
    init_dir = PROJECT_ROOT / "runs" / "ablation" / "_init_weights"

    for exp_tag in RUN_EXPS:
        spec = EXP_SPECS[exp_tag]
        yaml_path = spec["yaml"]
        pv_cfg = spec["pv_cfg"]

        if spec["map_key"] == "native":
            init_pt = pre_pt
        else:
            init_pt = str(
                build_smart_init_ckpt(
                    yaml_path=yaml_path,
                    pretrained_pt=pre_pt,
                    save_init_pt=init_dir / f"init_yolo26n_{exp_tag}.pt",
                    layer_index_map=LAYER_MAPS[spec["map_key"]],
                )
            )

        for ds_name in DATASETS:
            data_yaml = find_dataset_yaml(ds_name)
            run_name = f"yolo26n_{exp_tag}_{ds_name}"
            print(f"\n================ 开始消融训练: {run_name} ================")

            overrides = {
                "model": init_pt,
                "data": str(data_yaml),
                "project": str(PROJECT_ROOT / "runs" / "ablation"),
                "name": run_name,
                "exist_ok": True,
                **TRAIN_KWARGS,
            }
            trainer = PVDetectionTrainer(overrides=overrides, pv_cfg=pv_cfg)
            trainer.train()

            best_pt = Path(trainer.save_dir) / "weights" / "best.pt"
            eval_model = YOLO(str(best_pt))
            bind_pv_prior_bus(eval_model.model)

            params_m = sum(p.numel() for p in eval_model.model.parameters()) / 1e6
            try:
                gflops = float(get_flops(eval_model.model, imgsz=640))
            except Exception:
                gflops = -1.0

            alpha_info = inspect_gate_alphas(eval_model.model)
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

            extra_lines = []
            if ds_name == "PV-HSD-2025":
                extra_lines.append("  [M2EA Zero-Shot 复测] " + probe_m2ea_non_pv_fp(eval_model))

            report = "\n".join([
                f"[Step 3.2] yolo26n_{exp_tag} @ {ds_name} 消融训练与独立测试集评估",
                f"- 配置文件: {yaml_path}",
                f"- 消融开关: {pv_cfg}",
                f"- 权重产物: {best_pt}",
                f"- 模型复杂度: Params = {params_m:.3f} M | GFLOPs = {gflops:.2f} | 门控底噪: {alpha_info}",
                "",
                *val_lines,
                *test_lines,
                delta_line,
                *extra_lines,
            ])
            print("\n" + report)
            append_log(f"Step 3.2 - yolo26n_{exp_tag} @ {ds_name} 消融结果", report)

            del trainer, eval_model
            torch.cuda.empty_cache()

if __name__ == "__main__":
    main()
