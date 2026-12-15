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
import torch.nn.functional as F

PROJECT_ROOT = Path(r"./data")
LOCAL_YOLO26_DIR = PROJECT_ROOT / "YOLO26"
if (LOCAL_YOLO26_DIR / "ultralytics").exists() and str(LOCAL_YOLO26_DIR) not in sys.path:
    sys.path.insert(0, str(LOCAL_YOLO26_DIR))

import models.spg_modules as pv_yolo26_modules  # noqa: F401
from models.spg_modules import PVSoftGateRefV2, bind_pv_prior_bus, build_smart_init_ckpt
from models.spg_trainer import PVDetectionTrainer
from ultralytics import YOLO
from utils.metrics_logger import append_log

EXP_TAG = "Full_PV_YOLO26_v3_P345"
YAML_PATH = PROJECT_ROOT / "cfg_pv" / "yolo26n_Full_v3_P345.yaml"
INIT_PT_PATH = PROJECT_ROOT / "runs" / "ablation" / "_init_weights" / "init_yolo26n_Full_v3_P345.pt"
VIS_OUT_DIR = PROJECT_ROOT / "runs" / "ablation" / "_step3_6_v3_p345_vis"

PV_CFG = {
    "use_pv_prior": True,
    "pv_loss_gain": 1.5,
    "use_nwd": False,
}

# 与 Step 1.1 严格锁定的超参数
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

# 原版 yolo26.yaml (0..23) -> Full_v3_P345 (0..29) 精确 3头对3头权重迁移
V3_P345_LAYER_MAP = {
    **{i: i for i in range(14)},  # 0..13 完全一致
    16: 19,  # Raw P3 C3k2
    17: 20,  # Conv P3->P4
    19: 22,  # Raw P4 C3k2
    20: 23,  # Conv P4->P5
    22: 25,  # Raw P5 C3k2
    23: 29,  # Detect([64, 128, 256], 满血 c3=64)
}

DATASETS = ["PV-HSD-2025", "ThermoSolar-PV"]
M2EA_DIR = PROJECT_ROOT / "datasets_clean" / "Unseen_M2EA_TestFrames" / "images"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

def find_pretrained_yolo26n() -> str:
    for cand in [PROJECT_ROOT / "yolo26n.pt", LOCAL_YOLO26_DIR / "yolo26n.pt", PROJECT_ROOT / "weights" / "yolo26n.pt"]:
        if cand.exists():
            return str(cand)
    return "yolo26n.pt"

def find_dataset_yaml(ds_name: str) -> Path:
    ds_dir = PROJECT_ROOT / "datasets_clean" / ds_name
    for cand in [ds_dir / "data.yaml", ds_dir / "dataset.yaml", ds_dir / f"{ds_name}.yaml"]:
        if cand.exists():
            return cand
    return sorted(ds_dir.glob("*.yaml"))[0]

def quick_forward_check(init_pt: str):
    y = YOLO(init_pt)
    m = y.model.cuda().eval()
    ph = bind_pv_prior_bus(m)
    with torch.no_grad():
        _ = m(torch.randn(2, 3, 640, 640, device="cuda"))
    det = m.model[-1]
    det_params = sum(p.numel() for p in det.parameters())
    assert ph is not None and ph._bus.prob is not None, "PVPriorHeadP4 总线未写入概率图！"
    print(
        f"[v3_P345 前向自检通过] P4先验={tuple(ph._bus.prob.shape)} | "
        f"总参数={sum(p.numel() for p in m.parameters())/1e6:.3f} M | Detect参数={det_params:,}"
    )
    del y, m
    torch.cuda.empty_cache()

def inspect_v3_alphas(model: torch.nn.Module) -> str:
    items = []
    for idx, m in enumerate(model.model):
        if isinstance(m, PVSoftGateRefV2):
            a = float(m.get_alpha().item())
            items.append(f"L{idx}({m.scale_mode}, dil={m.dilate_prior}, alpha={a:.3f} in [{m.alpha_min},{m.alpha_max}])")
    return ", ".join(items)

def box_iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    xx1 = np.maximum(a[:, None, 0], b[None, :, 0])
    yy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    xx2 = np.minimum(a[:, None, 2], b[None, :, 2])
    yy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
    aa = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    ab = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + ab[None, :] - inter, 1e-6)

def eval_pv_boxes(pred_xyxy: np.ndarray, gt: np.ndarray, t_bin: np.ndarray, w: int, h: int):
    iou_m = box_iou_matrix(pred_xyxy, gt)
    gt_hit = np.zeros(len(gt), dtype=bool)
    tp, fp, fp_out = 0, 0, 0
    for pi in range(len(pred_xyxy)):
        if len(gt) > 0:
            gi = int(np.argmax(iou_m[pi]))
            if iou_m[pi, gi] >= 0.5 and not gt_hit[gi]:
                gt_hit[gi] = True
                tp += 1
                continue
        fp += 1
        x1, y1 = max(0, min(w - 1, int(pred_xyxy[pi, 0]))), max(0, min(h - 1, int(pred_xyxy[pi, 1])))
        x2, y2 = max(x1 + 1, min(w, int(pred_xyxy[pi, 2]))), max(y1 + 1, min(h, int(pred_xyxy[pi, 3])))
        if float(t_bin[y1:y2, x1:x2].mean()) < 0.10:
            fp_out += 1
    return tp, fp, fp_out, gt_hit

def run_whitebox_audit(eval_model: YOLO) -> list[str]:
    VIS_OUT_DIR.mkdir(parents=True, exist_ok=True)
    prior_head = bind_pv_prior_bus(eval_model.model)

    test_img_dir = PROJECT_ROOT / "datasets_clean" / "PV-HSD-2025" / "test" / "images"
    test_lbl_dir = PROJECT_ROOT / "datasets_clean" / "PV-HSD-2025" / "test" / "labels"
    test_msk_dir = PROJECT_ROOT / "datasets_clean" / "PV-HSD-2025" / "test" / "pv_masks"
    test_imgs = sorted(p for p in test_img_dir.iterdir() if p.suffix.lower() in IMG_EXTS)

    inter_seg, union_seg = 0.0, 0.0
    size_bins = {"<=10px": [0, 0], "10-20px": [0, 0], ">20px": [0, 0]}
    raw_stat, cal_raw_stat, cal_safe_stat = [0, 0, 0], [0, 0, 0], [0, 0, 0]

    for img_p in test_imgs:
        bgr = cv2.imdecode(np.fromfile(str(img_p), dtype=np.uint8), cv2.IMREAD_COLOR)
        h, w = bgr.shape[:2]
        lbl_p = test_lbl_dir / f"{img_p.stem}.txt"
        rows = []
        if lbl_p.exists():
            for ln in lbl_p.read_text(encoding="utf-8", errors="ignore").splitlines():
                ps = ln.strip().split()
                if len(ps) >= 5:
                    xc, yc, bw, bh = float(ps[1]) * w, float(ps[2]) * h, float(ps[3]) * w, float(ps[4]) * h
                    rows.append([xc - bw / 2, yc - bh / 2, xc + bw / 2, yc + bh / 2])
        gt = np.array(rows, dtype=np.float32) if rows else np.zeros((0, 4), dtype=np.float32)
        t_msk = cv2.imdecode(np.fromfile(str(test_msk_dir / f"{img_p.stem}.png"), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        t_bin = (t_msk >= 128).astype(np.uint8)

        res = eval_model.predict(source=bgr, imgsz=640, conf=0.25, device=0, verbose=False)[0]
        pred = res.boxes.xyxy.cpu().numpy() if (res.boxes is not None and len(res.boxes) > 0) else np.zeros((0, 4), dtype=np.float32)
        confs = res.boxes.conf.cpu().numpy() if (res.boxes is not None and len(res.boxes) > 0) else np.zeros((0,), dtype=np.float32)

        pr_t = prior_head._bus.prob.detach().float()
        pr_safe_t = F.max_pool2d(pr_t, kernel_size=3, stride=1, padding=1)
        stu_hw = cv2.resize(pr_t[0, 0].cpu().numpy(), (w, h), interpolation=cv2.INTER_LINEAR)
        stu_safe_hw = cv2.resize(pr_safe_t[0, 0].cpu().numpy(), (w, h), interpolation=cv2.INTER_LINEAR)

        s_bin = (stu_hw >= 0.5).astype(np.uint8)
        inter_seg += float((s_bin & t_bin).sum())
        union_seg += float((s_bin | t_bin).sum())

        tp, fp, fp_out, gt_hit = eval_pv_boxes(pred, gt, t_bin, w, h)
        raw_stat[0] += tp; raw_stat[1] += fp; raw_stat[2] += fp_out
        for gi in range(len(gt)):
            s_px = max(gt[gi, 2] - gt[gi, 0], gt[gi, 3] - gt[gi, 1])
            bk = "<=10px" if s_px <= 10.0 else ("10-20px" if s_px <= 20.0 else ">20px")
            size_bins[bk][1] += 1
            if gt_hit[gi]:
                size_bins[bk][0] += 1

        if len(pred) > 0:
            keep_r, keep_s = [], []
            for pi, (x1, y1, x2, y2) in enumerate(pred):
                ix1, iy1 = max(0, min(w - 1, int(x1))), max(0, min(h - 1, int(y1)))
                ix2, iy2 = max(ix1 + 1, min(w, int(x2))), max(iy1 + 1, min(h, int(y2)))
                if confs[pi] * (0.25 + 0.75 * float(stu_hw[iy1:iy2, ix1:ix2].mean())) >= 0.25:
                    keep_r.append(pi)
                if confs[pi] * (0.25 + 0.75 * float(stu_safe_hw[iy1:iy2, ix1:ix2].mean())) >= 0.25:
                    keep_s.append(pi)
            for keep_idx, stat_arr in [(keep_r, cal_raw_stat), (keep_s, cal_safe_stat)]:
                pk = pred[keep_idx] if keep_idx else np.zeros((0, 4), dtype=np.float32)
                c_tp, c_fp, c_out, _ = eval_pv_boxes(pk, gt, t_bin, w, h)
                stat_arr[0] += c_tp; stat_arr[1] += c_fp; stat_arr[2] += c_out

    seg_iou = inter_seg / max(union_seg, 1.0)
    n_test = len(test_imgs)
    lines = [
        f"  [白盒体检 @ PV-HSD Test (conf=0.25)] 学生P4先验IoU={seg_iou:.4f}",
        f"    - 原始输出                 : TP={raw_stat[0]} | FP={raw_stat[1]} | 板外FP={raw_stat[2]} (B-FPPI={raw_stat[2]/n_test:.4f})",
        f"    - 框校准(beta=0.25 无缓冲)  : TP={cal_raw_stat[0]} | FP={cal_raw_stat[1]} | 板外FP={cal_raw_stat[2]} (B-FPPI={cal_raw_stat[2]/n_test:.4f})",
        f"    - 框校准(beta=0.25 3x3保护) : TP={cal_safe_stat[0]} | FP={cal_safe_stat[1]} | 板外FP={cal_safe_stat[2]} (B-FPPI={cal_safe_stat[2]/n_test:.4f})",
        "  [分尺度召回(IoU=0.5, 原始输出)] " + " | ".join(f"{k}: {v[0]}/{v[1]} ({v[0]/max(1,v[1])*100:.2f}%)" for k, v in size_bins.items()),
    ]

    if M2EA_DIR.exists():
        m2ea_imgs = sorted(p for p in M2EA_DIR.iterdir() if p.suffix.lower() in IMG_EXTS)
        rg_raw, rg_safe = {}, {}
        non_pv_areas = []
        r01_txt = ""
        for mp in m2ea_imgs:
            rg = mp.name.split("__")[0]
            bgr = cv2.imdecode(np.fromfile(str(mp), dtype=np.uint8), cv2.IMREAD_COLOR)
            h, w = bgr.shape[:2]
            res = eval_model.predict(source=bgr, imgsz=640, conf=0.25, device=0, verbose=False)[0]
            xyxy = res.boxes.xyxy.cpu().numpy() if (res.boxes is not None and len(res.boxes) > 0) else np.zeros((0, 4), dtype=np.float32)
            confs = res.boxes.conf.cpu().numpy() if (res.boxes is not None and len(res.boxes) > 0) else np.zeros((0,), dtype=np.float32)
            pr_t = prior_head._bus.prob.detach().float()
            pr_safe_t = F.max_pool2d(pr_t, kernel_size=3, stride=1, padding=1)
            stu_hw = cv2.resize(pr_t[0, 0].cpu().numpy(), (w, h), interpolation=cv2.INTER_LINEAR)
            stu_safe_hw = cv2.resize(pr_safe_t[0, 0].cpu().numpy(), (w, h), interpolation=cv2.INTER_LINEAR)
            fg_pct = float((stu_hw >= 0.5).mean()) * 100.0
            if "DJI_0153_T" in mp.name:
                non_pv_areas.append(fg_pct)

            safe_keep = []
            for pi, ((x1, y1, x2, y2), cf) in enumerate(zip(xyxy, confs)):
                ix1, iy1 = max(0, min(w - 1, int(x1))), max(0, min(h - 1, int(y1)))
                ix2, iy2 = max(ix1 + 1, min(w, int(x2))), max(iy1 + 1, min(h, int(y2)))
                if cf * (0.25 + 0.75 * float(stu_safe_hw[iy1:iy2, ix1:ix2].mean())) >= 0.25:
                    safe_keep.append(pi)

            rg_raw[rg] = rg_raw.get(rg, 0) + len(xyxy)
            rg_safe[rg] = rg_safe.get(rg, 0) + len(safe_keep)

            if any(t in mp.name for t in ("DJI_0153_T__f000343", "DJI_0188_T__f016199")):
                heat = cv2.applyColorMap(np.clip(stu_hw * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
                vis = cv2.addWeighted(bgr, 0.55, heat, 0.45, 0)
                for pi in safe_keep:
                    x1, y1, x2, y2 = xyxy[pi]
                    cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (255, 255, 255), 2)
                cv2.putText(vis, f"v3_P345 | StuPV={fg_pct:.1f}% | raw={len(xyxy)} cal={len(safe_keep)}", (10, 26),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
                ok, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                if ok:
                    buf.tofile(str(VIS_OUT_DIR / f"v3_P345__{mp.name}"))
                if "f000343" in mp.name:
                    r01_txt = f"rank01学生光伏占比={fg_pct:.1f}% | raw={len(xyxy)} -> 保护校准={len(safe_keep)} (基线=32)"

        lines.append(f"  [M2EA 全工况 原始检出框] {rg_raw}")
        lines.append(f"  [M2EA 全工况 保护校准框] {rg_safe}")
        lines.append(
            f"  [M2EA DJI_0153_T (40帧)] raw={rg_raw.get('edge_strong_clutter', 0)} -> 保护校准={rg_safe.get('edge_strong_clutter', 0)} (基线=131) | "
            f"学生平均光伏占比={np.mean(non_pv_areas):.2f}% | {r01_txt}"
        )
    return lines

def format_metrics(split_tag: str, res, names: dict) -> tuple[list[str], dict]:
    p, r, map50, map50_95 = float(res.box.mp), float(res.box.mr), float(res.box.map50), float(res.box.map)
    sp = res.speed
    lines = [
        f"  [{split_tag:4s}] P={p:.4f} | R={r:.4f} | mAP@0.5={map50:.4f} | mAP@0.5:0.95={map50_95:.4f}",
        f"        Speed(ms/img): preprocess={sp.get('preprocess', 0):.2f}, inference={sp.get('inference', 0):.2f}, postprocess={sp.get('postprocess', 0):.2f}",
    ]
    if len(names) > 1 and hasattr(res.box, "ap50") and hasattr(res.box, "ap"):
        lines.append("        Per-Class AP50 / AP50-95:")
        for idx, cname in names.items():
            lines.append(f"          - {idx}:{cname:<24s} AP50={float(res.box.ap50[idx]):.4f} | AP50-95={float(res.box.ap[idx]):.4f}")
    return lines, {"P": p, "R": r, "mAP50": map50, "mAP50_95": map50_95}

def main():
    pre_pt = find_pretrained_yolo26n()
    init_pt = str(
        build_smart_init_ckpt(
            yaml_path=YAML_PATH,
            pretrained_pt=pre_pt,
            save_init_pt=INIT_PT_PATH,
            layer_index_map=V3_P345_LAYER_MAP,
            shift_detect_src_idx=None,
        )
    )
    quick_forward_check(init_pt)

    for ds_name in DATASETS:
        data_yaml = find_dataset_yaml(ds_name)
        run_name = f"yolo26n_{EXP_TAG}_{ds_name}"
        print(f"\n================ 开始训练 {run_name} ================")

        overrides = {
            "model": init_pt,
            "data": str(data_yaml),
            "project": str(PROJECT_ROOT / "runs" / "ablation"),
            "name": run_name,
            "exist_ok": True,
            **TRAIN_KWARGS,
        }
        trainer = PVDetectionTrainer(overrides=overrides, pv_cfg=PV_CFG)
        trainer.train()

        best_pt = Path(trainer.save_dir) / "weights" / "best.pt"
        eval_model = YOLO(str(best_pt))
        bind_pv_prior_bus(eval_model.model)

        params_m = sum(p.numel() for p in eval_model.model.parameters()) / 1e6
        alpha_info = inspect_v3_alphas(eval_model.model)

        val_res = eval_model.val(data=str(data_yaml), split="val", imgsz=640, batch=32, device=0, plots=False)
        test_res = eval_model.val(data=str(data_yaml), split="test", imgsz=640, batch=32, device=0, plots=True)

        val_lines, _ = format_metrics("VAL", val_res, eval_model.names)
        test_lines, test_m = format_metrics("TEST", test_res, eval_model.names)
        base = BASELINE_TEST[ds_name]
        delta_line = (
            f"  [Δ vs Step1.1 TEST] ΔP={test_m['P']-base['P']:+.4f} | ΔR={test_m['R']-base['R']:+.4f} | "
            f"ΔmAP@0.5={test_m['mAP50']-base['mAP50']:+.4f} | ΔmAP@0.5:0.95={test_m['mAP50_95']-base['mAP50_95']:+.4f}"
        )

        audit_lines = run_whitebox_audit(eval_model) if ds_name == "PV-HSD-2025" else []

        report = "\n".join([
            f"[Step 3.6] yolo26n_{EXP_TAG} @ {ds_name} (满血P3-P5 + 语义P4先验 + 3x3边界保护非级联软门控 + 门控SPD-P2)",
            f"- 配置文件: {YAML_PATH}",
            f"- 消融开关: {PV_CFG}",
            f"- 权重产物: {best_pt}",
            f"- 模型复杂度: Params = {params_m:.3f} M | 门控底噪: {alpha_info}",
            "",
            *val_lines,
            *test_lines,
            delta_line,
            *audit_lines,
        ])
        print("\n" + report)
        append_log(f"Step 3.6 - yolo26n_{EXP_TAG} @ {ds_name} 满血P3-P5定稿结果", report)

        del trainer, eval_model
        torch.cuda.empty_cache()

if __name__ == "__main__":
    main()
