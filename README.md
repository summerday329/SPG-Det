# SPG-Det: Semantic-First Array Prior Gating for Photovoltaic Hotspot Detection

Official PyTorch and TensorRT implementation of **SPG-Det** (*Semantic-First Array Prior Gating for Cross-Site Robust Photovoltaic Hotspot Detection on Edge UAVs*).

## Overview

SPG-Det is a lightweight, NMS-free single-stage infrared detector designed for UAV photovoltaic (PV) inspection:
- **P4 Multi-Scale Dilated Prior Head (`PVPriorHeadP4`)**: 8.4K-parameter auxiliary prior head supervised offline by PV array masks during training, reshaping shared backbone semantics without loading a segmentation model at inference.
- **Boundary-Protected Non-Cascaded Parallel Soft Gating**: Applies a parameter-free `3x3` max-pooling boundary buffer to preserve hotspots near module frames while preventing progressive feature attenuation across PANet.
- **Prior-Gated Shallow Feature Injection (`SPD-P2F`) & `SA-NWD` Loss**: Injects stride-4 spatial details into P3 without adding P2 detection head query redundancy, paired with scale-adaptive NWD regression and inference-time box-level prior calibration.

## Repository Structure

```text
SPG-Det/
├── configs/                # Model architecture YAML files
├── models/
│   ├── spg_modules.py      # PVPriorHeadP4, 3x3 boundary buffer, parallel soft gating, SPD-P2F
│   └── spg_trainer.py      # Offline prior loss, SA-NWD loss, and box-level prior calibration
├── train/
│   ├── train_baseline.py   # YOLO26n baseline training
│   ├── train_spg_det.py    # SPG-Det training and evaluation on PV-HSD-2025
│   ├── train_spg_det_zerofp.py
│   ├── train_thermosolar.py
│   └── run_ablations.py
├── deploy/
│   ├── trt_benchmark.py    # TensorRT FP16 latency and board power benchmark on Jetson Orin
│   └── e2e_trt_demo.py     # End-to-end TensorRT inference with CPU 3x3 box calibration
└── utils/
    └── metrics_logger.py
```

## Environment Setup

```bash
conda create -n spg-det python=3.10 -y
conda activate spg-det
pip install -r requirements.txt
```

## Datasets

1. **PV-HSD-2025**: Place images, detection labels, and offline PV array binary masks under `./data/PV-HSD-2025/`.
2. **ThermoSolar-PV**: Download from [Kaggle](https://www.kaggle.com/datasets/pkdarabi/solarpanel) and organize under `./data/ThermoSolar-PV/`.
3. **Cross-Site Non-PV Clutter Test Set**: Anonymized infrared test frames (with all flight telemetry and GPS metadata stripped) can be placed under `./data/m2ea_clutter/`.

## Training & Evaluation

```bash
# Train SPG-Det on PV-HSD-2025 (640x640, batch=32, 150 epochs, close_mosaic=10)
python train/train_spg_det.py --data ./data/PV-HSD-2025/data.yaml --cfg configs/spg_det.yaml

# Train zero-false-positive operating point (SPG-Det-ZeroFP)
python train/train_spg_det_zerofp.py --data ./data/PV-HSD-2025/data.yaml --cfg configs/spg_det_zerofp.yaml

# Run ablation suite (+M1, +M2, Variants A-D)
python train/run_ablations.py --data ./data/PV-HSD-2025/data.yaml
```

## Jetson Orin Nano Super Deployment (TensorRT FP16)

Export static `640x640` dual-output ONNX (`det_out: 1x300x6`, `pv_prior_40x40: 1x1x40x40`), build a TensorRT FP16 engine, and run hardware benchmarks:

```bash
trtexec --onnx=spg_det.onnx --saveEngine=spg_det_fp16.engine --fp16
python deploy/trt_benchmark.py --engine spg_det_fp16.engine
python deploy/e2e_trt_demo.py --engine spg_det_fp16.engine --source ./data/m2ea_clutter
```

## Main Results

| Model | Params (M) | PV-HSD mAP@0.5 | Recall | B-FPPI | M2EA Clutter FP | Orin MAXN FPS (FP16) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| YOLO26n (Baseline) | 2.504 | 70.96% | 68.70% | 0.2787 | 131 | 252.0 |
| SPG-Det-ZeroFP | 2.533 | 70.80% | 69.16% | 0.2426 | **0** | 191.9 |
| **SPG-Det** | **2.533** | **71.59%** | **71.22%** | **0.2148** | **28** | **192.1** |
