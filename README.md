# SPG-Det: Semantic-First Array Prior Gating for UAV Infrared Photovoltaic Hotspot Detection

Official PyTorch and TensorRT implementation of **SPG-Det** (*Semantic-First Array Prior Gating for UAV Infrared Photovoltaic Hotspot Detection*).

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10](https://img.shields.io/badge/Python-3.10-green.svg)](https://www.python.org/)
[![Release v1.0.0](https://img.shields.io/badge/Release-v1.0.0-orange.svg)](https://github.com/summerday329/SPG-Det/releases/tag/v1.0.0)

> **Optional visual tip:** Export Fig. 1 from the manuscript to `assets/architecture.png` and uncomment the line below to display the network diagram on the repository homepage.
> `<!-- ![SPG-Det Architecture](assets/architecture.png) -->`

---

## 1. Overview

Unmanned aerial vehicle (UAV) infrared inspection of photovoltaic (PV) plants faces two coupled challenges: early micro-hotspots ($\le 10$ pixels) are easily missed at operational flight altitudes, while periodic non-PV thermal structures (e.g., roof louvers, metal vents, mounting frames) trigger dense false alarms when models are deployed to unseen sites.

**SPG-Det** resolves this trade-off within an NMS-free lightweight single-stage architecture (`YOLO26n`, `reg_max=1`) without invoking an external segmentation model at inference:

- **Semantic-First P4 Array Prior Head (`PVPriorHeadP4`)**: An 8.4K-parameter multi-scale dilated depthwise head ($d \in \{1, 2, 4\}$) attached to the top-down P4 semantic layer ($40 \times 40$). Supervised offline by PV array binary masks during training ($\gamma = 1.0$), it reshapes shared backbone representations to separate real PV arrays from periodic non-PV clutter; the offline teacher is discarded before inference.
- **Boundary-Protected Non-Cascaded Parallel Soft Gating**: A parameter-free $3 \times 3$ max-pooling buffer ($M_{\mathrm{safe}}$) expands the array prior by one P4 grid cell to protect hotspots near module borders. Gating is moved out of the bottom-up PANet to the head inputs as a single-pass parallel soft modulation, preventing progressive feature attenuation.
- **Prior-Gated Shallow Feature Injection (`SPD-P2F`)**: Replaces an explicit P2 detection head (which quadruples anchor locations and degrades one-to-one classification capacity) by injecting prior-filtered stride-4 Space-to-Depth features into P3.
- **Scale-Adaptive NWD (`SA-NWD`) & Box-Level Prior Calibration**: Applies exponentially decaying NWD regression ($C = 8.0$, $\tau = 20.0$) for tiny targets and inference-time box confidence calibration ($\beta = 0.25$) using the exported `pv_prior_40x40` map.

---

## 2. Pretrained Weights & Anonymized Test Data

All release assets are hosted in [GitHub Releases (`v1.0.0`)](https://github.com/summerday329/SPG-Det/releases/tag/v1.0.0):

| Asset | Description | Format |
| :--- | :--- | :--- |
| `spg_det_pvhsd.pt` | SPG-Det trained on PV-HSD-2025 (2.533 M params, balanced operating point) | FP16 `state_dict` |
| `spg_det_zerofp_pvhsd.pt` | SPG-Det-ZeroFP trained on PV-HSD-2025 ($\lambda_{\mathrm{nwd}} = 0$, zero-FP operating point) | FP16 `state_dict` |
| `spg_det_thermosolar.pt` | SPG-Det trained on the 8-class grayscale ThermoSolar-PV dataset | FP16 `state_dict` |
| `m2ea_clutter_40frames.zip` | 40 anonymized cross-site non-PV infrared clutter frames captured by DJI M2EA (`clutter_*_rank01.jpg` denotes the extreme periodic clutter sample). All EXIF, GPS, timestamp, and device metadata have been stripped. | JPEG + `manifest.csv` |

### Loading `state_dict` Weights

```python
import torch
from ultralytics.nn.tasks import DetectionModel

# Register custom SPG-Det modules first
import models.spg_modules  # noqa: F401

ckpt = torch.load("weights/spg_det_pvhsd.pt", map_location="cpu", weights_only=False)
model = DetectionModel("configs/spg_det.yaml", nc=ckpt["nc"])
model.load_state_dict(ckpt["state_dict"], strict=True)
model.eval()
```

---

## 3. Repository Structure

```text
SPG-Det/
├── configs/
│   ├── spg_det.yaml                   # SPG-Det architecture (P4 prior + parallel gating + SPD-P2F)
│   ├── spg_det_zerofp.yaml            # SPG-Det-ZeroFP architecture
│   ├── ablation_m1_spdp2f.yaml        # Ablation +M1 (ungated SPD-P2F)
│   ├── ablation_m2_p3gate.yaml        # Ablation +M2 (shallow P3 prior gating)
│   └── ablation_variant_c_p2345.yaml  # Ablation Variant C (explicit P2-P5 four heads)
├── models/
│   ├── spg_modules.py                 # PVPriorHeadP4, gradient scaling, 3x3 buffer, soft gating, SPD-P2F
│   └── spg_trainer.py                 # Offline prior supervision, SA-NWD loss, box-level calibration
├── train/
│   ├── train_baseline.py              # YOLO26n baseline (150 epochs, close_mosaic=10)
│   ├── train_spg_det.py               # SPG-Det training & evaluation on PV-HSD-2025
│   ├── train_spg_det_zerofp.py        # SPG-Det-ZeroFP training & evaluation
│   ├── train_thermosolar.py           # 8-class ThermoSolar-PV multi-seed evaluation
│   ├── train_m1_spdp2f.py             # +M1 ablation script
│   └── run_ablations.py               # Full ablation & gradient decoupling suite
├── deploy/
│   ├── trt_benchmark.py               # Jetson Orin TensorRT FP16 latency & VDD_IN power benchmark
│   └── e2e_trt_demo.py                # End-to-end TensorRT inference with CPU 3x3 box calibration
├── utils/
│   └── metrics_logger.py              # Structured training & evaluation logger
├── requirements.txt
└── LICENSE
```

---

## 4. Installation & Dataset Preparation

### Environment

Tested with Python 3.10, PyTorch 2.x, CUDA 12.6, and TensorRT 10.7.0 (on NVIDIA Jetson Orin Nano Super, L4T R36.4.7).

```bash
conda create -n spg-det python=3.10 -y
conda activate spg-det
pip install -r requirements.txt
```

### Datasets

Third-party benchmark datasets are not redistributed in this repository. Please obtain them from their official sources and place them under `./data/`:

```text
data/
├── PV-HSD-2025/          # Single-class UAV infrared hotspot benchmark (610 independent test images)
│   ├── images/
│   ├── labels/
│   ├── masks/            # Offline PV array binary masks for training-time prior supervision
│   └── data.yaml
├── ThermoSolar-PV/       # 8-class grayscale PV anomaly dataset (Kaggle: pkdarabi/solarpanel)
│   └── data.yaml
└── m2ea_clutter_40frames/ # Unzipped from Releases v1.0.0 (cross-site non-PV clutter evaluation)
```

---

## 5. Training & Evaluation

All models are trained from official pretrained weights at $640 \times 640$ input resolution (`batch=32`, `epochs=150`, `AMP=True`, `close_mosaic=10`, `patience=0`):

```bash
# 1. Train YOLO26n baseline
python train/train_baseline.py

# 2. Train SPG-Det (balanced operating point) on PV-HSD-2025
python train/train_spg_det.py

# 3. Train SPG-Det-ZeroFP (zero-false-positive operating point)
python train/train_spg_det_zerofp.py

# 4. Run ablation & gradient decoupling controls (+M1, +M2, Variants A-D)
python train/run_ablations.py

# 5. Multi-seed evaluation (seeds 42, 0, 123) on ThermoSolar-PV
python train/train_thermosolar.py
```

---

## 6. Edge Deployment on Jetson Orin Nano Super

SPG-Det exports a static $640 \times 640$ dual-output ONNX graph (`det_out`: `1x300x6`, `pv_prior_40x40`: `1x1x40x40`) that compiles cleanly to TensorRT FP16 without custom plugins:

```bash
# Build TensorRT FP16 engine on Jetson Orin Nano Super
trtexec --onnx=spg_det.onnx --saveEngine=spg_det_fp16.engine --fp16

# Lock clocks and benchmark GPU latency + VDD_IN board power
sudo jetson_clocks
python deploy/trt_benchmark.py --engine spg_det_fp16.engine

# Run end-to-end pipeline (preprocessing + H2D/D2H + TRT FP16 + CPU 3x3 box calibration)
python deploy/e2e_trt_demo.py --engine spg_det_fp16.engine --source ./data/m2ea_clutter_40frames
```

---

## 7. Experimental Results

### 7.1 Comparison on PV-HSD-2025 & Unseen M2EA Non-PV Clutter (40 Frames)

| Model | Params (M) | Recall (%) | mAP@0.5 (%) | mAP@0.5:0.95 (%) | B-FPPI (raw / cal) | M2EA Clutter FP (`rank01`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| YOLOv8n | 3.011 | 68.72 | 70.00 | 29.52 | 0.3361 | 3 (1) |
| YOLOv10n | 2.707 | 68.04 | 69.03 | 27.74 | 0.2672 | 17 (0) |
| YOLO11n | 2.590 | 69.45 | 70.58 | 28.93 | 0.3164 | 108 (39) |
| YOLO12n | 2.568 | 69.42 | 69.96 | 28.87 | 0.2951 | 139 (37) |
| YOLO26n (Baseline) | 2.504 | 68.70 | 70.96 | 29.38 | 0.2787 / — | 131 (32) |
| SPG-Det-ZeroFP | 2.533 | 69.16 | 70.80 | 29.38 | 0.2541 / 0.2426 | **0** (**0**) |
| **SPG-Det** | **2.533** | **71.22** | **71.59** | **29.54** | 0.2197 / **0.2148** | 38 → **28** (9 → **5**) |

### 7.2 Cross-Dataset 3-Seed Evaluation on ThermoSolar-PV (8-Class Grayscale)

| Model | Checkpoint | Val mAP@0.5 | Test Precision | Test Recall | Test mAP@0.5 | Test mAP@0.5:0.95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| YOLO26n (Baseline) | `best` | 0.6796 ± 0.0087 | 0.6849 ± 0.0166 | 0.6666 ± 0.0066 | 0.6747 ± 0.0088 | 0.4980 ± 0.0088 |
| SPG-Det | `best` | **0.6991 ± 0.0183** | **0.7098 ± 0.0525** | 0.6151 ± 0.0301 | 0.6571 ± 0.0109 | 0.4939 ± 0.0053 |
| YOLO26n (Baseline) | `E150` | — | 0.7214 ± 0.0260 | 0.6290 ± 0.0195 | 0.6689 ± 0.0113 | 0.4974 ± 0.0083 |
| SPG-Det | `E150` | — | **0.7241 ± 0.0043** | 0.6230 ± 0.0183 | 0.6623 ± 0.0116 | **0.4986 ± 0.0039** |

> *Note:* While SPG-Det improves validation mAP, test precision, and E150 mAP@0.5:0.95 cross-seed stability (-53% std), the binary PV foreground prior makes detection more conservative on low-contrast "cold-state" grayscale faults (e.g., open-circuit strings), leading to lower test recall and mAP@0.5 than the baseline.

### 7.3 Jetson Orin Nano Super Hardware Benchmark (TensorRT 10.7 FP16, `640x640`, `Batch=1`)

| Model | MAXN_SUPER Latency / FPS | MAXN_SUPER Power | 15 W Latency / FPS | 15 W Power | End-to-End Latency / FPS | On-Board `rank01` FP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| YOLO26n (Baseline) | 3.96 ms / 252.0 FPS | 15.70 W | 6.05 ms / 165.2 FPS | 11.71 W | 9.92 ms / 100.8 FPS | 35 |
| SPG-Det-ZeroFP | 5.21 ms / 191.9 FPS | 15.91 W | 7.84 ms / 127.4 FPS | 11.94 W | 11.85 ms / 84.4 FPS | **0 (-100%)** |
| **SPG-Det** | **5.20 ms / 192.1 FPS** | **15.95 W** | **7.86 ms / 127.2 FPS** | **11.79 W** | **11.90 ms / 84.1 FPS** | **10 (-71.4%)** |

---

## 8. Citation

If you find this code or benchmark useful in your research, please consider citing our work:

```bibtex
@article{xia2026spgdet,
  title   = {Semantic-First Array Prior Gating for UAV Infrared Photovoltaic Hotspot Detection},
  author  = {Xia, Tian and Zhou, Lanju and Quan, Lihong},
  journal = {Acta Energiae Solaris Sinica},
  year    = {2026},
  note    = {Under review}
}
```

## 9. License

This project is released under the [MIT License](LICENSE).
