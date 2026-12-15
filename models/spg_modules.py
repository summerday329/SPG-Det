import sys
from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import copy
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(r"./data")
LOCAL_YOLO26_DIR = PROJECT_ROOT / "YOLO26"
if (LOCAL_YOLO26_DIR / "ultralytics").exists() and str(LOCAL_YOLO26_DIR) not in sys.path:
    sys.path.insert(0, str(LOCAL_YOLO26_DIR))

from ultralytics.nn.modules.conv import Conv, DWConv
import ultralytics.nn.modules as yolo_modules
import ultralytics.nn.tasks as yolo_tasks

class SPDP2Down(nn.Module):
    """M1: 无损 Space-to-Depth 浅层微热斑注入模块 (P2/4 -> P3/8)，100% TensorRT 友好"""

    def __init__(self, c1: int = 64, c2: int = 64):
        super().__init__()
        self.c1 = c1
        self.c2 = c2
        self.proj = Conv(c1 * 4, c2, k=1, s=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_spd = torch.cat(
            (
                x[..., 0::2, 0::2],
                x[..., 1::2, 0::2],
                x[..., 0::2, 1::2],
                x[..., 1::2, 1::2],
            ),
            dim=1,
        )
        return self.proj(x_spd)

class PVPriorBus:
    """跨层共享的轻量光伏先验总线（不序列化瞬态 Tensor，兼容 EMA deepcopy 与 ONNX）"""

    def __init__(self):
        self.logits: torch.Tensor | None = None
        self.prob: torch.Tensor | None = None

    def __getstate__(self):
        return {}

    def __setstate__(self, state):
        self.logits = None
        self.prob = None

class PVPriorGateP3(nn.Module):
    """v1 兼容模块（确保旧权重可直接加载评测）"""

    def __init__(self, c: int = 64, gate_enabled: bool = True, init_alpha: float = 0.35):
        super().__init__()
        self.c = c
        self.gate_enabled = gate_enabled
        self.dw = DWConv(c, c, k=3, s=1)
        self.pw = nn.Conv2d(c, 1, kernel_size=1, stride=1, padding=0, bias=True)
        init_logit = float(torch.logit(torch.tensor(init_alpha)))
        self.alpha_logit = nn.Parameter(torch.tensor(init_logit, dtype=torch.float32))
        self._bus = PVPriorBus()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (not self.gate_enabled) and (not self.training):
            return x
        logits = self.pw(self.dw(x))
        prob = torch.sigmoid(logits)
        self._bus.logits = logits
        self._bus.prob = prob
        if not self.gate_enabled:
            return x
        alpha = torch.sigmoid(self.alpha_logit)
        return x * (alpha + (1.0 - alpha) * prob)

class PVSoftGateRef(nn.Module):
    """v1 兼容模块"""

    def __init__(self, stride_ratio: int = 2, gate_enabled: bool = True, init_alpha: float = 0.45):
        super().__init__()
        self.stride_ratio = int(stride_ratio)
        self.gate_enabled = gate_enabled
        init_logit = float(torch.logit(torch.tensor(init_alpha)))
        self.alpha_logit = nn.Parameter(torch.tensor(init_logit, dtype=torch.float32))
        self._bus: PVPriorBus | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (not self.gate_enabled) or self._bus is None or self._bus.prob is None:
            return x
        prob = F.avg_pool2d(self._bus.prob, kernel_size=self.stride_ratio, stride=self.stride_ratio)
        alpha = torch.sigmoid(self.alpha_logit)
        return x * (alpha + (1.0 - alpha) * prob)

class PVPriorHeadP4(nn.Module):
    """
    梯度衰减解耦语义优先光伏先验头 (GDSP, 挂载于 Top-Down P4 语义层，直连 SPPF+C2PSA 全局上下文)。
    - 通过 d=1/2/4 轻量空洞深度卷积构建微型 ASPP（仅 8.4K 参数），彻底免疫浅层局部格栅误判；
    - 训练期通过 grad_scale=0.1 将回传至 P4 主干的二值分割梯度衰减 90%，
      防止细粒度多类故障特征被二值前景监督同质化 (Feature Homogenization)；
    - 推理与 ONNX/TensorRT 导出期自动恒等透传（零额外计算节点）。
    """

    def __init__(self, c: int = 128, mid: int = 32, grad_scale: float = 1.0):
        super().__init__()
        self.c = c
        self.mid = mid
        self.grad_scale = float(grad_scale)
        self.reduce = Conv(c, mid, k=1, s=1)
        self.dw1 = nn.Sequential(
            nn.Conv2d(mid, mid, kernel_size=3, stride=1, padding=1, dilation=1, groups=mid, bias=False),
            nn.BatchNorm2d(mid),
            nn.SiLU(inplace=True),
        )
        self.dw2 = nn.Sequential(
            nn.Conv2d(mid, mid, kernel_size=3, stride=1, padding=2, dilation=2, groups=mid, bias=False),
            nn.BatchNorm2d(mid),
            nn.SiLU(inplace=True),
        )
        self.dw4 = nn.Sequential(
            nn.Conv2d(mid, mid, kernel_size=3, stride=1, padding=4, dilation=4, groups=mid, bias=False),
            nn.BatchNorm2d(mid),
            nn.SiLU(inplace=True),
        )
        self.fuse = Conv(mid * 3, mid, k=1, s=1)
        self.out_conv = nn.Conv2d(mid, 1, kernel_size=1, stride=1, padding=0, bias=True)
        self._bus = PVPriorBus()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gs = getattr(self, "grad_scale", 1.0)
        x_in = (x * gs + x.detach() * (1.0 - gs)) if (self.training and gs < 0.999) else x
        z = self.reduce(x_in)
        ctx = torch.cat((self.dw1(z), self.dw2(z), self.dw4(z)), dim=1)
        logits = self.out_conv(self.fuse(ctx))
        self._bus.logits = logits
        self._bus.prob = torch.sigmoid(logits)
        return x

class PVSoftGateRefV2(nn.Module):
    """
    上限受控非级联多尺度先验软门控。
    - scale_mode: 'up4' (P4->P2), 'up2' (P4->P3/SPD-P2), 'same' (P4), 'down2' (P4->P5)
    - dilate_prior=True: 在 40x40 先验图上先做 1 步零参数 3x3 MaxPool 边界保护，
      保住光伏阵列边缘真热斑/故障召回，同时保持纯非光伏区 (M≈0) 强抑制。
    - 全部算子 (MaxPool/Resize/AvgPool/Mul/Add) 100% 兼容 TensorRT 原生融合。
    """

    def __init__(
        self,
        scale_mode: str = "same",
        gate_enabled: bool = True,
        alpha_min: float = 0.25,
        alpha_max: float = 0.55,
        init_alpha: float = 0.40,
        dilate_prior: bool = False,
    ):
        super().__init__()
        self.scale_mode = str(scale_mode)
        self.gate_enabled = bool(gate_enabled)
        self.alpha_min = float(alpha_min)
        self.alpha_max = float(alpha_max)
        self.dilate_prior = bool(dilate_prior)
        ratio = (float(init_alpha) - self.alpha_min) / max(self.alpha_max - self.alpha_min, 1e-6)
        ratio = min(max(ratio, 0.05), 0.95)
        self.alpha_logit = nn.Parameter(torch.tensor(float(torch.logit(torch.tensor(ratio))), dtype=torch.float32))
        self._bus: PVPriorBus | None = None

    def get_alpha(self) -> torch.Tensor:
        return self.alpha_min + (self.alpha_max - self.alpha_min) * torch.sigmoid(self.alpha_logit)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (not self.gate_enabled) or self._bus is None or self._bus.prob is None:
            return x
        prob = self._bus.prob
        if getattr(self, "dilate_prior", False):
            prob = F.max_pool2d(prob, kernel_size=3, stride=1, padding=1)
        if self.scale_mode == "up4":
            prob = F.interpolate(prob, scale_factor=4.0, mode="bilinear", align_corners=False)
        elif self.scale_mode == "up2":
            prob = F.interpolate(prob, scale_factor=2.0, mode="bilinear", align_corners=False)
        elif self.scale_mode == "down2":
            prob = F.avg_pool2d(prob, kernel_size=2, stride=2)
        alpha = self.get_alpha()
        return x * (alpha + (1.0 - alpha) * prob)

def bind_pv_prior_bus(model: nn.Module):
    """绑定模型中的先验生产头与全部软门控消费层"""
    prior_head = None
    refs = []
    for m in model.modules():
        if isinstance(m, (PVPriorGateP3, PVPriorHeadP4)):
            prior_head = m
        elif isinstance(m, (PVSoftGateRef, PVSoftGateRefV2)):
            refs.append(m)
    if prior_head is not None:
        for r in refs:
            r._bus = prior_head._bus
    return prior_head

def register_pv_modules():
    """动态注册自定义模块到 Ultralytics 解析命名空间，零污染官方源码"""
    for name, cls in [
        ("SPDP2Down", SPDP2Down),
        ("PVPriorGateP3", PVPriorGateP3),
        ("PVSoftGateRef", PVSoftGateRef),
        ("PVPriorHeadP4", PVPriorHeadP4),
        ("PVSoftGateRefV2", PVSoftGateRefV2),
    ]:
        setattr(yolo_tasks, name, cls)
        setattr(yolo_modules, name, cls)

def build_smart_init_ckpt(
    yaml_path: Path,
    pretrained_pt: str | Path,
    save_init_pt: Path,
    layer_index_map: dict[int, int],
    shift_detect_src_idx: int | None = None,
) -> Path:
    """
    公平预训练权重迁移。
    当目标架构新增 P2 检测头 (3头 -> 4头) 时，设置 shift_detect_src_idx=23，
    自动将原 Detect 的 P3/P4/P5 分支 (0,1,2) 精准平移至目标 Detect 的 (1,2,3)。
    """
    register_pv_modules()
    from ultralytics import YOLO

    yolo_new = YOLO(str(yaml_path))
    dst_model = yolo_new.model
    dst_sd = dst_model.state_dict()

    yolo_pre = YOLO(str(pretrained_pt))
    src_sd = yolo_pre.model.float().state_dict()

    matched = 0
    for k, v in src_sd.items():
        parts = k.split(".")
        if len(parts) >= 3 and parts[0] == "model" and parts[1].isdigit():
            src_idx = int(parts[1])
            dst_idx = layer_index_map.get(src_idx)
            if dst_idx is None:
                continue
            rem = list(parts[2:])
            if (
                shift_detect_src_idx is not None
                and src_idx == shift_detect_src_idx
                and len(rem) >= 2
                and rem[0] in ("cv2", "cv3", "one2one_cv2", "one2one_cv3")
                and rem[1].isdigit()
            ):
                rem[1] = str(int(rem[1]) + 1)
            dst_k = ".".join(["model", str(dst_idx), *rem])
            if dst_k in dst_sd and dst_sd[dst_k].shape == v.shape:
                dst_sd[dst_k] = v.to(dtype=dst_sd[dst_k].dtype)
                matched += 1

    dst_model.load_state_dict(dst_sd, strict=True)
    bind_pv_prior_bus(dst_model)
    dst_model.args = {}

    save_init_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": copy.deepcopy(dst_model).half(), "epoch": -1}, save_init_pt)
    print(f"[公平权重迁移] {Path(pretrained_pt).name} -> {yaml_path.name}: 成功迁移 {matched}/{len(dst_sd)} 个张量 -> {save_init_pt}")
    return save_init_pt

# 启动导入时自动注册，保证任何脚本只要 import models.spg_modules as pv_yolo26_modules 即可直接加载 best.pt
register_pv_modules()
