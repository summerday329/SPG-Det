import sys
from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import copy
import csv
import random
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(r"./data")
LOCAL_YOLO26_DIR = PROJECT_ROOT / "YOLO26"
if (LOCAL_YOLO26_DIR / "ultralytics").exists() and str(LOCAL_YOLO26_DIR) not in sys.path:
    sys.path.insert(0, str(LOCAL_YOLO26_DIR))

import models.spg_modules as pv_yolo26_modules  # noqa: F401
from models.spg_modules import bind_pv_prior_bus
from ultralytics.cfg import DEFAULT_CFG
from ultralytics.data.augment import Albumentations, Compose, LetterBox, RandomHSV, v8_transforms
from ultralytics.data.dataset import YOLODataset
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils.loss import BboxLoss, E2ELoss, v8DetectionLoss


def wasserstein_loss(pred, target, eps=1e-7, constant=12.8):
    r"""`Implementation of paper `Enhancing Geometric Factors into
    Model Learning and Inference for Object Detection and Instance
    Segmentation <https://arxiv.org/abs/2005.03572>`_.
    Code is modified from https://github.com/Zzh-tju/CIoU.
    Args:
        pred (Tensor): Predicted bboxes of format (x_min, y_min, x_max, y_max),
            shape (n, 4).
        target (Tensor): Corresponding gt bboxes, shape (n, 4).
        eps (float): Eps to avoid log(0).
    Return:
        Tensor: Loss tensor.
    """
    # 拆分坐标
    b1_x1, b1_y1, b1_x2, b1_y2 = pred.split(1, dim=-1)
    b2_x1, b2_y1, b2_x2, b2_y2 = target.split(1, dim=-1)

    # 计算框的宽度和高度
    w1, h1 = b1_x2 - b1_x1, b1_y2 - b1_y1 + eps
    w2, h2 = b2_x2 - b2_x1, b2_y2 - b2_y1 + eps

    # 计算框的中心坐标
    b1_x_center, b1_y_center = (b1_x1 + b1_x2) / 2, (b1_y1 + b1_y2) / 2
    b2_x_center, b2_y_center = (b2_x1 + b2_x2) / 2, (b2_y1 + b2_y2) / 2

    # 计算中心距离和宽高距离
    center_distance = (b1_x_center - b2_x_center).pow(2) + (b1_y_center - b2_y_center).pow(2) + eps
    wh_distance = ((w1 - w2).pow(2) + (h1 - h2).pow(2)) / 4

    wasserstein_2 = center_distance + wh_distance
    return torch.exp(-torch.sqrt(wasserstein_2) / constant)

from ultralytics.utils.metrics import bbox_iou
from ultralytics.utils.tal import bbox2dist
from ultralytics.utils.torch_utils import unwrap_model

class PixelSpaceNWDBboxLoss(BboxLoss):
    """v1 兼容：固定比例混合 CIoU + 像素空间 NWD"""

    def __init__(self, reg_max: int = 1, iou_ratio: float = 0.5, nwd_constant: float = 12.8):
        super().__init__(reg_max=reg_max, nwd_loss=False, iou_ratio=iou_ratio)
        self.nwd_constant = float(nwd_constant)

    def forward(
        self, pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum, fg_mask, imgsz, stride
    ) -> tuple[torch.Tensor, torch.Tensor]:
        weight = target_scores.sum(-1)[fg_mask].unsqueeze(-1)
        iou = bbox_iou(pred_bboxes[fg_mask], target_bboxes[fg_mask], xywh=False, CIoU=True)
        loss_ciou = ((1.0 - iou) * weight).sum() / target_scores_sum

        pred_px = (pred_bboxes * stride)[fg_mask]
        targ_px = (target_bboxes * stride)[fg_mask]
        nwd = wasserstein_loss(pred_px, targ_px, eps=1e-7, constant=self.nwd_constant)
        loss_nwd = ((1.0 - nwd) * weight).sum() / target_scores_sum
        loss_iou = self.iou_ratio * loss_ciou + (1.0 - self.iou_ratio) * loss_nwd
        return loss_iou, self._compute_dfl_or_l1(pred_dist, anchor_points, target_bboxes, weight, target_scores_sum, fg_mask, imgsz, stride)

    def _compute_dfl_or_l1(self, pred_dist, anchor_points, target_bboxes, weight, target_scores_sum, fg_mask, imgsz, stride):
        if self.dfl_loss:
            target_ltrb = bbox2dist(anchor_points, target_bboxes, self.dfl_loss.reg_max - 1)
            loss_dfl = self.dfl_loss(pred_dist[fg_mask].view(-1, self.dfl_loss.reg_max), target_ltrb[fg_mask]) * weight
            return loss_dfl.sum() / target_scores_sum
        target_ltrb = bbox2dist(anchor_points, target_bboxes) * stride
        target_ltrb[..., 0::2] /= imgsz[1]
        target_ltrb[..., 1::2] /= imgsz[0]
        pred_dist = pred_dist * stride
        pred_dist[..., 0::2] /= imgsz[1]
        pred_dist[..., 1::2] /= imgsz[0]
        loss_dfl = F.l1_loss(pred_dist[fg_mask], target_ltrb[fg_mask], reduction="none").mean(-1, keepdim=True) * weight
        return loss_dfl.sum() / target_scores_sum

class ScaleAdaptiveNWDBboxLoss(PixelSpaceNWDBboxLoss):
    """
    M3-v2: 尺度自适应叠加式 CIoU-NWD 回归损失。
    - 保留 100% 完整 CIoU 梯度，杜绝 v1 等权混合稀释回归梯度导致的 <=10px 召回下跌
    - 仅对微小热斑 (<=20px) 叠加平滑 2D 高斯 Wasserstein 梯度，大尺寸组串故障权重自动衰减至近 0
    """

    def __init__(self, reg_max: int = 1, nwd_gain: float = 0.30, scale_decay: float = 20.0, nwd_constant: float = 8.0):
        super().__init__(reg_max=reg_max, iou_ratio=1.0, nwd_constant=nwd_constant)
        self.nwd_gain = float(nwd_gain)
        self.scale_decay = float(scale_decay)

    def forward(
        self, pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum, fg_mask, imgsz, stride
    ) -> tuple[torch.Tensor, torch.Tensor]:
        weight = target_scores.sum(-1)[fg_mask].unsqueeze(-1)
        iou = bbox_iou(pred_bboxes[fg_mask], target_bboxes[fg_mask], xywh=False, CIoU=True)
        loss_ciou = ((1.0 - iou) * weight).sum() / target_scores_sum

        pred_px = (pred_bboxes * stride)[fg_mask]
        targ_px = (target_bboxes * stride)[fg_mask]
        tw = (targ_px[:, 2] - targ_px[:, 0]).clamp_min(1.0)
        th = (targ_px[:, 3] - targ_px[:, 1]).clamp_min(1.0)
        scale_px = torch.sqrt(tw * th).unsqueeze(-1)
        small_w = torch.exp(-scale_px / self.scale_decay)

        nwd = wasserstein_loss(pred_px, targ_px, eps=1e-7, constant=self.nwd_constant)
        loss_nwd = ((1.0 - nwd) * small_w * weight).sum() / target_scores_sum
        loss_iou = loss_ciou + self.nwd_gain * loss_nwd
        return loss_iou, self._compute_dfl_or_l1(pred_dist, anchor_points, target_bboxes, weight, target_scores_sum, fg_mask, imgsz, stride)

class PVE2ELoss(E2ELoss):
    """扩展 YOLO26 原生 E2ELoss，统一支持 v1/v2 先验蒸馏与尺度自适应 NWD"""

    def __init__(
        self,
        model: nn.Module,
        use_pv_prior: bool = True,
        pv_loss_gain: float = 1.5,
        use_nwd: bool = False,
        nwd_mode: str = "scale_adaptive",
        nwd_iou_ratio: float = 0.5,
        nwd_gain: float = 0.30,
        nwd_scale_decay: float = 20.0,
        nwd_constant: float = 8.0,
    ):
        super().__init__(model, loss_fn=v8DetectionLoss)
        self.use_pv_prior = bool(use_pv_prior)
        self.pv_loss_gain = float(pv_loss_gain)
        self.use_nwd = bool(use_nwd)
        self.prior_head = bind_pv_prior_bus(model)

        if self.use_nwd:
            device = next(model.parameters()).device
            reg_max = getattr(model.model[-1], "reg_max", 1)
            if nwd_mode == "scale_adaptive":
                self.one2many.bbox_loss = ScaleAdaptiveNWDBboxLoss(reg_max, nwd_gain, nwd_scale_decay, nwd_constant).to(device)
                self.one2one.bbox_loss = ScaleAdaptiveNWDBboxLoss(reg_max, nwd_gain, nwd_scale_decay, nwd_constant).to(device)
            else:
                self.one2many.bbox_loss = PixelSpaceNWDBboxLoss(reg_max, nwd_iou_ratio, nwd_constant).to(device)
                self.one2one.bbox_loss = PixelSpaceNWDBboxLoss(reg_max, nwd_iou_ratio, nwd_constant).to(device)

    def _compute_pv_prior_loss(self, batch: dict[str, torch.Tensor]) -> torch.Tensor | None:
        if (not self.use_pv_prior) or self.prior_head is None:
            return None
        logits = self.prior_head._bus.logits
        if logits is None or ("pv_prob" not in batch) or ("pv_valid" not in batch):
            return None

        self.prior_head._bus.logits = None
        self.prior_head._bus.prob = None

        device = logits.device
        pv_prob = batch["pv_prob"].to(device=device, dtype=torch.float32)
        pv_valid = batch["pv_valid"].to(device=device, dtype=torch.float32)
        if pv_prob.ndim == 3:
            pv_prob = pv_prob.unsqueeze(1)
        if pv_valid.ndim == 3:
            pv_valid = pv_valid.unsqueeze(1)

        # 自动匹配 P4(40x40) 或 P3(80x80) 先验头输出尺寸
        target_map = F.interpolate(pv_prob, size=logits.shape[2:], mode="area").clamp(0.0, 1.0)
        valid_map = (F.interpolate(pv_valid, size=logits.shape[2:], mode="area") > 0.5).float()

        valid_px = valid_map.sum()
        if float(valid_px.item()) < 8.0:
            return logits.sum() * 0.0

        logits_f = logits.float()
        bce_map = F.binary_cross_entropy_with_logits(logits_f, target_map, reduction="none")
        loss_bce = (bce_map * valid_map).sum() / valid_px.clamp_min(1.0)

        probs = torch.sigmoid(logits_f) * valid_map
        targs = target_map * valid_map
        inter = (probs * targs).sum(dim=(1, 2, 3))
        denom = probs.sum(dim=(1, 2, 3)) + targs.sum(dim=(1, 2, 3))
        valid_imgs = (valid_map.sum(dim=(1, 2, 3)) > 8.0).float()
        dice_per_img = 1.0 - (2.0 * inter + 1.0) / (denom + 1.0)
        loss_dice = (dice_per_img * valid_imgs).sum() / valid_imgs.sum().clamp_min(1.0)

        return 0.5 * loss_bce + 0.5 * loss_dice

    def __call__(self, preds: Any, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, Any]:
        det_loss, loss_items = super().__call__(preds, batch)
        pv_loss = self._compute_pv_prior_loss(batch)
        if pv_loss is not None:
            bs = int(batch["img"].shape[0])
            pv_term = pv_loss.to(dtype=det_loss.dtype) * (self.pv_loss_gain * bs)
            if det_loss.ndim == 0:
                det_loss = det_loss + pv_term
            else:
                det_loss = det_loss.clone()
                det_loss[0] = det_loss[0] + pv_term
        return det_loss, loss_items

class SyncGeoTransform:
    def __init__(self, op, dataset):
        self.op = op
        self.dataset = dataset

    def __call__(self, labels: dict) -> dict:
        if "pv_aux" not in labels or labels["pv_aux"] is None:
            return self.op(labels)
        if getattr(self.op, "p", 1.0) == 0.0:
            return self.op(labels)

        py_state = random.getstate()
        np_state = np.random.get_state()
        has_buf = hasattr(self.dataset, "buffer")
        buf_before = list(self.dataset.buffer) if has_buf else None

        aux_labels = copy.deepcopy(labels)
        aux_labels["img"] = labels["pv_aux"]
        aux_labels.pop("pv_aux", None)

        out_labels = self.op(labels)
        buf_after = list(self.dataset.buffer) if has_buf else None

        random.setstate(py_state)
        np.random.set_state(np_state)
        if has_buf:
            self.dataset.buffer[:] = buf_before

        self.dataset._aux_mode = True
        try:
            out_aux = self.op(aux_labels)
        finally:
            self.dataset._aux_mode = False
            if has_buf:
                self.dataset.buffer[:] = buf_after

        out_labels["pv_aux"] = out_aux["img"]
        return out_labels

class PVFormatWrapper:
    def __init__(self, fmt_op):
        self.fmt_op = fmt_op

    def __call__(self, labels: dict) -> dict:
        pv_aux = labels.pop("pv_aux", None)
        out = self.fmt_op(labels)
        h, w = out["img"].shape[1], out["img"].shape[2]
        if pv_aux is not None:
            if pv_aux.shape[0] != h or pv_aux.shape[1] != w:
                pv_aux = cv2.resize(pv_aux, (w, h), interpolation=cv2.INTER_NEAREST)
            prob_u8 = np.ascontiguousarray(pv_aux[:, :, 0])
            valid_u8 = ((pv_aux[:, :, 2] < 10) & (pv_aux[:, :, 1] > 200)).astype(np.uint8)
            out["pv_prob"] = torch.from_numpy(prob_u8)
            out["pv_valid"] = torch.from_numpy(valid_u8)
        else:
            out["pv_prob"] = torch.zeros((h, w), dtype=torch.uint8)
            out["pv_valid"] = torch.zeros((h, w), dtype=torch.uint8)
        return out

class PVYOLODataset(YOLODataset):
    def __init__(self, *args, **kwargs):
        self._aux_mode = False
        self._pv_png_bytes: list[bytes | None] = []
        self._pv_valid_flags: list[int] = []
        super().__init__(*args, **kwargs)
        self._preload_pv_masks()

    def _preload_pv_masks(self):
        qc_cache: dict[Path, dict[str, int]] = {}
        self._pv_png_bytes = []
        self._pv_valid_flags = []

        for im_file in self.im_files:
            p = Path(im_file)
            split_dir = p.parent.parent
            qc_csv = split_dir / "pv_mask_quality.csv"
            if qc_csv not in qc_cache:
                qc_map: dict[str, int] = {}
                if qc_csv.exists():
                    with open(qc_csv, "r", encoding="utf-8", errors="ignore") as f:
                        for row in csv.DictReader(f):
                            qc_map[row["filename"]] = int(row.get("seg_supervision_valid", 1))
                qc_cache[qc_csv] = qc_map

            mask_p = split_dir / "pv_masks" / f"{p.stem}.png"
            if mask_p.exists():
                self._pv_png_bytes.append(mask_p.read_bytes())
                self._pv_valid_flags.append(qc_cache[qc_csv].get(p.name, 1))
            else:
                self._pv_png_bytes.append(None)
                self._pv_valid_flags.append(0)

    def _build_pv_aux(self, i: int, target_hw: tuple[int, int]) -> np.ndarray:
        h, w = target_hw
        raw = self._pv_png_bytes[i] if i < len(self._pv_png_bytes) else None
        valid_flag = self._pv_valid_flags[i] if i < len(self._pv_valid_flags) else 0
        if raw is not None:
            prob = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            if prob is not None and (prob.shape[0] != h or prob.shape[1] != w):
                prob = cv2.resize(prob, (w, h), interpolation=cv2.INTER_NEAREST)
        else:
            prob = None
        if prob is None:
            prob = np.zeros((h, w), dtype=np.uint8)
            valid_flag = 0

        aux = np.zeros((h, w, 3), dtype=np.uint8)
        aux[:, :, 0] = prob
        if valid_flag == 1:
            aux[:, :, 1] = 255
        return aux

    def load_image(self, i: int, rect_mode: bool = True):
        im, hw0, hw = super().load_image(i, rect_mode=rect_mode)
        if self._aux_mode:
            return self._build_pv_aux(i, hw), hw0, hw
        return im, hw0, hw

    def get_image_and_label(self, index: int) -> dict:
        label = super().get_image_and_label(index)
        if not self._aux_mode:
            h, w = label["img"].shape[:2]
            label["pv_aux"] = self._build_pv_aux(index, (h, w))
        return label

    def build_transforms(self, hyp: dict | None = None) -> Compose:
        if self.augment:
            hyp.mosaic = hyp.mosaic if self.augment and not self.rect else 0.0
            hyp.mixup = hyp.mixup if self.augment and not self.rect else 0.0
            hyp.cutmix = hyp.cutmix if self.augment and not self.rect else 0.0
            base_t = v8_transforms(self, self.imgsz, hyp)
            wrapped = [op if isinstance(op, (Albumentations, RandomHSV)) else SyncGeoTransform(op, self) for op in base_t.transforms]
            transforms = Compose(wrapped)
        else:
            transforms = Compose([SyncGeoTransform(LetterBox(new_shape=(self.imgsz, self.imgsz), scaleup=False), self)])

        fmt = self.format_class(
            bbox_format="xywh",
            normalize=True,
            return_mask=self.use_segments,
            return_keypoint=self.use_keypoints,
            return_obb=self.use_obb,
            batch_idx=True,
            mask_ratio=hyp.mask_ratio,
            mask_overlap=hyp.overlap_mask,
            bgr=hyp.bgr if self.augment else 0.0,
        )
        transforms.append(PVFormatWrapper(fmt))
        return transforms

    @staticmethod
    def collate_fn(batch: list[dict]) -> dict:
        new_batch = YOLODataset.collate_fn(batch)
        for k in ("pv_prob", "pv_valid"):
            if k in new_batch and isinstance(new_batch[k], (list, tuple)):
                new_batch[k] = torch.stack(list(new_batch[k]), 0)
        return new_batch

class PVDetectionTrainer(DetectionTrainer):
    def __init__(self, cfg=DEFAULT_CFG, overrides=None, _callbacks=None, pv_cfg: dict | None = None):
        self.pv_cfg = pv_cfg or {"use_pv_prior": True, "pv_loss_gain": 1.5, "use_nwd": False}
        super().__init__(cfg=cfg, overrides=overrides, _callbacks=_callbacks)
        self.add_callback("on_train_start", self._install_pv_criterion)

    def get_model(self, cfg=None, weights=None, verbose: bool = True):
        model = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
        bind_pv_prior_bus(model)
        return model

    def _install_pv_criterion(self, trainer):
        m = unwrap_model(trainer.model)
        bind_pv_prior_bus(m)
        if getattr(trainer, "ema", None) is not None and getattr(trainer.ema, "ema", None) is not None:
            bind_pv_prior_bus(trainer.ema.ema)
        m.criterion = PVE2ELoss(
            m,
            use_pv_prior=self.pv_cfg.get("use_pv_prior", True),
            pv_loss_gain=self.pv_cfg.get("pv_loss_gain", 1.5),
            use_nwd=self.pv_cfg.get("use_nwd", False),
            nwd_mode=self.pv_cfg.get("nwd_mode", "scale_adaptive"),
            nwd_iou_ratio=self.pv_cfg.get("nwd_iou_ratio", 0.5),
            nwd_gain=self.pv_cfg.get("nwd_gain", 0.30),
            nwd_scale_decay=self.pv_cfg.get("nwd_scale_decay", 20.0),
            nwd_constant=self.pv_cfg.get("nwd_constant", 8.0),
        )
        print(f"[PVDetectionTrainer] 损失与 EMA 门控挂载成功 -> {self.pv_cfg}")

    def build_dataset(self, img_path: str, mode: str = "train", batch: int | None = None):
        if not self.pv_cfg.get("use_pv_prior", True):
            return super().build_dataset(img_path, mode=mode, batch=batch)
        gs = max(int(unwrap_model(self.model).stride.max()), 32)
        return PVYOLODataset(
            img_path=img_path,
            imgsz=self.args.imgsz,
            batch_size=batch,
            augment=mode == "train",
            hyp=self.args,
            rect=mode == "val",
            cache=self.args.cache or None,
            single_cls=self.args.single_cls or False,
            stride=int(gs),
            pad=0.0 if mode == "train" else 0.5,
            prefix=f"{mode}: ",
            task=self.args.task,
            classes=self.args.classes,
            data=self.data,
            fraction=self.args.fraction if mode == "train" else 1.0,
        )

    def preprocess_batch(self, batch: dict) -> dict:
        batch = super().preprocess_batch(batch)
        if "pv_prob" in batch and isinstance(batch["pv_prob"], torch.Tensor):
            batch["pv_prob"] = batch["pv_prob"].float() / 255.0
        if "pv_valid" in batch and isinstance(batch["pv_valid"], torch.Tensor):
            batch["pv_valid"] = batch["pv_valid"].float()
        return batch
