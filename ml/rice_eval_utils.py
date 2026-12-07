"""Shared model loading, dataset discovery, and Grad-CAM helpers for GrainSet Rice."""

import os
import sys
import random
import numpy as np
import torch
import albumentations as A
from albumentations import Resize, Normalize
from albumentations.pytorch import ToTensorV2

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from config import cfg
from models.model import get_model

MEANS = (0.308562, 0.251994, 0.187898)[::-1]  # BGR
STDS = (0.240441, 0.197289, 0.149387)[::-1]   # BGR

VAL_TRANSFORM = A.Compose([
    Resize(224, 224),
    Normalize(mean=MEANS, std=STDS),
    ToTensorV2(),
])

CLASS_DIRS = [
    "0_NOR",
    "1_F&S",
    "2_SD",
    "3_MY",
    "4_AP",
    "5_BN",
    "6_UN",
    "7_IM",
]

CLASS_LABELS = [
    "0_NOR (Normal)",
    "1_F&S (Fusarium/Shriveled)",
    "2_SD (Sprouted)",
    "3_MY (Moldy)",
    "4_AP (Attacked by Pests)",
    "5_BN (Broken)",
    "6_UN (Unripe)",
    "7_IM (Impurities)",
]


def swin_reshape_transform(tensor, height=7, width=7):
    """Reshape Swin-Tiny final token sequence (B, H*W, C) to (B, C, H, W)."""
    result = tensor.reshape(tensor.size(0), height, width, tensor.size(2))
    return result.transpose(2, 3).transpose(1, 2)


MODEL_SPECS = {
    "swin_tiny": {
        "title": "Swin-Tiny",
        "ckpt_rel": "swin_tiny_rice_full/best_model.pth",
        "model_name": "swin_tiny_patch4_window7_224",
        "target_layer_fn": lambda m: [m.layers[-1].blocks[-1].norm2],
        "reshape_transform": swin_reshape_transform,
    },
    "seresnet50": {
        "title": "SE-ResNet50",
        "ckpt_rel": "seresnet50_rice_full_baseline/best_model.pth",
        "model_name": "seresnet50",
        "target_layer_fn": lambda m: [m.layer4[-1]],
        "reshape_transform": None,
    },
    "mobilenetv4_small": {
        "title": "MobileNetV4-Small",
        "ckpt_rel": "mobilenetv4_small_rice_full/best_model.pth",
        "model_name": "mobilenetv4_small",
        "target_layer_fn": lambda m: [m.blocks[-1]],
        "reshape_transform": None,
    },
    "mobilenetv4_small_aug": {
        "title": "MobileNetV4-Small + DomainAug",
        "ckpt_rel": "phase2_baseline_aug_rice_full/best_model.pth",
        "model_name": "mobilenetv4_small",
        "target_layer_fn": lambda m: [m.blocks[-1]],
        "reshape_transform": None,
    },
    "mobilenetv4_small_coordatt": {
        "title": "MobileNetV4-Small + CoordAtt",
        "ckpt_rel": "phase2_coordatt_rice_full/best_model.pth",
        "model_name": "mobilenetv4_small_coordatt",
        "target_layer_fn": lambda m: [m.attn],
        "reshape_transform": None,
    },
    "mobilenetv4_small_coordatt_kd": {
        "title": "MobileNetV4-S + CoordAtt (KD Swin)",
        "ckpt_rel": "phase3_kd_swin_to_coordatt_rice_full/best_model.pth",
        "model_name": "mobilenetv4_small_coordatt",
        "target_layer_fn": lambda m: [m.attn],
        "reshape_transform": None,
    },
    "mobilenetv4_small_cbam": {
        "title": "MobileNetV4-Small + CBAM",
        "ckpt_rel": "phase2_cbam_rice_full/best_model.pth",
        "model_name": "mobilenetv4_small_cbam",
        "target_layer_fn": lambda m: [m.attn],
        "reshape_transform": None,
    },
    "mobilenetv4_small_simam": {
        "title": "MobileNetV4-Small + SimAM",
        "ckpt_rel": "phase2_simam_rice_full/best_model.pth",
        "model_name": "mobilenetv4_small_simam",
        "target_layer_fn": lambda m: [m.attn],
        "reshape_transform": None,
    },
    "mobilenetv4_small_coordatt_relu": {
        "title": "MobileNetV4-Small + CoordAtt (ReLU6)",
        "ckpt_rel": "phase2_coordatt_relu_rice_full/best_model.pth",
        "model_name": "mobilenetv4_small_coordatt_relu",
        "target_layer_fn": lambda m: [m.attn],
        "reshape_transform": None,
    },
    "mobilenetv4_small_multistage_coordatt": {
        "title": "MobileNetV4-Small + MultiStage CoordAtt",
        "ckpt_rel": "phase2_multistage_coordatt_rice_full/best_model.pth",
        "model_name": "mobilenetv4_small_multistage_coordatt",
        "target_layer_fn": lambda m: [m.attn],
        "reshape_transform": None,
    },
    "mobilenetv4_small_compact_gem": {
        "title": "MobileNetV4-Small + Compact GeM",
        "ckpt_rel": "phase2_compact_gem_rice_full/best_model.pth",
        "model_name": "mobilenetv4_small_compact_gem",
        "target_layer_fn": lambda m: [m.attn],
        "reshape_transform": None,
    },
    "mobilenetv4_small_compact_coordatt_relu": {
        "title": "MobileNetV4-Small + Compact CoordAtt (ReLU6)",
        "ckpt_rel": "phase2_compact_coordatt_relu_rice_full/best_model.pth",
        "model_name": "mobilenetv4_small_compact_coordatt_relu",
        "target_layer_fn": lambda m: [m.attn],
        "reshape_transform": None,
    },
    "efficientnet_b0": {
        "title": "EfficientNet-B0",
        "ckpt_rel": "efficientnet_b0_rice_full/best_model.pth",
        "model_name": "efficientnet_b0",
        "target_layer_fn": lambda m: [m.conv_head],
        "reshape_transform": None,
    },
    "mobilenetv3_large": {
        "title": "MobileNetV3-Large",
        "ckpt_rel": "mobilenetv3_large_rice_full/best_model.pth",
        "model_name": "mobilenetv3_large",
        "target_layer_fn": lambda m: [m.blocks[-1]],
        "reshape_transform": None,
    },
}


def load_rice_model(ckpt_path, model_name, device):
    """Load a trained GrainSet 8-class checkpoint onto device in eval mode."""
    raw = torch.load(ckpt_path, map_location=device, weights_only=False)
    if isinstance(raw, dict) and "model_state_dict" in raw:
        state_dict = raw["model_state_dict"]
    elif hasattr(raw, "module"):
        model = raw.module.to(device)
        model.eval()
        return model
    else:
        state_dict = raw

    cfg.MODEL.NAME = model_name
    cfg.MODEL.PRETRAINED = False
    if model_name in (
        "seresnet50",
        "mobilenetv4_small",
        "mobilenetv4_small_coordatt",
        "mobilenetv4_small_cbam",
        "mobilenetv3_large",
        "efficientnet_b0",
        "edgenext_x_small",
    ):
        model = get_model(cfg, num_classes=8, pretrained=False)
    else:
        model = get_model(cfg, num_classes=8)
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()
    return model


def collect_test_samples(data_dir, max_per_class=None, seed=42):
    """Collect image paths and class indices from <data_dir>/<CLASS_DIR> folders.

    If max_per_class is None, returns all images sorted deterministically.
    Otherwise performs stratified random sampling up to max_per_class per class.
    """
    rng = random.Random(seed)
    samples = []
    for cls_idx, cls_dir in enumerate(CLASS_DIRS):
        folder = os.path.join(data_dir, cls_dir)
        if not os.path.isdir(folder):
            raise FileNotFoundError(f"Expected class folder not found: {folder}")
        files = sorted(
            f for f in os.listdir(folder)
            if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))
        )
        if max_per_class is not None and len(files) > max_per_class:
            files = rng.sample(files, max_per_class)
        for fname in files:
            samples.append({
                "class_idx": cls_idx,
                "class_dir": cls_dir,
                "class_label": CLASS_LABELS[cls_idx],
                "filename": fname,
                "filepath": os.path.join(folder, fname),
            })
    return samples


def compute_ece(probs, targets, n_bins=15):
    """Compute Expected Calibration Error (ECE) and per-bin reliability stats."""
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == targets).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_info = []
    n = len(targets)

    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        in_bin = (confidences > lo) & (confidences <= hi) if i > 0 else (confidences >= lo) & (confidences <= hi)
        count = int(np.sum(in_bin))
        if count == 0:
            bins_info.append({"bin": f"{lo:.2f}-{hi:.2f}", "count": 0, "avg_conf": None, "avg_acc": None})
            continue
        avg_conf = float(np.mean(confidences[in_bin]))
        avg_acc = float(np.mean(accuracies[in_bin]))
        ece += (count / n) * abs(avg_acc - avg_conf)
        bins_info.append({
            "bin": f"{lo:.2f}-{hi:.2f}",
            "count": count,
            "avg_conf": round(avg_conf * 100, 2),
            "avg_acc": round(avg_acc * 100, 2),
        })
    return float(ece * 100), bins_info
