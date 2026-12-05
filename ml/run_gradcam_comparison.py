import os
import sys
import json
import argparse
import random
import numpy as np
import cv2
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import albumentations as A
from albumentations import Resize, Normalize
from albumentations.pytorch import ToTensorV2

sys.path.insert(0, 'src')
from config import cfg
from models.model import get_model
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

MEANS = (0.308562, 0.251994, 0.187898)[::-1]  # BGR
STDS  = (0.240441, 0.197289, 0.149387)[::-1]  # BGR

val_transform = A.Compose([
    Resize(224, 224),
    Normalize(mean=MEANS, std=STDS),
    ToTensorV2()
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
    "4_AP (Pest-Attacked)",
    "5_BN (Broken)",
    "6_UN (Unripe)",
    "7_IM (Impurities)",
]


def swin_reshape_transform(tensor, height=7, width=7):
    result = tensor.reshape(tensor.size(0), height, width, tensor.size(2))
    result = result.transpose(2, 3).transpose(1, 2)
    return result


def load_model(ckpt_path, model_name, device):
    raw = torch.load(ckpt_path, map_location=device, weights_only=False)
    state_dict = raw['model_state_dict'] if isinstance(raw, dict) and 'model_state_dict' in raw else raw
    cfg.MODEL.NAME = model_name
    cfg.MODEL.PRETRAINED = False
    if model_name in ('seresnet50', 'mobilenetv4_small'):
        model = get_model(cfg, num_classes=8, pretrained=False)
    else:
        model = get_model(cfg, num_classes=8)
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()
    return model


def pick_samples(data_dir, samples_per_class=2, seed=42):
    rng = random.Random(seed)
    selected = []
    for cls_idx, cls_dir in enumerate(CLASS_DIRS):
        folder = os.path.join(data_dir, cls_dir)
        files = sorted([
            f for f in os.listdir(folder)
            if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))
        ])
        chosen = rng.sample(files, min(samples_per_class, len(files)))
        for s_idx, fname in enumerate(chosen):
            selected.append({
                "class_idx": cls_idx,
                "class_dir": cls_dir,
                "class_label": CLASS_LABELS[cls_idx],
                "sample_idx": s_idx,
                "filename": fname,
                "filepath": os.path.join(folder, fname),
            })
    return selected


def run_comparison(args):
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    use_cuda = torch.cuda.is_available()
    print(f"Device: {device}")

    model_specs = [
        {
            "key": "swin_tiny",
            "title": "Swin-Tiny",
            "ckpt": os.path.join(args.ckpt_root, "swin_tiny_rice_full/best_model.pth"),
            "model_name": "swin_tiny_patch4_window7_224",
            "target_layer_fn": lambda m: [m.layers[-1].blocks[-1].norm2],
            "reshape_transform": swin_reshape_transform,
        },
        {
            "key": "seresnet50",
            "title": "SE-ResNet50",
            "ckpt": os.path.join(args.ckpt_root, "seresnet50_rice_full_baseline/best_model.pth"),
            "model_name": "seresnet50",
            "target_layer_fn": lambda m: [m.layer4[-1]],
            "reshape_transform": None,
        },
        {
            "key": "mobilenetv4_small",
            "title": "MobileNetV4-Small",
            "ckpt": os.path.join(args.ckpt_root, "mobilenetv4_small_rice_full/best_model.pth"),
            "model_name": "mobilenetv4_small",
            "target_layer_fn": lambda m: [m.blocks[-1]],
            "reshape_transform": None,
        },
    ]

    loaded_models = []
    for spec in model_specs:
        print(f"Loading {spec['title']} from {spec['ckpt']}...")
        model = load_model(spec['ckpt'], spec['model_name'], device)
        cam = GradCAM(
            model=model,
            target_layers=spec['target_layer_fn'](model),
            use_cuda=use_cuda,
            reshape_transform=spec['reshape_transform'],
        )
        loaded_models.append((spec, model, cam))

    samples = pick_samples(args.data_dir, samples_per_class=args.samples_per_class, seed=args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    records = []
    grid_rows = []  # first sample of each class for 8-row summary grid

    for item in samples:
        bgr = cv2.imread(item["filepath"])
        bgr_224 = cv2.resize(bgr, (224, 224))
        rgb_224 = cv2.cvtColor(bgr_224, cv2.COLOR_BGR2RGB)
        rgb_float = np.float32(rgb_224) / 255.0

        tensor_img = val_transform(image=bgr)['image'].unsqueeze(0).to(device)

        model_outputs = {}
        overlays = []

        for spec, model, cam in loaded_models:
            with torch.no_grad():
                logits = model(tensor_img)
                probs = F.softmax(logits, dim=1)[0]
                pred_idx = int(torch.argmax(probs).item())
                conf = float(probs[pred_idx].item()) * 100.0

            grayscale_cam = cam(input_tensor=tensor_img, target_category=[item["class_idx"]])[0, :]
            overlay_rgb = show_cam_on_image(rgb_float, grayscale_cam, use_rgb=True)

            model_outputs[spec["key"]] = {
                "pred_idx": pred_idx,
                "pred_dir": CLASS_DIRS[pred_idx],
                "correct": pred_idx == item["class_idx"],
                "confidence_pct": round(conf, 2),
            }
            overlays.append((spec["title"], pred_idx, conf, overlay_rgb))

        # Save individual 1x4 comparison strip
        fig, axes = plt.subplots(1, 4, figsize=(16, 4.2), dpi=150)
        axes[0].imshow(rgb_224)
        axes[0].set_title(f"Original\nGT: {item['class_label']}", fontsize=10, fontweight='bold')
        axes[0].axis('off')

        for ax, (title, pred_idx, conf, ov) in zip(axes[1:], overlays):
            status = "OK" if pred_idx == item["class_idx"] else "MISS"
            color = "#15803d" if pred_idx == item["class_idx"] else "#b91c1c"
            ax.imshow(ov)
            ax.set_title(f"{title}\nPred: {CLASS_DIRS[pred_idx]} ({conf:.1f}%) [{status}]", fontsize=10, color=color, fontweight='bold')
            ax.axis('off')

        fig.suptitle(f"Sample: {item['class_dir']}/{item['filename']}", fontsize=11, y=0.98)
        plt.tight_layout()
        strip_name = f"sample_{item['class_idx']}_{item['class_dir'].replace('&', '_')}_{item['sample_idx']}.png"
        strip_path = os.path.join(args.out_dir, strip_name)
        plt.savefig(strip_path, bbox_inches='tight')
        plt.close(fig)

        record = {
            "class_idx": item["class_idx"],
            "class_dir": item["class_dir"],
            "filename": item["filename"],
            "strip_image": strip_name,
            "models": model_outputs,
        }
        records.append(record)

        if item["sample_idx"] == 0:
            grid_rows.append((item, rgb_224, overlays))

    # Build 8-class summary grid (8 rows x 4 cols)
    fig, axes = plt.subplots(len(grid_rows), 4, figsize=(14, 3.2 * len(grid_rows)), dpi=150)
    for r_idx, (item, rgb_224, overlays) in enumerate(grid_rows):
        ax0 = axes[r_idx, 0]
        ax0.imshow(rgb_224)
        ax0.set_title(f"GT: {item['class_label']}" if r_idx > 0 else f"Original\nGT: {item['class_label']}", fontsize=9.5, fontweight='bold')
        ax0.axis('off')

        for c_idx, (title, pred_idx, conf, ov) in enumerate(overlays, start=1):
            ax = axes[r_idx, c_idx]
            status = "OK" if pred_idx == item["class_idx"] else "MISS"
            color = "#15803d" if pred_idx == item["class_idx"] else "#b91c1c"
            ax.imshow(ov)
            header = f"{title}\n" if r_idx == 0 else ""
            ax.set_title(f"{header}Pred: {CLASS_DIRS[pred_idx]} ({conf:.1f}%) [{status}]", fontsize=9.5, color=color, fontweight='bold')
            ax.axis('off')

    fig.suptitle("Grad-CAM Comparison: Swin-Tiny vs SE-ResNet50 vs MobileNetV4-Small (Rice Test Set)", fontsize=13, fontweight='bold', y=0.995)
    plt.tight_layout()
    grid_path = os.path.join(args.out_dir, "gradcam_comparison_grid.png")
    plt.savefig(grid_path, bbox_inches='tight')
    plt.close(fig)

    metrics_path = os.path.join(args.out_dir, "gradcam_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(records, f, indent=2)

    print(f"Done! Saved {len(records)} sample strips + summary grid to {args.out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="/home/master_core_ti/skripsi-grain/datasets/rice/test")
    parser.add_argument("--ckpt-root", type=str, default="/home/master_core_ti/skripsi-grain/GrainSet/runs/checkpoints")
    parser.add_argument("--out-dir", type=str, default="/home/master_core_ti/skripsi-grain/GrainSet/results/gradcam_comparison")
    parser.add_argument("--samples-per-class", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_comparison(args)
