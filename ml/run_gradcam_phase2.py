"""Generate 16-sample Grad-CAM comparison strips across Baseline and Phase 2 CoordAtt."""

import os
import json
import argparse
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rice_eval_utils import (
    CLASS_DIRS,
    CLASS_LABELS,
    MODEL_SPECS,
    VAL_TRANSFORM,
    collect_test_samples,
    load_rice_model,
)
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="/home/master_core_ti/skripsi-grain/datasets/rice/test")
    parser.add_argument("--ckpt-root", type=str, default="/home/master_core_ti/skripsi-grain/GrainSet/runs/checkpoints")
    parser.add_argument("--out-dir", type=str, default="results/gradcam_phase2")
    parser.add_argument("--samples-per-class", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    use_cuda = torch.cuda.is_available()
    model_keys = ["swin_tiny", "seresnet50", "mobilenetv4_small", "mobilenetv4_small_coordatt"]

    loaded = []
    for key in model_keys:
        spec = MODEL_SPECS[key]
        ckpt = os.path.join(args.ckpt_root, spec["ckpt_rel"])
        model = load_rice_model(ckpt, spec["model_name"], device)
        cam = GradCAM(
            model=model,
            target_layers=spec["target_layer_fn"](model),
            use_cuda=use_cuda,
            reshape_transform=spec["reshape_transform"],
        )
        loaded.append((key, spec, model, cam))

    samples = collect_test_samples(args.data_dir, max_per_class=args.samples_per_class, seed=args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    # Track sample index within each class (0, 1)
    cls_counts = {}
    records = []
    grid_rows = []

    for item in samples:
        c_idx = item["class_idx"]
        s_idx = cls_counts.get(c_idx, 0)
        cls_counts[c_idx] = s_idx + 1

        bgr = cv2.imread(item["filepath"])
        bgr_224 = cv2.resize(bgr, (224, 224))
        rgb_224 = cv2.cvtColor(bgr_224, cv2.COLOR_BGR2RGB)
        rgb_float = np.float32(rgb_224) / 255.0
        tensor_img = VAL_TRANSFORM(image=bgr)["image"].unsqueeze(0).to(device)

        model_outputs = {}
        overlays = []

        for key, spec, model, cam in loaded:
            with torch.no_grad():
                probs = F.softmax(model(tensor_img), dim=1)[0]
                pred_idx = int(torch.argmax(probs).item())
                conf = float(probs[pred_idx].item()) * 100.0

            grayscale_cam = cam(input_tensor=tensor_img, target_category=[c_idx])[0, :]
            overlay_rgb = show_cam_on_image(rgb_float, grayscale_cam, use_rgb=True)

            model_outputs[key] = {
                "pred_idx": pred_idx,
                "pred_dir": CLASS_DIRS[pred_idx],
                "correct": pred_idx == c_idx,
                "confidence_pct": round(conf, 2),
            }
            overlays.append((spec["title"], pred_idx, conf, overlay_rgb))

        fig, axes = plt.subplots(1, 5, figsize=(20, 4.2), dpi=130)
        axes[0].imshow(rgb_224)
        axes[0].set_title(f"Original\nGT: {item['class_label']}", fontsize=9.5, fontweight="bold")
        axes[0].axis("off")

        for ax, (title, pred_idx, conf, ov) in zip(axes[1:], overlays):
            status = "OK" if pred_idx == c_idx else "MISS"
            color = "#15803d" if pred_idx == c_idx else "#b91c1c"
            ax.imshow(ov)
            ax.set_title(f"{title}\n{CLASS_DIRS[pred_idx]} ({conf:.1f}%) [{status}]", fontsize=9.5, color=color, fontweight="bold")
            ax.axis("off")

        fig.suptitle(f"Sample: {item['class_dir']}/{item['filename']}", fontsize=10.5, y=0.98)
        plt.tight_layout()
        strip_name = f"sample_{c_idx}_{item['class_dir'].replace('&', '_')}_{s_idx}.png"
        plt.savefig(os.path.join(args.out_dir, strip_name), bbox_inches="tight")
        plt.close(fig)

        records.append({
            "class_idx": c_idx,
            "class_dir": item["class_dir"],
            "filename": item["filename"],
            "strip_image": strip_name,
            "models": model_outputs,
        })
        if s_idx == 0:
            grid_rows.append((item, rgb_224, overlays))

    fig, axes = plt.subplots(len(grid_rows), 5, figsize=(17.5, 3.1 * len(grid_rows)), dpi=130)
    for r_idx, (item, rgb_224, overlays) in enumerate(grid_rows):
        ax0 = axes[r_idx, 0]
        ax0.imshow(rgb_224)
        ax0.set_title(f"GT: {item['class_label']}" if r_idx > 0 else f"Original\nGT: {item['class_label']}", fontsize=9, fontweight="bold")
        ax0.axis("off")
        for c_i, (title, pred_idx, conf, ov) in enumerate(overlays, start=1):
            ax = axes[r_idx, c_i]
            status = "OK" if pred_idx == item["class_idx"] else "MISS"
            color = "#15803d" if pred_idx == item["class_idx"] else "#b91c1c"
            ax.imshow(ov)
            header = f"{title}\n" if r_idx == 0 else ""
            ax.set_title(f"{header}{CLASS_DIRS[pred_idx]} ({conf:.1f}%) [{status}]", fontsize=9, color=color, fontweight="bold")
            ax.axis("off")

    fig.suptitle("Grad-CAM Comparison: Swin-Tiny vs SE-ResNet50 vs MobileNetV4-S vs +CoordAtt", fontsize=12.5, fontweight="bold", y=0.995)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "gradcam_comparison_grid.png"), bbox_inches="tight")
    plt.close(fig)

    with open(os.path.join(args.out_dir, "gradcam_metrics.json"), "w") as f:
        json.dump(records, f, indent=2)
    print(f"Saved {len(records)} Phase 2 Grad-CAM strips to {args.out_dir}")


if __name__ == "__main__":
    main()
