"""Quantitative XAI evaluation: Deletion AUC, Insertion AUC, and Inside-Kernel Energy Ratio.

Usage:
    python eval_xai_quantitative.py --cam-method gradcam --max-per-class 50
    python eval_xai_quantitative.py --cam-method layercam
"""

import os
import json
import argparse
import cv2
import numpy as np
import torch
import torch.nn.functional as F

from rice_eval_utils import (
    CLASS_DIRS,
    CLASS_LABELS,
    MODEL_SPECS,
    VAL_TRANSFORM,
    collect_test_samples,
    load_rice_model,
)
from pytorch_grad_cam import GradCAM, GradCAMPlusPlus, LayerCAM

CAM_CLASSES = {
    "gradcam": GradCAM,
    "gradcam++": GradCAMPlusPlus,
    "layercam": LayerCAM,
}


def compute_kernel_mask(bgr_224):
    """Create a binary foreground mask of the rice kernel using Otsu thresholding."""
    gray = cv2.cvtColor(bgr_224, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # GrainSet scanner background is dark; if >70% is white, invert just in case.
    if np.mean(mask > 0) > 0.70:
        mask = cv2.bitwise_not(mask)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return (mask > 0).astype(np.float32)


def compute_inside_kernel_ratio(heatmap, kernel_mask):
    """Return fraction of total positive CAM energy inside the rice kernel mask."""
    total_energy = float(np.sum(heatmap))
    if total_energy <= 1e-12:
        return 0.0
    inside_energy = float(np.sum(heatmap * kernel_mask))
    return inside_energy / total_energy


def compute_deletion_insertion_curves(model, tensor_img, blurred_tensor, heatmap, target_idx, n_steps=20):
    """Compute deletion and insertion probability curves and their normalized AUCs.

    Deletion starts from the original image and progressively replaces the highest-CAM
    pixels with blurred pixels. Lower AUC means sharper confidence drop (more faithful).
    Insertion starts from the blurred image and progressively reveals the highest-CAM
    pixels. Higher AUC means faster confidence recovery (more faithful).
    """
    _, _, h, w = tensor_img.shape
    num_pixels = h * w
    order = np.argsort(-heatmap.reshape(-1))  # descending CAM importance
    fractions = np.linspace(0.0, 1.0, n_steps + 1)

    del_batch = []
    ins_batch = []
    flat_orig = tensor_img.reshape(1, 3, num_pixels)
    flat_blur = blurred_tensor.reshape(1, 3, num_pixels)

    for frac in fractions:
        k = int(round(frac * num_pixels))
        top_idx = order[:k]

        del_img = flat_orig.clone()
        if k > 0:
            del_img[:, :, top_idx] = flat_blur[:, :, top_idx]
        del_batch.append(del_img.reshape(1, 3, h, w))

        ins_img = flat_blur.clone()
        if k > 0:
            ins_img[:, :, top_idx] = flat_orig[:, :, top_idx]
        ins_batch.append(ins_img.reshape(1, 3, h, w))

    with torch.no_grad():
        del_probs = F.softmax(model(torch.cat(del_batch, dim=0)), dim=1)[:, target_idx].cpu().numpy()
        ins_probs = F.softmax(model(torch.cat(ins_batch, dim=0)), dim=1)[:, target_idx].cpu().numpy()

    del_auc = float(np.trapz(del_probs, fractions))
    ins_auc = float(np.trapz(ins_probs, fractions))
    return del_probs, ins_probs, del_auc, ins_auc, fractions


def evaluate_xai_for_model(model_key, spec, ckpt_path, samples, cam_method, n_steps, target_mode, device):
    """Evaluate Deletion AUC, Insertion AUC, and Inside-Kernel Energy Ratio for one model."""
    print(f"\n[{spec['title']}] Running {cam_method} on {len(samples)} samples ...")
    model = load_rice_model(ckpt_path, spec["model_name"], device)
    cam_cls = CAM_CLASSES[cam_method]
    cam = cam_cls(
        model=model,
        target_layers=spec["target_layer_fn"](model),
        use_cuda=torch.cuda.is_available(),
        reshape_transform=spec["reshape_transform"],
    )

    del_aucs = []
    ins_aucs = []
    inside_ratios = []
    correct_flags = []
    del_curves = []
    ins_curves = []
    per_class_stats = {i: {"del_auc": [], "ins_auc": [], "inside_ratio": [], "correct": []} for i in range(8)}

    fractions = None
    for idx, item in enumerate(samples):
        bgr = cv2.imread(item["filepath"])
        bgr_224 = cv2.resize(bgr, (224, 224))
        blurred_bgr = cv2.GaussianBlur(bgr_224, (31, 31), 0)

        tensor_img = VAL_TRANSFORM(image=bgr_224)["image"].unsqueeze(0).to(device)
        blurred_tensor = VAL_TRANSFORM(image=blurred_bgr)["image"].unsqueeze(0).to(device)

        with torch.no_grad():
            logits = model(tensor_img)
            pred_idx = int(torch.argmax(logits, dim=1).item())

        gt_idx = item["class_idx"]
        cam_target = gt_idx if target_mode == "gt" else pred_idx

        heatmap = cam(input_tensor=tensor_img, target_category=[cam_target])[0, :]
        kernel_mask = compute_kernel_mask(bgr_224)
        inside_ratio = compute_inside_kernel_ratio(heatmap, kernel_mask)

        del_probs, ins_probs, del_auc, ins_auc, fractions = compute_deletion_insertion_curves(
            model, tensor_img, blurred_tensor, heatmap, target_idx=cam_target, n_steps=n_steps
        )

        is_correct = int(pred_idx == gt_idx)
        del_aucs.append(del_auc)
        ins_aucs.append(ins_auc)
        inside_ratios.append(inside_ratio)
        correct_flags.append(is_correct)
        del_curves.append(del_probs)
        ins_curves.append(ins_probs)

        per_class_stats[gt_idx]["del_auc"].append(del_auc)
        per_class_stats[gt_idx]["ins_auc"].append(ins_auc)
        per_class_stats[gt_idx]["inside_ratio"].append(inside_ratio)
        per_class_stats[gt_idx]["correct"].append(is_correct)

        if (idx + 1) % 100 == 0 or (idx + 1) == len(samples):
            print(f"  Processed {idx + 1}/{len(samples)} ...")

    per_class_summary = []
    for c in range(8):
        st = per_class_stats[c]
        if not st["del_auc"]:
            continue
        per_class_summary.append({
            "class_idx": c,
            "class_dir": CLASS_DIRS[c],
            "class_label": CLASS_LABELS[c],
            "count": len(st["del_auc"]),
            "accuracy_pct": round(float(np.mean(st["correct"]) * 100), 2),
            "deletion_auc": round(float(np.mean(st["del_auc"])), 4),
            "insertion_auc": round(float(np.mean(st["ins_auc"])), 4),
            "inside_kernel_ratio_pct": round(float(np.mean(st["inside_ratio"]) * 100), 2),
        })

    mean_del_curve = np.mean(np.stack(del_curves, axis=0), axis=0)
    mean_ins_curve = np.mean(np.stack(ins_curves, axis=0), axis=0)

    summary = {
        "model_key": model_key,
        "title": spec["title"],
        "cam_method": cam_method,
        "target_mode": target_mode,
        "num_samples": len(samples),
        "accuracy_pct": round(float(np.mean(correct_flags) * 100), 2),
        "mean_deletion_auc": round(float(np.mean(del_aucs)), 4),
        "mean_insertion_auc": round(float(np.mean(ins_aucs)), 4),
        "mean_inside_kernel_ratio_pct": round(float(np.mean(inside_ratios) * 100), 2),
        "fractions": [round(float(x), 3) for x in fractions],
        "mean_deletion_curve": [round(float(x), 4) for x in mean_del_curve],
        "mean_insertion_curve": [round(float(x), 4) for x in mean_ins_curve],
        "per_class": per_class_summary,
    }
    print(
        f"[{spec['title']}] Del-AUC={summary['mean_deletion_auc']:.4f} (lower=better) | "
        f"Ins-AUC={summary['mean_insertion_auc']:.4f} (higher=better) | "
        f"Inside-Kernel={summary['mean_inside_kernel_ratio_pct']:.2f}%"
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description="Quantitative XAI evaluation for GrainSet Rice models.")
    parser.add_argument("--data-dir", type=str, default="/home/master_core_ti/skripsi-grain/datasets/rice/test")
    parser.add_argument("--ckpt-root", type=str, default="/home/master_core_ti/skripsi-grain/GrainSet/runs/checkpoints")
    parser.add_argument("--out-dir", type=str, default="results")
    parser.add_argument("--models", nargs="+", default=["swin_tiny", "seresnet50", "mobilenetv4_small"])
    parser.add_argument("--cam-method", type=str, default="gradcam", choices=list(CAM_CLASSES.keys()))
    parser.add_argument("--target-mode", type=str, default="gt", choices=["gt", "pred"])
    parser.add_argument("--max-per-class", type=int, default=None, help="Cap per class (None = full test set)")
    parser.add_argument("--n-steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | CAM: {args.cam_method} | Target: {args.target_mode}")

    samples = collect_test_samples(args.data_dir, max_per_class=args.max_per_class, seed=args.seed)
    print(f"Selected {len(samples)} evaluation samples.")

    os.makedirs(args.out_dir, exist_ok=True)
    results = {
        "cam_method": args.cam_method,
        "target_mode": args.target_mode,
        "num_samples": len(samples),
        "models": {},
    }

    for key in args.models:
        if key not in MODEL_SPECS:
            raise ValueError(f"Unknown model key '{key}'. Available: {list(MODEL_SPECS.keys())}")
        spec = MODEL_SPECS[key]
        ckpt_path = os.path.join(args.ckpt_root, spec["ckpt_rel"])
        if not os.path.isfile(ckpt_path):
            print(f"[SKIP] Checkpoint not found: {ckpt_path}")
            continue
        results["models"][key] = evaluate_xai_for_model(
            key, spec, ckpt_path, samples, args.cam_method, args.n_steps, args.target_mode, device
        )

    out_path = os.path.join(args.out_dir, f"xai_quantitative_{args.cam_method}.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved quantitative XAI results to: {out_path}")


if __name__ == "__main__":
    main()
