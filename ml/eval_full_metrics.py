"""Evaluate full test-set metrics (Per-Class F1, PR-AUC, ROC-AUC, Confusion Matrix, ECE).

Usage:
    python eval_full_metrics.py --models swin_tiny seresnet50 mobilenetv4_small
"""

import os
import json
import argparse
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize

from rice_eval_utils import (
    CLASS_DIRS,
    CLASS_LABELS,
    MODEL_SPECS,
    VAL_TRANSFORM,
    collect_test_samples,
    compute_ece,
    load_rice_model,
)


class SimpleSampleDataset(Dataset):
    """Lightweight dataset wrapper around collect_test_samples output."""

    def __init__(self, samples, transform):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        bgr = cv2.imread(item["filepath"])
        tensor = self.transform(image=bgr)["image"]
        return tensor, item["class_idx"]


def evaluate_model(model_key, spec, ckpt_path, loader, device):
    """Run inference over loader and compute classification + calibration metrics."""
    print(f"\n[{spec['title']}] Loading {ckpt_path} ...")
    model = load_rice_model(ckpt_path, spec["model_name"], device)

    all_probs = []
    all_targets = []
    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device, non_blocking=True)
            logits = model(inputs)
            probs = F.softmax(logits, dim=1).cpu().numpy()
            all_probs.append(probs)
            all_targets.append(targets.numpy())

    probs = np.concatenate(all_probs, axis=0)
    targets = np.concatenate(all_targets, axis=0)
    preds = np.argmax(probs, axis=1)

    acc = float(np.mean(preds == targets) * 100)
    macro_f1 = float(f1_score(targets, preds, average="macro", zero_division=0) * 100)
    weighted_f1 = float(f1_score(targets, preds, average="weighted", zero_division=0) * 100)
    ece, reliability_bins = compute_ece(probs, targets, n_bins=15)

    # Per-class PR-AUC and ROC-AUC (One-vs-Rest)
    targets_bin = label_binarize(targets, classes=list(range(8)))
    pr_aucs = []
    roc_aucs = []
    for c in range(8):
        pr_aucs.append(float(average_precision_score(targets_bin[:, c], probs[:, c]) * 100))
        roc_aucs.append(float(roc_auc_score(targets_bin[:, c], probs[:, c]) * 100))

    report_dict = classification_report(
        targets, preds, target_names=CLASS_LABELS, digits=4, output_dict=True, zero_division=0
    )
    report_str = classification_report(
        targets, preds, target_names=CLASS_LABELS, digits=4, zero_division=0
    )
    cm = confusion_matrix(targets, preds, labels=list(range(8)))

    per_class = []
    for idx, label in enumerate(CLASS_LABELS):
        cls_stats = report_dict[label]
        per_class.append({
            "class_idx": idx,
            "class_dir": CLASS_DIRS[idx],
            "class_label": label,
            "support": int(cls_stats["support"]),
            "precision_pct": round(cls_stats["precision"] * 100, 2),
            "recall_pct": round(cls_stats["recall"] * 100, 2),
            "f1_pct": round(cls_stats["f1-score"] * 100, 2),
            "pr_auc_pct": round(pr_aucs[idx], 2),
            "roc_auc_pct": round(roc_aucs[idx], 2),
        })

    result = {
        "model_key": model_key,
        "title": spec["title"],
        "checkpoint": ckpt_path,
        "num_samples": int(len(targets)),
        "accuracy_pct": round(acc, 2),
        "macro_f1_pct": round(macro_f1, 2),
        "weighted_f1_pct": round(weighted_f1, 2),
        "macro_pr_auc_pct": round(float(np.mean(pr_aucs)), 2),
        "macro_roc_auc_pct": round(float(np.mean(roc_aucs)), 2),
        "ece_pct": round(ece, 3),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "reliability_bins": reliability_bins,
    }

    print(
        f"[{spec['title']}] Acc={acc:.2f}% | Macro-F1={macro_f1:.2f}% | "
        f"Macro-PR-AUC={np.mean(pr_aucs):.2f}% | ECE={ece:.3f}%"
    )
    return result, report_str, cm


def main():
    parser = argparse.ArgumentParser(description="Full test-set metrics, PR-AUC, and ECE evaluator.")
    parser.add_argument("--data-dir", type=str, default="/home/master_core_ti/skripsi-grain/datasets/rice/test")
    parser.add_argument("--ckpt-root", type=str, default="/home/master_core_ti/skripsi-grain/GrainSet/runs/checkpoints")
    parser.add_argument("--out-dir", type=str, default="results")
    parser.add_argument("--models", nargs="+", default=["swin_tiny", "seresnet50", "mobilenetv4_small"])
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    samples = collect_test_samples(args.data_dir, max_per_class=None)
    dataset = SimpleSampleDataset(samples, VAL_TRANSFORM)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
    print(f"Collected {len(samples)} test images across {len(CLASS_DIRS)} classes.")

    os.makedirs(args.out_dir, exist_ok=True)
    summary = {"data_dir": args.data_dir, "num_samples": len(samples), "models": {}}

    for key in args.models:
        if key not in MODEL_SPECS:
            raise ValueError(f"Unknown model key '{key}'. Available: {list(MODEL_SPECS.keys())}")
        spec = MODEL_SPECS[key]
        ckpt_path = os.path.join(args.ckpt_root, spec["ckpt_rel"])
        if not os.path.isfile(ckpt_path):
            print(f"[SKIP] Checkpoint not found: {ckpt_path}")
            continue

        result, report_str, cm = evaluate_model(key, spec, ckpt_path, loader, device)
        summary["models"][key] = result

        txt_path = os.path.join(args.out_dir, f"{key}_full_report.txt")
        with open(txt_path, "w") as f:
            f.write(f"Model         : {spec['title']} ({key})\n")
            f.write(f"Checkpoint    : {ckpt_path}\n")
            f.write(f"Accuracy      : {result['accuracy_pct']:.2f}%\n")
            f.write(f"Macro F1      : {result['macro_f1_pct']:.2f}%\n")
            f.write(f"Weighted F1   : {result['weighted_f1_pct']:.2f}%\n")
            f.write(f"Macro PR-AUC  : {result['macro_pr_auc_pct']:.2f}%\n")
            f.write(f"Macro ROC-AUC : {result['macro_roc_auc_pct']:.2f}%\n")
            f.write(f"ECE (15 bins) : {result['ece_pct']:.3f}%\n\n")
            f.write(report_str)
            f.write("\n\nConfusion Matrix (rows=GT, cols=Pred):\n")
            f.write(str(cm))
        print(f"Saved text report: {txt_path}")

    json_path = os.path.join(args.out_dir, "full_metrics_summary.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved JSON summary: {json_path}")


if __name__ == "__main__":
    main()
