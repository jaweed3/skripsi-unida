"""Phase 2 Edge AI training: MobileNetV4-Small + CoordAtt/CBAM + Domain-Safe Augmentation.

Trains on the official GrainSet Rice train/val splits, saves best checkpoint by Val Macro F1,
and exports both FP32 ONNX and dynamic INT8 ONNX models.
"""

import os
import sys
import time
import json
import argparse
import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score
import albumentations as A
from albumentations.pytorch import ToTensorV2

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from config import cfg
from datasets.reader import get_imglists
from datasets.GrainDataset import GrainDataset
from models.model import get_model
from rice_eval_utils import MEANS, STDS, VAL_TRANSFORM

VARIANT_TO_MODEL = {
    "baseline_aug": "mobilenetv4_small",
    "coordatt": "mobilenetv4_small_coordatt",
    "coordatt_relu": "mobilenetv4_small_coordatt_relu",
    "cbam": "mobilenetv4_small_cbam",
    "simam": "mobilenetv4_small_simam",
    "multistage_coordatt": "mobilenetv4_small_multistage_coordatt",
    "compact_gem": "mobilenetv4_small_compact_gem",
    "compact_coordatt_relu": "mobilenetv4_small_compact_coordatt_relu",
}


def build_domain_safe_train_transform():
    """Geometric + mild lighting + small CoarseDropout without distorting rice color classes."""
    return A.Compose([
        A.Resize(224, 224),
        A.RandomRotate90(p=0.5),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.ShiftScaleRotate(
            shift_limit=0.05,
            scale_limit=0.10,
            rotate_limit=30,
            border_mode=cv2.BORDER_CONSTANT,
            value=0,
            p=0.5,
        ),
        A.RandomBrightnessContrast(brightness_limit=0.12, contrast_limit=0.12, p=0.4),
        A.CoarseDropout(max_holes=4, max_height=16, max_width=16, fill_value=0, p=0.25),
        A.Normalize(mean=MEANS, std=STDS),
        ToTensorV2(),
    ])


def compute_sqrt_class_weights(train_df, num_classes=8):
    """Compute smoothed sqrt-inverse-frequency weights normalized to mean 1.0."""
    counts = np.bincount(train_df["label"].values, minlength=num_classes).astype(np.float32)
    weights = np.sqrt(len(train_df) / np.maximum(counts, 1.0))
    weights = weights / np.mean(weights)
    return torch.tensor(weights, dtype=torch.float32)


def export_onnx_and_int8(model, ckpt_dir):
    """Export trained PyTorch model to FP32 ONNX and dynamic INT8 ONNX."""
    model_cpu = model.cpu().eval()
    fp32_path = os.path.join(ckpt_dir, "best_model_fp32.onnx")
    int8_path = os.path.join(ckpt_dir, "best_model_int8.onnx")

    dummy = torch.randn(1, 3, 224, 224)
    torch.onnx.export(
        model_cpu,
        dummy,
        fp32_path,
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
    )
    fp32_mb = os.path.getsize(fp32_path) / (1024 * 1024)
    print(f"Exported FP32 ONNX: {fp32_path} ({fp32_mb:.2f} MB)")

    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        quantize_dynamic(fp32_path, int8_path, weight_type=QuantType.QInt8)
        int8_mb = os.path.getsize(int8_path) / (1024 * 1024)
        print(f"Exported INT8 ONNX: {int8_path} ({int8_mb:.2f} MB)")
        return round(fp32_mb, 2), round(int8_mb, 2)
    except Exception as exc:
        print(f"Warning: INT8 quantization failed: {exc}")
        return round(fp32_mb, 2), None


def main():
    parser = argparse.ArgumentParser(description="Phase 2 MobileNetV4 Edge training.")
    parser.add_argument("--variant", type=str, required=True, choices=list(VARIANT_TO_MODEL.keys()))
    parser.add_argument("--data-path", type=str, default="/home/master_core_ti/skripsi-grain/datasets/rice")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--patience", type=int, default=8)
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model_key = VARIANT_TO_MODEL[args.variant]
    run_name = f"phase2_{args.variant}_rice_full"
    ckpt_dir = os.path.join("runs/checkpoints", run_name)
    os.makedirs(ckpt_dir, exist_ok=True)

    print(f"=== Phase 2 Training: {run_name} ({model_key}) on {device} ===")
    train_df = get_imglists(args.data_path, split="train", phase="train")
    val_df = get_imglists(args.data_path, split="val", phase="val")

    train_ds = GrainDataset(train_df, mode="train", transforms=build_domain_safe_train_transform())
    val_ds = GrainDataset(val_df, mode="val", transforms=VAL_TRANSFORM)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=True)

    cfg.MODEL.NAME = model_key
    model = get_model(cfg, num_classes=8, pretrained=True).to(device)
    num_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Model parameters: {num_params:.3f}M")

    class_weights = compute_sqrt_class_weights(train_df, num_classes=8).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    best_f1 = -1.0
    no_improve = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        train_loss = 0.0
        for inputs, targets, _ in train_loader:
            inputs, targets = inputs.to(device, non_blocking=True), targets.to(device, non_blocking=True)
            optimizer.zero_grad()
            logits = model(inputs)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * inputs.size(0)
        train_loss /= len(train_ds)
        scheduler.step()

        model.eval()
        val_preds, val_targets = [], []
        with torch.no_grad():
            for inputs, targets, _ in val_loader:
                inputs = inputs.to(device, non_blocking=True)
                preds = model(inputs).argmax(dim=1).cpu().numpy()
                val_preds.extend(preds)
                val_targets.extend(targets.numpy())

        val_preds = np.array(val_preds)
        val_targets = np.array(val_targets)
        val_acc = float(np.mean(val_preds == val_targets) * 100)
        val_macro_f1 = float(f1_score(val_targets, val_preds, average="macro", zero_division=0) * 100)
        elapsed = time.time() - t0

        history.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val_acc": round(val_acc, 2),
            "val_macro_f1": round(val_macro_f1, 2),
        })
        print(f"Epoch {epoch:02d}/{args.epochs} | Loss={train_loss:.4f} | ValAcc={val_acc:.2f}% | ValMacroF1={val_macro_f1:.2f}% | {elapsed:.1f}s")

        if val_macro_f1 > best_f1:
            best_f1 = val_macro_f1
            no_improve = 0
            best_path = os.path.join(ckpt_dir, "best_model.pth")
            torch.save({
                "epoch": epoch,
                "model_name": model_key,
                "variant": args.variant,
                "val_acc": val_acc,
                "val_macro_f1": val_macro_f1,
                "model_state_dict": model.state_dict(),
            }, best_path)
            print(f"  -> Saved new best checkpoint ({best_f1:.2f}%)")
        else:
            no_improve += 1
            if no_improve >= args.patience:
                print(f"Early stopping at epoch {epoch} (best Val Macro F1: {best_f1:.2f}%)")
                break

    # Load best checkpoint and export ONNX FP32 + INT8
    best_ckpt = torch.load(os.path.join(ckpt_dir, "best_model.pth"), map_location="cpu", weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    fp32_mb, int8_mb = export_onnx_and_int8(model, ckpt_dir)

    meta = {
        "variant": args.variant,
        "model_key": model_key,
        "params_M": round(num_params, 3),
        "best_val_macro_f1": round(best_f1, 2),
        "fp32_onnx_mb": fp32_mb,
        "int8_onnx_mb": int8_mb,
        "history": history,
    }
    with open(os.path.join(ckpt_dir, "train_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"=== Done {run_name} | Best Val Macro F1: {best_f1:.2f}% | FP32={fp32_mb}MB | INT8={int8_mb}MB ===")


if __name__ == "__main__":
    main()
