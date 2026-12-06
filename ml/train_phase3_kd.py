"""Knowledge Distillation: Swin-Tiny (Teacher, 27.5M) -> MobileNetV4-Small + CoordAtt (Student, 2.59M)."""

import os
import sys
import time
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from config import cfg
from datasets.reader import get_imglists
from datasets.GrainDataset import GrainDataset
from models.model import get_model
from rice_eval_utils import VAL_TRANSFORM, load_rice_model
from train_phase2_edge import (
    build_domain_safe_train_transform,
    compute_sqrt_class_weights,
    export_onnx_and_int8,
)


def main():
    parser = argparse.ArgumentParser(description="Knowledge Distillation: Swin-Tiny -> MobileNetV4-Small + CoordAtt.")
    parser.add_argument("--data-path", type=str, default="/home/master_core_ti/skripsi-grain/datasets/rice")
    parser.add_argument("--teacher-ckpt", type=str, default="runs/checkpoints/swin_tiny_rice_full/best_model.pth")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--temperature", type=float, default=4.0)
    parser.add_argument("--alpha", type=float, default=0.5, help="Weight on hard CE loss (1-alpha on KL KD loss)")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--patience", type=int, default=7)
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    run_name = "phase3_kd_swin_to_coordatt_rice_full"
    ckpt_dir = os.path.join("runs/checkpoints", run_name)
    os.makedirs(ckpt_dir, exist_ok=True)

    print(f"=== KD Training: Swin-Tiny -> MobileNetV4-Small+CoordAtt (T={args.temperature}, alpha={args.alpha}) ===")
    train_df = get_imglists(args.data_path, split="train", phase="train")
    val_df = get_imglists(args.data_path, split="val", phase="val")

    train_ds = GrainDataset(train_df, mode="train", transforms=build_domain_safe_train_transform())
    val_ds = GrainDataset(val_df, mode="val", transforms=VAL_TRANSFORM)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=True)

    teacher = load_rice_model(args.teacher_ckpt, "swin_tiny_patch4_window7_224", device)
    for p in teacher.parameters():
        p.requires_grad = False

    cfg.MODEL.NAME = "mobilenetv4_small_coordatt"
    student = get_model(cfg, num_classes=8, pretrained=True).to(device)
    num_params = sum(p.numel() for p in student.parameters()) / 1e6

    class_weights = compute_sqrt_class_weights(train_df, num_classes=8).to(device)
    ce_loss_fn = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)
    kl_loss_fn = nn.KLDivLoss(reduction="batchmean")
    optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    T = args.temperature
    best_f1 = -1.0
    no_improve = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        student.train()
        train_loss = 0.0
        for inputs, targets, _ in train_loader:
            inputs, targets = inputs.to(device, non_blocking=True), targets.to(device, non_blocking=True)
            optimizer.zero_grad()
            with torch.no_grad():
                t_logits = teacher(inputs)
            s_logits = student(inputs)

            loss_ce = ce_loss_fn(s_logits, targets)
            loss_kd = kl_loss_fn(
                F.log_softmax(s_logits / T, dim=1),
                F.softmax(t_logits / T, dim=1),
            ) * (T * T)
            loss = args.alpha * loss_ce + (1.0 - args.alpha) * loss_kd
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * inputs.size(0)
        train_loss /= len(train_ds)
        scheduler.step()

        student.eval()
        val_preds, val_targets = [], []
        with torch.no_grad():
            for inputs, targets, _ in val_loader:
                preds = student(inputs.to(device, non_blocking=True)).argmax(dim=1).cpu().numpy()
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
        print(f"Epoch {epoch:02d}/{args.epochs} | KD-Loss={train_loss:.4f} | ValAcc={val_acc:.2f}% | ValMacroF1={val_macro_f1:.2f}% | {elapsed:.1f}s")

        if val_macro_f1 > best_f1:
            best_f1 = val_macro_f1
            no_improve = 0
            torch.save({
                "epoch": epoch,
                "model_name": "mobilenetv4_small_coordatt",
                "variant": "kd_swin_to_coordatt",
                "val_acc": val_acc,
                "val_macro_f1": val_macro_f1,
                "model_state_dict": student.state_dict(),
            }, os.path.join(ckpt_dir, "best_model.pth"))
            print(f"  -> Saved new best KD checkpoint ({best_f1:.2f}%)")
        else:
            no_improve += 1
            if no_improve >= args.patience:
                print(f"Early stopping at epoch {epoch} (best Val Macro F1: {best_f1:.2f}%)")
                break

    best_ckpt = torch.load(os.path.join(ckpt_dir, "best_model.pth"), map_location="cpu", weights_only=False)
    student.load_state_dict(best_ckpt["model_state_dict"])
    fp32_mb, int8_mb = export_onnx_and_int8(student, ckpt_dir)

    meta = {
        "variant": "kd_swin_to_coordatt",
        "model_key": "mobilenetv4_small_coordatt",
        "teacher": "swin_tiny",
        "temperature": T,
        "alpha": args.alpha,
        "params_M": round(num_params, 3),
        "best_val_macro_f1": round(best_f1, 2),
        "fp32_onnx_mb": fp32_mb,
        "int8_onnx_mb": int8_mb,
        "history": history,
    }
    with open(os.path.join(ckpt_dir, "train_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"=== Done KD | Best Val Macro F1: {best_f1:.2f}% | FP32={fp32_mb}MB | INT8={int8_mb}MB ===")


if __name__ == "__main__":
    main()
