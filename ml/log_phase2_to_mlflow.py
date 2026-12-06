"""Log Phase 2 (DomainAug, CoordAtt) & Phase 3 (INT8 Audit, XAI AUC) to MLflow.

Works with either:
  - Local MLflow server / SQLite store (default: sqlite:///mlflow.db)
  - Databricks MLflow (set MLFLOW_TRACKING_URI=databricks and DATABRICKS_HOST/TOKEN)
"""

import os
import json
import argparse
import mlflow


def main():
    parser = argparse.ArgumentParser(description="Log Phase 2 & Phase 3 results to MLflow.")
    parser.add_argument("--tracking-uri", type=str, default=os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    parser.add_argument(
        "--experiment-name",
        type=str,
        default=os.environ.get("MLFLOW_EXPERIMENT_NAME", "skripsi-rice-inspection"),
    )
    parser.add_argument("--ckpt-root", type=str, default="runs/checkpoints")
    parser.add_argument("--results-dir", type=str, default="results")
    args = parser.parse_args()

    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment(args.experiment_name)
    exp = mlflow.get_experiment_by_name(args.experiment_name)
    print(f"MLflow URI: {mlflow.get_tracking_uri()} | Experiment: {exp.name} (ID: {exp.experiment_id})")

    full_metrics = json.load(open(os.path.join(args.results_dir, "phase2", "full_metrics_summary.json")))
    xai_metrics = json.load(open(os.path.join(args.results_dir, "phase2", "xai_quantitative_gradcam.json")))
    int8_audit = json.load(open(os.path.join(args.results_dir, "phase3_int8_audit.json")))

    runs_to_log = [
        {
            "run_name": "phase2_baseline_aug_rice_full",
            "folder": "phase2_baseline_aug_rice_full",
            "metrics_key": "mobilenetv4_small_aug",
            "audit_key": "phase2_baseline_aug",
            "report_file": "mobilenetv4_small_aug_full_report.txt",
        },
        {
            "run_name": "phase2_coordatt_rice_full",
            "folder": "phase2_coordatt_rice_full",
            "metrics_key": "mobilenetv4_small_coordatt",
            "audit_key": "phase2_coordatt",
            "report_file": "mobilenetv4_small_coordatt_full_report.txt",
        },
    ]

    for cfg_item in runs_to_log:
        meta_path = os.path.join(args.ckpt_root, cfg_item["folder"], "train_meta.json")
        if not os.path.exists(meta_path):
            print(f"[SKIP] Missing {meta_path}")
            continue
        meta = json.load(open(meta_path))
        cls_m = full_metrics["models"][cfg_item["metrics_key"]]
        xai_m = xai_metrics["models"][cfg_item["metrics_key"]]
        aud_m = int8_audit["models"][cfg_item["audit_key"]]

        with mlflow.start_run(run_name=cfg_item["run_name"]) as run:
            mlflow.set_tags({
                "phase": "phase2-3",
                "dataset": "GrainSet-Rice-31K",
                "edge_candidate": "true",
                "framework": "PyTorch + ONNXRuntime",
            })
            mlflow.log_params({
                "variant": meta["variant"],
                "model_key": meta["model_key"],
                "params_M": meta["params_M"],
                "augmentation": "DomainSafe (Rot90,Flip,Affine,LightBC,CoarseDropout)",
                "loss": "SqrtClassWeightedCE(label_smoothing=0.05)",
                "optimizer": "AdamW(lr=5e-4,wd=1e-4)+CosineAnnealingLR",
                "fp32_onnx_mb": aud_m["fp32"]["size_mb"],
                "static_int8_onnx_mb": aud_m["static_int8"]["size_mb"],
            })

            for row in meta["history"]:
                ep = int(row["epoch"])
                mlflow.log_metrics({
                    "train_loss": row["train_loss"],
                    "val_acc": row["val_acc"],
                    "val_macro_f1": row["val_macro_f1"],
                }, step=ep)

            mlflow.log_metrics({
                "best_val_macro_f1": meta["best_val_macro_f1"],
                "test_acc": cls_m["accuracy_pct"],
                "test_macro_f1": cls_m["macro_f1_pct"],
                "test_weighted_f1": cls_m["weighted_f1_pct"],
                "test_macro_pr_auc": cls_m["macro_pr_auc_pct"],
                "test_ece_pct": cls_m["ece_pct"],
                "xai_gradcam_del_auc": xai_m["mean_deletion_auc"],
                "xai_gradcam_ins_auc": xai_m["mean_insertion_auc"],
                "xai_inside_kernel_pct": xai_m["mean_inside_kernel_ratio_pct"],
                "int8_dynamic_acc": aud_m["dynamic_int8"]["accuracy_pct"],
                "int8_static_acc": aud_m["static_int8"]["accuracy_pct"],
                "int8_static_macro_f1": aud_m["static_int8"]["macro_f1_pct"],
                "int8_static_latency_ms": aud_m["static_int8"]["mean_latency_ms"],
                "int8_static_agreement_pct": aud_m["static_agreement_pct"],
            })

            report_path = os.path.join(args.results_dir, "phase2", cfg_item["report_file"])
            if os.path.exists(report_path):
                mlflow.log_artifact(report_path, artifact_path="reports")
            mlflow.log_artifact(os.path.join(args.results_dir, "phase3_int8_audit.json"), artifact_path="reports")
            print(f"[OK] Logged {cfg_item['run_name']} -> run_id={run.info.run_id}")


if __name__ == "__main__":
    main()
