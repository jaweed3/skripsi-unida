"""Migrate GrainSet Rice training runs, metrics, and test reports to Databricks MLflow."""

import os
import re
import pandas as pd
import mlflow


RUNS_META = [
    {
        "run_name": "seresnet50_rice_full_baseline",
        "model_arch": "SE-ResNet50",
        "role": "Baseline (Nature 2023)",
        "epochs": 50,
        "batch_size": 64,
        "init_lr": 1.2e-3,
        "params_m": 26.10,
        "onnx_fp32_mb": 97.67,
        "cpu_4t_ms": 404.02,
        "cpu_1t_ms": 1128.32,
        "report_path": "runs/checkpoints/seresnet50_rice_full_baseline/test_evaluation_report_test.txt",
        "edge_candidate": "false",
    },
    {
        "run_name": "swin_tiny_rice_full",
        "model_arch": "Swin-Tiny (Transformer)",
        "role": "SOTA Transformer Comparison (Nature 2026)",
        "epochs": 25,
        "batch_size": 32,
        "init_lr": 1e-4,
        "params_m": 27.53,
        "onnx_fp32_mb": 107.65,
        "cpu_4t_ms": 51.75,
        "cpu_1t_ms": 106.76,
        "report_path": "runs/logs/swin_tiny_rice_full/test_report.txt",
        "edge_candidate": "false",
    },
    {
        "run_name": "efficientnet_b0_rice_full",
        "model_arch": "EfficientNet-B0",
        "role": "Lightweight Candidate",
        "epochs": 25,
        "batch_size": 64,
        "init_lr": 5e-4,
        "params_m": 4.02,
        "onnx_fp32_mb": 15.30,
        "cpu_4t_ms": 4.66,
        "cpu_1t_ms": 11.14,
        "report_path": "runs/logs/efficientnet_b0_rice_full/test_report.txt",
        "edge_candidate": "true",
    },
    {
        "run_name": "mobilenetv4_small_rice_full",
        "model_arch": "MobileNetV4-Conv-Small",
        "role": "Primary Edge AI Candidate",
        "epochs": 25,
        "batch_size": 64,
        "init_lr": 5e-4,
        "params_m": 2.50,
        "onnx_fp32_mb": 9.52,
        "onnx_int8_mb": 2.52,
        "cpu_4t_ms": 1.69,
        "cpu_1t_ms": 3.32,
        "cpu_4t_int8_ms": 6.41,
        "cpu_1t_int8_ms": 8.37,
        "report_path": "runs/logs/mobilenetv4_small_rice_full/test_report.txt",
        "edge_candidate": "true",
    },
    {
        "run_name": "mobilenetv3_large_rice_full",
        "model_arch": "MobileNetV3-Large",
        "role": "Lightweight Candidate",
        "epochs": 25,
        "batch_size": 64,
        "init_lr": 5e-4,
        "params_m": 4.21,
        "onnx_fp32_mb": 16.06,
        "cpu_4t_ms": 3.09,
        "cpu_1t_ms": 6.74,
        "report_path": "runs/logs/mobilenetv3_large_rice_full/test_report.txt",
        "edge_candidate": "true",
    },
    {
        "run_name": "edgenext_x_small_rice_full",
        "model_arch": "EdgeNeXt-XSmall",
        "role": "Hybrid Edge Transformer",
        "epochs": 10,
        "batch_size": 64,
        "init_lr": 3e-4,
        "params_m": 2.15,
        "onnx_fp32_mb": 8.38,
        "cpu_4t_ms": 84.60,
        "cpu_1t_ms": 256.67,
        "report_path": None,
        "fallback_test": {"test_acc": 88.00, "test_macro_f1": 78.91, "test_weighted_f1": 88.57},
        "edge_candidate": "true",
    },
]


def parse_test_report(path):
    """Extract test_acc, test_macro_f1, and test_weighted_f1 from report text."""
    if not path or not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    metrics = {}
    patterns = {
        "test_acc": r"(?:Overall|Test)\s+Accuracy\s*:\s*([0-9.]+)%",
        "test_macro_f1": r"(?:Test\s+)?Macro\s+F1(?:-Score)?\s*:\s*([0-9.]+)%",
        "test_weighted_f1": r"(?:Test\s+)?Weighted\s+F1(?:-Score)?\s*:\s*([0-9.]+)%",
    }
    for key, pat in patterns.items():
        m = re.search(pat, text)
        if m:
            metrics[key] = float(m.group(1))
    return metrics


def main():
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "databricks")
    experiment_name = os.environ.get(
        "MLFLOW_EXPERIMENT_NAME",
        "/Users/wedjaw22@gmail.com/skripsi-rice-inspection",
    )

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    exp = mlflow.get_experiment_by_name(experiment_name)
    print(f"Connected to MLflow: {mlflow.get_tracking_uri()}")
    print(f"Experiment: {exp.name} (ID: {exp.experiment_id})")

    existing_runs = mlflow.search_runs(
        experiment_ids=[exp.experiment_id], output_format="list"
    )
    existing_names = {r.info.run_name for r in existing_runs}

    for meta in RUNS_META:
        run_name = meta["run_name"]
        if run_name in existing_names:
            print(f"[SKIP] Run '{run_name}' already exists in experiment.")
            continue

        metrics_csv = os.path.join("runs/logs", run_name, "metrics.csv")
        if not os.path.exists(metrics_csv):
            print(f"[WARN] Missing {metrics_csv}, skipping {run_name}.")
            continue

        df = pd.read_csv(metrics_csv)
        test_metrics = parse_test_report(meta.get("report_path"))
        if not test_metrics and "fallback_test" in meta:
            test_metrics = meta["fallback_test"]

        with mlflow.start_run(run_name=run_name) as run:
            mlflow.set_tags(
                {
                    "dataset": "GrainSet-Rice-31K",
                    "classes": "8",
                    "task": "rice-quality-classification",
                    "framework": "PyTorch",
                    "role": meta["role"],
                    "edge_candidate": meta["edge_candidate"],
                }
            )

            params = {
                "model_arch": meta["model_arch"],
                "epochs_planned": meta["epochs"],
                "batch_size": meta["batch_size"],
                "init_lr": meta["init_lr"],
                "optimizer": "adam",
                "scheduler": "step",
                "loss": "CrossEntropy",
                "input_size": "224x224",
                "params_M": meta["params_m"],
                "onnx_fp32_mb": meta["onnx_fp32_mb"],
                "cpu_4t_ms": meta["cpu_4t_ms"],
                "cpu_1t_ms": meta["cpu_1t_ms"],
            }
            if "onnx_int8_mb" in meta:
                params["onnx_int8_mb"] = meta["onnx_int8_mb"]
                params["cpu_4t_int8_mb_ms"] = meta["cpu_4t_int8_ms"]
                params["cpu_1t_int8_mb_ms"] = meta["cpu_1t_int8_ms"]
            mlflow.log_params(params)

            metric_cols = [
                "lr",
                "train_loss",
                "train_acc",
                "train_top2",
                "val_loss",
                "val_acc",
                "val_top2",
                "val_macro_f1",
                "val_weighted_f1",
                "duration_sec",
            ]
            for _, row in df.iterrows():
                step = int(row["epoch"])
                step_metrics = {
                    col: float(row[col])
                    for col in metric_cols
                    if col in df.columns and pd.notna(row[col])
                }
                mlflow.log_metrics(step_metrics, step=step)

            best_idx = df["val_macro_f1"].idxmax()
            summary_metrics = {
                "best_epoch": float(df.loc[best_idx, "epoch"]),
                "best_val_acc": float(df.loc[best_idx, "val_acc"]),
                "best_val_macro_f1": float(df.loc[best_idx, "val_macro_f1"]),
                "total_train_min": float(df["duration_sec"].sum() / 60.0),
                "onnx_fp32_mb": meta["onnx_fp32_mb"],
                "params_m": meta["params_m"],
                "cpu_4t_ms": meta["cpu_4t_ms"],
            }
            summary_metrics.update(test_metrics)
            mlflow.log_metrics(summary_metrics)

            mlflow.log_artifact(metrics_csv, artifact_path="logs")
            if meta.get("report_path") and os.path.exists(meta["report_path"]):
                mlflow.log_artifact(meta["report_path"], artifact_path="reports")
            cm_path = os.path.join("runs/logs", run_name, "confusion_matrix.npy")
            if os.path.exists(cm_path):
                mlflow.log_artifact(cm_path, artifact_path="reports")

            print(
                f"[OK] Migrated {run_name} -> run_id={run.info.run_id} "
                f"(Test Acc={test_metrics.get('test_acc', 'N/A')}%, "
                f"Macro F1={test_metrics.get('test_macro_f1', 'N/A')}%)"
            )


if __name__ == "__main__":
    main()
