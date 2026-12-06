"""Phase 3 Audit: ONNX FP32 vs Naive Dynamic INT8 vs Calibrated Static INT8."""

import os
import time
import json
import argparse
import cv2
import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process
from sklearn.metrics import f1_score

from rice_eval_utils import VAL_TRANSFORM, collect_test_samples


class RiceCalibrationReader(CalibrationDataReader):
    """Feeds stratified Rice images for Static INT8 activation calibration."""

    def __init__(self, samples, input_name):
        self.input_name = input_name
        self.data = []
        for item in samples:
            bgr = cv2.imread(item["filepath"])
            tensor = VAL_TRANSFORM(image=bgr)["image"].unsqueeze(0).numpy().astype(np.float32)
            self.data.append({input_name: tensor})
        self.iter = iter(self.data)

    def get_next(self):
        return next(self.iter, None)


def build_static_int8(fp32_path, static_int8_path, calib_samples):
    """Preprocess FP32 ONNX and run calibrated Static INT8 quantization."""
    prep_path = fp32_path.replace(".onnx", "_prep.onnx")
    quant_pre_process(fp32_path, prep_path, skip_symbolic_shape=False)

    sess = ort.InferenceSession(prep_path, providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    reader = RiceCalibrationReader(calib_samples, input_name)

    quantize_static(
        model_input=prep_path,
        model_output=static_int8_path,
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
    )
    if os.path.exists(prep_path):
        os.remove(prep_path)


def load_ort_session(onnx_path, num_threads=4):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = num_threads
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])


def run_onnx_eval(onnx_path, samples, num_threads=4, warmup=20):
    sess = load_ort_session(onnx_path, num_threads=num_threads)
    input_name = sess.get_inputs()[0].name

    preds = []
    targets = []
    latencies_ms = []

    for i, item in enumerate(samples):
        bgr = cv2.imread(item["filepath"])
        tensor = VAL_TRANSFORM(image=bgr)["image"].unsqueeze(0).numpy().astype(np.float32)

        t0 = time.perf_counter()
        logits = sess.run(None, {input_name: tensor})[0]
        dt_ms = (time.perf_counter() - t0) * 1000.0

        if i >= warmup:
            latencies_ms.append(dt_ms)
        preds.append(int(np.argmax(logits[0])))
        targets.append(item["class_idx"])

    preds = np.array(preds)
    targets = np.array(targets)
    acc = float(np.mean(preds == targets) * 100)
    macro_f1 = float(f1_score(targets, preds, average="macro", zero_division=0) * 100)
    weighted_f1 = float(f1_score(targets, preds, average="weighted", zero_division=0) * 100)
    size_mb = os.path.getsize(onnx_path) / (1024 * 1024)

    return {
        "onnx_path": onnx_path,
        "size_mb": round(size_mb, 2),
        "accuracy_pct": round(acc, 2),
        "macro_f1_pct": round(macro_f1, 2),
        "weighted_f1_pct": round(weighted_f1, 2),
        "mean_latency_ms": round(float(np.mean(latencies_ms)), 2),
        "p95_latency_ms": round(float(np.percentile(latencies_ms, 95)), 2),
        "preds": preds,
    }


def main():
    parser = argparse.ArgumentParser(description="Phase 3 ONNX FP32 vs Dynamic INT8 vs Static INT8 audit.")
    parser.add_argument("--data-dir", type=str, default="/home/master_core_ti/skripsi-grain/datasets/rice/test")
    parser.add_argument("--calib-dir", type=str, default="/home/master_core_ti/skripsi-grain/datasets/rice/train")
    parser.add_argument("--ckpt-root", type=str, default="/home/master_core_ti/skripsi-grain/GrainSet/runs/checkpoints")
    parser.add_argument("--out-path", type=str, default="results/phase3_int8_audit.json")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    samples = collect_test_samples(args.data_dir, max_per_class=None)
    calib_samples = collect_test_samples(args.calib_dir, max_per_class=25, seed=42)  # 200 stratified calibration images
    print(f"Auditing ONNX on {len(samples)} test images (calib={len(calib_samples)}, CPU {args.threads}T)...")

    targets = [
        ("phase2_baseline_aug", "MobileNetV4-Small + DomainAug", "phase2_baseline_aug_rice_full"),
        ("phase2_coordatt", "MobileNetV4-Small + CoordAtt", "phase2_coordatt_rice_full"),
    ]

    report = {"num_samples": len(samples), "calib_samples": len(calib_samples), "cpu_threads": args.threads, "models": {}}

    for key, title, folder in targets:
        fp32_path = os.path.join(args.ckpt_root, folder, "best_model_fp32.onnx")
        dyn_int8_path = os.path.join(args.ckpt_root, folder, "best_model_int8.onnx")
        stat_int8_path = os.path.join(args.ckpt_root, folder, "best_model_int8_static.onnx")
        if not (os.path.isfile(fp32_path) and os.path.isfile(dyn_int8_path)):
            print(f"[SKIP] Missing ONNX files in {folder}")
            continue

        build_static_int8(fp32_path, stat_int8_path, calib_samples)

        fp32_res = run_onnx_eval(fp32_path, samples, num_threads=args.threads)
        dyn_res = run_onnx_eval(dyn_int8_path, samples, num_threads=args.threads)
        stat_res = run_onnx_eval(stat_int8_path, samples, num_threads=args.threads)

        fp32_preds = fp32_res.pop("preds")
        dyn_agree = float(np.mean(fp32_preds == dyn_res.pop("preds")) * 100)
        stat_agree = float(np.mean(fp32_preds == stat_res.pop("preds")) * 100)

        report["models"][key] = {
            "title": title,
            "fp32": fp32_res,
            "dynamic_int8": dyn_res,
            "static_int8": stat_res,
            "dynamic_agreement_pct": round(dyn_agree, 2),
            "static_agreement_pct": round(stat_agree, 2),
            "static_acc_delta_pct": round(stat_res["accuracy_pct"] - fp32_res["accuracy_pct"], 2),
            "static_macro_f1_delta_pct": round(stat_res["macro_f1_pct"] - fp32_res["macro_f1_pct"], 2),
        }
        print(
            f"[{title}]\n"
            f"  FP32        : Acc={fp32_res['accuracy_pct']}% | F1={fp32_res['macro_f1_pct']}% | {fp32_res['size_mb']}MB | {fp32_res['mean_latency_ms']}ms\n"
            f"  Dynamic INT8: Acc={dyn_res['accuracy_pct']}% | F1={dyn_res['macro_f1_pct']}% | {dyn_res['size_mb']}MB | Agree={dyn_agree:.2f}%\n"
            f"  Static INT8 : Acc={stat_res['accuracy_pct']}% | F1={stat_res['macro_f1_pct']}% | {stat_res['size_mb']}MB | {stat_res['mean_latency_ms']}ms | Agree={stat_agree:.2f}%"
        )

    os.makedirs(os.path.dirname(args.out_path), exist_ok=True)
    with open(args.out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Saved Phase 3 audit to: {args.out_path}")


if __name__ == "__main__":
    main()
