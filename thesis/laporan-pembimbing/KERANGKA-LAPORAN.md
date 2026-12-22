# Report Analysis: MobileNet with Attention, INT8 Quantization, and Distillation
## Thesis Progress Report
### Fatih Jawwad Al Mumtaz
### December 2026

> Kerangka + tabel hasil dari Muse (angka dari PROGRESS_AND_PLAN.md repo
> jaweed3/skripsi-unida). Bagian [TULIS SENDIRI] adalah narasi elaborasi
> yang Fatih tulis dengan kata-katanya sendiri, sesuai permintaan pembimbing.

## 1. Experiment Initialization
### 1.1 Setup
- Dataset: GrainSet, 31,000 images, 8 classes; test set 3,100 images.
- XAI quantitative audit: 400 stratified samples (Grad-CAM, LayerCAM).
- Metrics: Accuracy, Macro F1, PR-AUC, ECE, Deletion/Insertion AUC, Inside-Kernel.
- [TULIS SENDIRI: kenapa setup ini, apa yang berubah dari laporan Grad-CAM 6 Des]

### 1.2 Models compared
| Model | Params | ONNX FP32 | Test Acc | Macro F1 |
|---|---:|---:|---:|---:|
| SE-ResNet50 (baseline) | 26.10M | 97.67 MB | 96.42% | 94.48% |
| Swin-Tiny | 27.53M | 107.65 MB | 95.16% | 92.43% |
| EfficientNet-B0 | 4.02M | 15.30 MB | 95.71% | 93.00% |
| MobileNetV4-Conv-Small | 2.50M | 9.52 MB | 95.23% | 92.19% |
| MobileNetV3-Large | 4.21M | 16.06 MB | 95.03% | 92.55% |

## 2. MobileNet with Attention (following supervisor direction)
| Variant | Params | Acc | Macro F1 | PR-AUC | ECE | Del-AUC | Ins-AUC | Inside-Kernel |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MobileNetV4-S baseline | 2.50M | 95.23% | 92.19% | 97.77% | 1.642% | 0.8054 | 0.8305 | 53.00% |
| + DomainAug | 2.50M | 96.45% | 94.97% | 98.39% | 9.434% | 0.6577 | 0.7431 | 56.97% |
| + DomainAug + CoordAtt | 2.59M | 98.03% | 96.82% | 98.68% | 10.091% | 0.4560 | 0.7990 | 57.25% |
| + CoordAtt + KD Swin-Tiny | 2.59M | 97.16% | 95.56% | 99.28% | 0.819% | 0.6172 | 0.8197 | 58.32% |

- [TULIS SENDIRI: apa itu CoordAtt, kenapa dipilih, apa yang lo amati dari kenaikan bertahap ini]
- [TULIS SENDIRI: kenapa ECE naik tanpa KD (label smoothing) dan KD memulihkannya]

## 3. Attention Ablation
Semua varian: DomainAug + Sqrt Class Weights, 20 epochs, patience 7.
| Variant | Params | FP32 Acc | Macro F1 | Inside-Kernel | Static INT8 Acc | INT8 Size |
|---|---:|---:|---:|---:|---:|---:|
| CoordAtt (ref) | 2.592M | 98.03% | 96.82% | 57.25% | 96.45% | 2.79 MB |
| CBAM | 2.619M | 96.81% | 95.51% | 56.34% | 92.68% | 2.79 MB |
| SimAM | 2.503M | 98.10% | 96.88% | 59.23% | 97.55% | 2.67 MB |
| CoordAtt (ReLU6) | 2.592M | 98.48% | 97.41% | 56.32% | 98.29% | 2.79 MB |
| MultiStage CoordAtt | 2.594M | 98.00% | 96.92% | 58.44% | 70.10% | 2.81 MB |
| Compact GeM | 1.637M | 97.87% | 96.47% | 65.01% | 96.58% | 1.83 MB |
| Compact CoordAtt (ReLU6) | 1.725M | 97.61% | 96.40% | 60.94% | 96.48% | 1.95 MB |

- [TULIS SENDIRI: interpretasi lo, varian mana menang di aspek apa]

## 4. INT8 Quantization Findings
- Dynamic INT8 collapses on Conv2d + Hardswish + Sigmoid (CoordAtt): 6.45% accuracy.
- Calibrated static INT8 (QDQ, 200 calibration samples) recovers performance.
- CoordAtt-ReLU6: FP32 98.48% -> INT8 98.29% (drop 0.19 points), 2.79 MB, 0.99 ms/img CPU 4-thread x86, FP32 agreement 99.32%.
- MultiStage CoordAtt (Hardswish at two stages) drops to 70.10% INT8, confirming Hardswish sensitivity.
- [TULIS SENDIRI: penjelasan lo kenapa Hardswish bermasalah untuk INT8 dan kenapa ReLU6 memperbaikinya]

## 5. Explainability Audit
- 400 stratified samples, Grad-CAM + LayerCAM, Del/Ins-AUC, Inside-Kernel.
- Best faithfulness: Compact GeM Inside-Kernel 65.01%; Compact CoordAtt-ReLU6 Del-AUC 0.4527, Ins-AUC 0.8338.
- [TULIS SENDIRI: apa yang Grad-CAM tunjukkan, kelas terlemah Sprouted precision 87.21% recall 100%, dugaan lo kenapa]

## 6. Limitations
- [TULIS SENDIRI: belum uji kamera HP nyata (domain shift), bulir tunggal vs tumpukan, pemetaan SNI 6128:2020 masih indikatif, satu seed, latensi x86 bukan HP, XAI di FP32 bukan INT8]

## 7. Next Steps and Decision Needed
1. Final model for the Android app: CoordAtt-ReLU6 (highest INT8 accuracy) or KD variant (best calibration)? [minta arahan pembimbing]
2. Offline Android app (Flutter + ONNX Runtime) + real phone camera test.
3. Thesis Chapters 4-5, explicit SNI mapping table.
- [TULIS SENDIRI: penutup dan permohonan arahan]
