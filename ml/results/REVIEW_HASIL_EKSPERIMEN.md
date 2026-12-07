# Ringkasan Lengkap Hasil Eksperimen — Skripsi Edge AI Mutu Beras

Dokumen ini merangkum seluruh hasil eksperimen terverifikasi dari **Fase 1 hingga Fase 3c** untuk memudahkan penulisan ulang manual pada naskah laporan skripsi (`Bab 3 Metodologi` & `Bab 4 Hasil dan Pembahasan`).

---

## 1. Setup Eksperimen & Dataset
- **Dataset:** GrainSet Rice (8 kelas mutu beras): `0_NOR` (Normal), `1_F&S` (Fusarium/Shriveled), `2_SD` (Sprouted), `3_MY` (Moldy), `4_AP` (Attacked by Pests), `5_BN` (Broken), `6_UN` (Unripe), `7_IM` (Impurities).
- **Pembagian Data:** Train `24.767` citra | Val `3.095` citra | Test `3.100` citra (resolusi input `224×224`).
- **Pelatihan Fase 2–3c:**
  - **Augmentasi Domain-Safe:** `RandomRotate90`, `HorizontalFlip`, `VerticalFlip`, `ShiftScaleRotate (±30°)`, `RandomBrightnessContrast (±12%)`, `CoarseDropout (max 4 holes, 16×16)` — tanpa distorsi warna ekstrem (`RGBShift`) agar ciri kelas warna (`6_UN`, `3_MY`) tetap terjaga.
  - **Loss & Optimizer:** `CrossEntropyLoss` dengan `Sqrt-Inverse Class Weights` + `label_smoothing=0.05`, `AdamW (lr=5e-4, weight_decay=1e-4)`, `CosineAnnealingLR`, `batch_size=64`, `epochs=20–25`.
- **Evaluasi:**
  - **Klasifikasi & Kalibrasi:** 3.100 citra test set (Accuracy, Macro F1, Macro PR-AUC, ECE 15 bins).
  - **XAI Kuantitatif (Grad-CAM):** 400 sampel terstratifikasi (50 per kelas), 20 langkah Deletion/Insertion AUC (`Del-AUC` $\downarrow$, `Ins-AUC` $\uparrow$) & `Inside-Kernel Energy Ratio` ($\uparrow$).
  - **Audit Deployment Edge:** ONNX FP32 vs Dynamic INT8 vs **Calibrated Static INT8 (QDQ, 200 sampel kalibrasi)** pada **CPU 4-Thread**.

---

## 2. Perbandingan Baseline vs Fase 2 & Knowledge Distillation (Fase 1–3b)

| Model | Params | Test Acc | Macro F1 | PR-AUC | ECE ($\downarrow$) | Del-AUC ($\downarrow$) | Ins-AUC ($\uparrow$) | Inside-Kernel ($\uparrow$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `SE-ResNet50` *(Baseline Berat)* | 26,10M | 96,42% | 94,48% | 99,15% | 0,798% | 0,5346 | 0,7201 | 56,12% |
| `Swin-Tiny` *(Transformer)* | 27,53M | 95,16% | 92,43% | 98,18% | **0,796%** | 0,6948 | 0,7357 | 55,50% |
| `MobileNetV4-S` *(Baseline)* | 2,50M | 95,23% | 92,19% | 97,77% | 1,642% | 0,8054 | 0,8305 | 53,00% |
| `MobileNetV4-S + DomainAug` | 2,50M | 96,45% | 94,97% | 98,39% | 9,434%* | 0,6577 | 0,7431 | 56,97% |
| `MobileNetV4-S + DomainAug + CoordAtt` | 2,59M | **98,03%** | **96,82%** | 98,68% | 10,091%* | **0,4560** | 0,7990 | 57,25% |
| `MobileNetV4-S + CoordAtt + KD Swin` | 2,59M | 97,16% | 95,56% | **99,28%** | 0,819% | 0,6172 | **0,8197** | **58,32%** |

*\*Catatan ECE: Pada model tanpa KD, `label_smoothing=0.05` membuat model sengaja sedikit underconfident sehingga ECE naik (~9–11%). Knowledge Distillation dari `Swin-Tiny` memulihkan kalibrasi ECE ke `0,819%`.*

---

## 3. Ablation Modifikasi Arsitektur `MobileNetV4-Small` (Fase 3c — 7 Varian)

Untuk menentukan arsitektur paling optimal dari sisi **Akurasi, Macro F1, Faithfulness Grad-CAM, dan Keringanan Static INT8**, diuji 7 konfigurasi pada pipeline yang sama:

| Varian Arsitektur | Params | FP32 Acc | FP32 Macro F1 | PR-AUC | Del-AUC ($\downarrow$) | Ins-AUC ($\uparrow$) | Inside-Kernel ($\uparrow$) | Static INT8 Acc | Static INT8 F1 | Size INT8 | Latensi (4T) | Agree FP32 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `CoordAtt (Hardswish, Ref)` | 2,592M | 98,03% | 96,82% | 98,68% | 0,4560 | 0,7990 | 57,25% | 96,45% | 94,87% | 2,79 MB | 0,99 ms | 98,03% |
| `CBAM (Channel+Spatial)` | 2,619M | 96,81% | 95,51% | 98,15% | 0,5931 | 0,8153 | 56,34% | 92,68% | 92,10% | 2,79 MB | **0,97 ms** | 95,42% |
| `SimAM (0-Param)` | 2,503M | 98,10% | 96,88% | **99,25%** | 0,5344 | 0,8098 | 59,23% | 97,55% | 96,05% | 2,67 MB | 1,01 ms | 98,71% |
| `CoordAtt (ReLU6)` | 2,592M | **98,48%** | **97,41%** | 98,75% | 0,6006 | 0,7226 | 56,32% | **98,29%** | **96,99%** | 2,79 MB | 0,99 ms | **99,32%** |
| `MultiStage CoordAtt` | 2,594M | 98,00% | 96,92% | 98,81% | 0,5293 | 0,8080 | 58,44% | 70,10% | 80,17% | 2,81 MB | 1,06 ms | 71,19% |
| `Compact GeM (384ch + SimAM)` | **1,637M** | 97,87% | 96,47% | 99,09% | 0,4916 | 0,8076 | **65,01%** | 96,58% | 94,76% | **1,83 MB** | 1,13 ms | 97,87% |
| `Compact CoordAtt (ReLU6) + GeM` | 1,725M | 97,61% | 96,40% | 98,58% | **0,4527** | **0,8338** | 60,94% | 96,48% | 95,14% | 1,95 MB | 1,12 ms | 98,39% |

### Perbandingan Dynamic INT8 vs Static INT8 (Temuan Kritis Kuantisasi)
- `quantize_dynamic` (tanpa kalibrasi aktivasi) mengalami degradasi ekstrem pada arsitektur dengan `Hardswish + Sigmoid` maupun operasi spatial attention (`CoordAtt` anjlok ke **6,45%**, `SimAM` ke **10,00%**, `MultiStage CoordAtt` ke **17,84%**, `CBAM` ke **30,52%**).
- **Calibrated Static INT8 (QDQ, 200 sampel)** memulihkan performa secara konsisten, dan penggantian aktivasi `Hardswish` $\rightarrow$ `ReLU6` pada `CoordAtt` terbukti hampir menghilangkan selisih kuantisasi (**-0,19%**: `98,48%` $\rightarrow$ `98,29%`, Agreement **99,32%**).

---

## 4. Rekomendasi Pilihan Arsitektur untuk Laporan & Deployment

1. **Prioritas Akurasi & Stabilitas INT8 Maksimal $\rightarrow$ `MobileNetV4-S + CoordAtt (ReLU6)`**
   - `2,592M` param | `2,79 MB` Static INT8 | `0,99 ms/img` | **98,48% FP32** & **98,29% Static INT8** (Macro F1 **96,99%**).
2. **Prioritas Ukuran Terkecil & Fokus Kernel Tertinggi $\rightarrow$ `MobileNetV4-S + Compact GeM (384ch + SimAM)`**
   - Pemangkasan `conv_head` (`960→1280` ke `384`) menekan parameter **36,8%** menjadi **`1,637M`** (`1,83 MB` Static INT8), akurasi INT8 **96,58%**, dan **Inside-Kernel Grad-CAM tertinggi (65,01%)**.
3. **Prioritas Keseimbangan Ringan + Faithfulness Grad-CAM Terbaik $\rightarrow$ `MobileNetV4-S + Compact CoordAtt (ReLU6) + GeM`**
   - **`1,725M` param** (`1,95 MB` Static INT8), akurasi INT8 **96,48%** (Macro F1 **95,14%**), dan mencatat **Del-AUC (`0,4527`)** serta **Ins-AUC (`0,8338`)** terbaik di antara seluruh model.

---

## 5. Rujukan Live & File Terkait
- **Web Dokumentasi:** `https://skripsi.wedjaw.my.id/augmented` (`slides/augmented.html`)
- **MLflow Tracking UI:** `https://ml.wedjaw.my.id` (15 runs di experiment `skripsi-rice-inspection`)
- **JSON & Laporan Mentah:** `ml/results/ablation_v2/` (`full_metrics_summary.json`, `xai_quantitative_gradcam.json`, `int8_audit.json`)
