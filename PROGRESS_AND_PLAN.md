# Progress & Plan Tracker — Skripsi Edge AI Mutu Beras

Dokumen ini adalah **single source of truth** untuk status riset, eksperimen ML, infrastruktur, dokumentasi web, dan *next steps* agar agent atau sesi kerja berikutnya langsung paham konteks tanpa mengulang dari nol.

---

## 1. Status Terkini (Ringkasan Cepat)

| Fase | Ruang Lingkup | Status | Output Utama |
| :--- | :--- | :---: | :--- |
| **Fase 1** | Evaluasi Test Set Penuh (3.100 citra) + XAI Kuantitatif (400 sampel, Grad-CAM & LayerCAM) | **DONE** | `ml/results/full_metrics_summary.json`, `xai_quantitative_*.json` |
| **Fase 2** | Domain-Safe Augmentation + Sqrt Class Weights + `CoordAtt` (+0,09M param) | **DONE** | Acc **98,03%**, Macro F1 **96,82%**, Del-AUC **0,4560** |
| **Fase 3** | Audit ONNX FP32 vs Dynamic INT8 vs Calibrated Static INT8 (CPU 4T) | **DONE** | Static INT8: **96,45%** Acc, **2,79 MB**, **0,99 ms/img** |
| **Fase 3b** | Knowledge Distillation (`Swin-Tiny` $\rightarrow$ `MobileNetV4-S + CoordAtt`) | **DONE** | Acc **97,16%**, PR-AUC **99,28%**, ECE **0,819%**, Inside-Kernel **58,32%** |
| **Fase 3c** | Ablation Arsitektur `MobileNetV4-S` (`CBAM`, `SimAM`, `CoordAtt-ReLU6`, `MultiStage`, `Compact-GeM`, `Compact-CoordAtt-ReLU6`) | **DONE** | `ml/results/ablation_v2/` (`CoordAtt-ReLU6` **98,48%** FP32 / **98,29%** INT8; `Compact` **1,64–1,73M**) |
| **Fase 4** | Dokumentasi Web (`skripsi.wedjaw.my.id`) + MLflow Live (`ml.wedjaw.my.id`) + GitHub Sync | **DONE** | Semua halaman live + 9 run di MLflow |
| **Fase 5** | Aplikasi Android Offline (`mobile/`) + Uji Kamera HP Nyata + Penulisan Naskah `thesis/` | **PENDING** | Lihat Backlog di Bagian 4 |

---

## 2. Hasil Eksperimen Terverifikasi

### A. Klasifikasi & XAI Kuantitatif (3.100 Test Set; XAI 400 Sampel Terstratifikasi)
| Model | Params | Acc | Macro F1 | PR-AUC | ECE ($\downarrow$) | Del-AUC ($\downarrow$) | Ins-AUC ($\uparrow$) | Inside-Kernel ($\uparrow$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `SE-ResNet50` (Baseline) | 26,10M | 96,42% | 94,48% | 99,15% | 0,798% | 0,5346 | 0,7201 | 56,12% |
| `Swin-Tiny` (Transformer) | 27,53M | 95,16% | 92,43% | 98,18% | 0,796% | 0,6948 | 0,7357 | 55,50% |
| `MobileNetV4-S` (Baseline) | 2,50M | 95,23% | 92,19% | 97,77% | 1,642% | 0,8054 | 0,8305 | 53,00% |
| `MobileNetV4-S + DomainAug` | 2,50M | 96,45% | 94,97% | 98,39% | 9,434%* | 0,6577 | 0,7431 | 56,97% |
| `MobileNetV4-S + DomainAug + CoordAtt` | **2,59M** | **98,03%** | **96,82%** | 98,68% | 10,091%* | **0,4560** | 0,7990 | 57,25% |
| `MobileNetV4-S + CoordAtt + KD Swin` | **2,59M** | 97,16% | 95,56% | **99,28%** | **0,819%** | 0,6172 | **0,8197** | **58,32%** |

*\*ECE naik pada varian tanpa KD karena `label_smoothing=0.05` membuat model sengaja underconfident. KD dari `Swin-Tiny` memulihkan kalibrasi ke `0.819%`.*

### B. Audit Kuantisasi ONNX (CPU 4-Thread, 3.100 Test Set)
- **Temuan kritis:** `quantize_dynamic` gagal pada `Conv2d + Hardswish + Sigmoid` (`CoordAtt` anjlok ke **6,45%**).
- **Solusi:** **Calibrated Static INT8 (QDQ, 200 sampel kalibrasi)** memulihkan performa:
  - `DomainAug + CoordAtt (Static INT8)`: **96,45%** Acc | Macro F1 **94,87%** | **2,79 MB** | **0,99 ms** | FP32 Agreement **98,03%**.
  - `CoordAtt + KD Swin (Static INT8)`: **95,58%** Acc | Macro F1 **93,57%** | **2,79 MB** | **0,99 ms** | FP32 Agreement **98,06%**.

### C. Ablation Modifikasi Arsitektur `MobileNetV4-Small` (3.100 Test Set; Grad-CAM 400 Sampel; Static INT8 CPU 4T)
Semua varian dilatih dengan `DomainAug + Sqrt Class Weights` (`--epochs 20 --patience 7`). Hasil lengkap di `ml/results/ablation_v2/`:

| Varian | Params | FP32 Acc | Macro F1 | PR-AUC | Del-AUC ($\downarrow$) | Ins-AUC ($\uparrow$) | Inside-Kernel ($\uparrow$) | Static INT8 Acc | Static INT8 F1 | Size INT8 | Latensi INT8 | Agree |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `CoordAtt` *(Ref)* | 2,592M | 98,03% | 96,82% | 98,68% | 0,4560 | 0,7990 | 57,25% | 96,45% | 94,87% | 2,79 MB | 0,99 ms | 98,03% |
| `CBAM` | 2,619M | 96,81% | 95,51% | 98,15% | 0,5931 | 0,8153 | 56,34% | 92,68% | 92,10% | 2,79 MB | **0,97 ms** | 95,42% |
| `SimAM` | 2,503M | 98,10% | 96,88% | **99,25%** | 0,5344 | 0,8098 | 59,23% | 97,55% | 96,05% | 2,67 MB | 1,01 ms | 98,71% |
| `CoordAtt (ReLU6)` | 2,592M | **98,48%** | **97,41%** | 98,75% | 0,6006 | 0,7226 | 56,32% | **98,29%** | **96,99%** | 2,79 MB | 0,99 ms | **99,32%** |
| `MultiStage CoordAtt` | 2,594M | 98,00% | 96,92% | 98,81% | 0,5293 | 0,8080 | 58,44% | 70,10% | 80,17% | 2,81 MB | 1,06 ms | 71,19% |
| `Compact GeM` | **1,637M** | 97,87% | 96,47% | 99,09% | 0,4916 | 0,8076 | **65,01%** | 96,58% | 94,76% | **1,83 MB** | 1,13 ms | 97,87% |
| `Compact CoordAtt (ReLU6)` | 1,725M | 97,61% | 96,40% | 98,58% | **0,4527** | **0,8338** | 60,94% | 96,48% | 95,14% | 1,95 MB | 1,12 ms | 98,39% |

**Temuan Kunci Ablation:**
- **Juara Akurasi & Static INT8:** `CoordAtt (ReLU6)` memangkas drop kuantisasi Static INT8 dari `-1,58%` (`Hardswish`) menjadi hanya `-0,19%` (**98,48% FP32 $\rightarrow$ 98,29% Static INT8**, Macro F1 **96,99%**).
- **Juara Ringan & Grad-CAM Faithfulness:** `Compact GeM` (`1,637M` param, **1,83 MB** INT8) mencetak **Inside-Kernel 65,01%**, sementara kombo `Compact CoordAtt (ReLU6)` (`1,725M` param, **1,95 MB** INT8) mencetak **Del-AUC 0,4527** dan **Ins-AUC 0,8338** terbaik keseluruhan.
- **Akumulasi Error `Hardswish`:** `MultiStage CoordAtt` (`14×14` + `7×7` dengan `Hardswish`) anjlok ke **70,10%** di Static INT8, mengonfirmasi sensitivitas `Hardswish` terhadap kuantisasi INT8.

---

## 3. Infrastruktur & Peta Lokasi File

- **Web Dokumentasi (`slides/` -> Cloudflare Workers `skripsi`):**
  - Home: `https://skripsi.wedjaw.my.id/` (`slides/index.html`)
  - Presentasi: `https://skripsi.wedjaw.my.id/slides` (`slides/slides.html`)
  - Arsitektur Netron-style SVG: `https://skripsi.wedjaw.my.id/models` (`slides/models.html`)
  - Benchmark & Kurva: `https://skripsi.wedjaw.my.id/experiments` (`slides/experiments.html`)
  - Laporan AUC & Faithfulness: `https://skripsi.wedjaw.my.id/auc-report` (`slides/auc-report.html`)
  - DomainAug, CoordAtt, INT8 & KD: `https://skripsi.wedjaw.my.id/augmented` (`slides/augmented.html`)
  - Visualisasi Grad-CAM 4-Model: `https://skripsi.wedjaw.my.id/gradcam` (`slides/gradcam.html`)
  - Deploy command (dari Mac): `cd /Users/wedjaw/skripsi/skripsi-unida/slides && npx wrangler deploy`
- **MLflow Live Tracking (`https://ml.wedjaw.my.id`):**
  - Berjalan di `pc-putih` WSL2 (`/home/master_core_ti/skripsi-grain/GrainSet/mlflow.db`) via `systemd --user` (`mlflow-ui.service` + `cloudflared-mlflow.service`).
  - WSL2 dijaga tetap aktif oleh Windows Scheduled Task `KeepWSLAlive` (`wsl.exe -e sleep infinity`) agar tidak *idle-suspend* (Error 1033).
- **Skrip ML Aktif (`ml/` dan `/home/master_core_ti/skripsi-grain/GrainSet/`):**
  - `rice_eval_utils.py`, `eval_full_metrics.py`, `eval_xai_quantitative.py`, `eval_phase3_int8.py`
  - `src/models/attention_edge.py` (`CoordAtt`, `CBAM`, `MobileNetV4EdgeAttention`)
  - `train_phase2_edge.py`, `train_phase3_kd.py`, `run_gradcam_phase2.py`, `log_phase2_to_mlflow.py`

---

## 4. Backlog & Next Steps (Untuk Agent / Sesi Berikutnya)

### Prioritas Utama
1. **Integrasi Aplikasi Mobile (`mobile/`):**
   - Ambil model final `phase2_coordatt_rice_full/best_model_int8_static.onnx` (2,79 MB, Acc 96,45%) atau versi KD (`best_model_int8_static.onnx`, 2,79 MB, ECE 0,819%).
   - Bangun inferensi offline ONNX Runtime Mobile di Flutter + pemetaan 8 kelas GrainSet ke standar mutu **SNI 6128:2020**.
2. **Uji Domain Shift Kamera HP Nyata:**
   - Ambil 20–50 foto bulir beras dari kamera smartphone (pencahayaan & alas non-scanner), jalankan inferensi + cek apakah akurasi dan fokus Grad-CAM tetap terjaga.
3. **Update Naskah LaTeX (`thesis/`):**
   - Masukkan angka lengkap Fase 1–3 & KD ke bab Metodologi dan Hasil & Pembahasan di `thesis/Thesis/`.

### Opsional / Eksperimen Tambahan
- [x] Jalankan pembanding **`CBAM`** (+ 5 varian ablation arsitektur `MobileNetV4-S` lainnya di `ml/results/ablation_v2/`).
- [ ] Audit faithfulness **Insertion/Deletion langsung pada model ONNX Static INT8** (bukan hanya FP32).
- [ ] Tambahkan **Cloudflare Zero Trust Access** pada `ml.wedjaw.my.id` jika ingin membatasi akses MLflow hanya ke email tertentu.
