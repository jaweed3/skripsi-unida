# Skripsi Teknik Informatika UNIDA Gontor — Edge AI Mutu Bulir Padi

**Optimasi dan Kompresi Model Deep Learning untuk Klasifikasi Kualitas Mutu Bulir Padi (*Rice Kernel*) Berbasis Edge AI Mobile (Offline On-Device Inference di Android, Dipetakan ke Standar SNI 6128:2020)**

- **Mahasiswa:** Fatih Jawwad Al Mumtaz (NIM `432022611076`)
- **Pembimbing:** Ustadz Oddy Virgantara Putra, M.T.
- **Presentasi & Laporan Publik (Cloudflare):**
  - Home & Navigasi: https://skripsi.wedjaw.my.id
  - Slides Presentasi: https://skripsi.wedjaw.my.id/slides
  - Arsitektur Model: https://skripsi.wedjaw.my.id/models
  - Benchmark & Kurva Training: https://skripsi.wedjaw.my.id/experiments
  - Laporan AUC & XAI: https://skripsi.wedjaw.my.id/auc-report
  - DomainAug, CoordAtt, INT8 & KD: https://skripsi.wedjaw.my.id/augmented
  - Visualisasi Grad-CAM: https://skripsi.wedjaw.my.id/gradcam
  - MLflow Live Tracking: https://ml.wedjaw.my.id
- **Tracker Progres & Rencana Kerja (untuk Agent/Developer):** [PROGRESS_AND_PLAN.md](./PROGRESS_AND_PLAN.md)
- **Aturan Proyek & Standar Kerja:** [RULES.md](./RULES.md)

---

## Struktur Monorepo

```text
skripsi-unida/
├── ml/          # Training, evaluasi, ekspor ONNX, & Grad-CAM (eks-GrainSet)
├── mobile/      # Aplikasi Android offline: Flutter + ONNX Runtime Mobile (upcoming)
├── slides/      # Presentasi HTML, laporan eksperimen, & halaman Grad-CAM (CF Pages root: slides/)
├── thesis/      # Naskah LaTeX: Proposal/, Thesis/, & tugas_metopen/ (eks-latex-thesis-unida)
└── referensi/   # Paper rujukan utama (PDF) & sintesis referensi terverifikasi
```

---

## Ringkasan Hasil Benchmark Resmi (3.100 Citra Uji GrainSet)

| Model | Params | ONNX FP32 | Test Acc | Macro F1 | CPU 4T (`pc-putih`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `SE-ResNet50` (Baseline) | 26.10M | 97.67 MB | **96.42%** | **94.48%** | 404.02 ms |
| `Swin-Tiny` (ViT 2026) | 27.53M | 107.65 MB | 95.16% | 92.43% | 51.75 ms |
| `EfficientNet-B0` | 4.02M | 15.30 MB | 95.71% | 93.00% | 4.66 ms |
| `MobileNetV4-Conv-Small` (**Kandidat Utama**) | **2.50M** | **9.52 MB** *(2.52 MB INT8)* | **95.23%** | **92.19%** | **1.69 ms** *(INT8 x86: 6.41 ms)* |
| `MobileNetV3-Large` | 4.21M | 16.06 MB | 95.03% | 92.55% | 3.09 ms |
| `EdgeNeXt-XSmall` (10 ep) | 2.15M | 8.38 MB | 88.00% | 78.91% | 84.60 ms |

---

## Quickstart di Laptop Baru

```bash
git clone git@github.com:jaweed3/skripsi-unida.git
cd skripsi-unida
```

### 1. Kompilasi Proposal LaTeX (`thesis/Proposal/`)
```bash
cd thesis/Proposal
tectonic main.tex
```

### 2. Menjalankan Eksperimen ML (`ml/` di `pc-putih`)
- Environment GPU (`pc-putih` WSL2, RTX 4060): `/home/master_core_ti/skripsi-grain/venv`
- Dataset Rice (31.000 citra, 8 kelas): `/home/master_core_ti/skripsi-grain/datasets/rice`

### 3. Deploy Web (`slides/`)
Cloudflare Pages diarahkan ke repo `jaweed3/skripsi-unida` (branch `main`) dengan **Root directory = `slides`**.
