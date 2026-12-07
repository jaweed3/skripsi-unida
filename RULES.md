# Project Rules & Engineering Standards (`skripsi-unida`)

Aturan wajib untuk **semua agent dan sesi kerja** pada proyek Skripsi Edge AI Mutu Beras agar eksperimen, pelaporan, kode, dan deployment tetap konsisten, jujur secara ilmiah, dan sinkron antar device.

---

## 1. Kejujuran Ilmiah & Anti-Overclaim
- **Angka wajib terverifikasi:** Jangan menulis angka performa, ukuran model, atau latency di web, naskah LaTeX, maupun `.md` kecuali berasal langsung dari output skrip evaluasi (`eval_full_metrics.py`, `eval_xai_quantitative.py`, `eval_phase3_int8.py`).
- **Pisahkan kualitatif vs kuantitatif:** Visualisasi Grad-CAM `n = 16` hanya untuk inspeksi kualitatif—jangan dipakai untuk mengklaim satu model lebih akurat/unggul. Klaim faithfulness wajib memakai **Deletion AUC**, **Insertion AUC**, dan **Inside-Kernel Energy Ratio** (minimal 400 sampel terstratifikasi).
- **Laporkan kegagalan apa adanya:** Hasil buruk atau *collapse* (misal `Naive Dynamic INT8` yang anjlok ke `6,45%`) wajib dicatat sebagai temuan teknis beserta solusinya, bukan disembunyikan.
- **Sadar batasan:** Selalu sertakan batasan metode (misal efek `label_smoothing=0.05` pada ECE, atau GrainSet yang belum punya *ground-truth* bounding box lesi).

---

## 2. Disiplin Eksperimen ML & MLflow (`pc-putih`)
- **Lingkungan eksekusi:** Training dan evaluasi berat dijalankan di `pc-putih` WSL2 (`/home/master_core_ti/skripsi-grain/GrainSet`) menggunakan `/home/master_core_ti/skripsi-grain/venv/bin/python`.
- **Wajib log ke MLflow:** Setiap run training/evaluasi baru wajib dicatat ke `sqlite:///mlflow.db` (experiment `skripsi-rice-inspection`) lengkap dengan hyperparameter, metrik per-epoch, metrik test set penuh, XAI AUC, audit INT8, dan artefak laporan `.txt`/`.json` agar otomatis tampil di `https://ml.wedjaw.my.id`.
- **Audit INT8 wajib Static Calibrated:** Jangan mengandalkan `quantize_dynamic` untuk model CNN/Attention. Setiap kandidat model Edge wajib dievaluasi dengan **Calibrated Static INT8 (QDQ)** menggunakan 200 sampel kalibrasi terstratifikasi, serta dicatat ukuran MB, CPU 4-thread latency, dan FP32 agreement.
- **Aturan domain beras:** Kelas warna (`6_UN` Unripe, `3_MY` Moldy, `0_NOR` Normal) sangat sensitif terhadap pergeseran warna. Dilarang memakai augmentasi warna agresif seperti `RGBShift(20)`.

---

## 3. Progress & Plan Tracking (`PROGRESS_AND_PLAN.md`)
- **Baca sebelum mulai:** Setiap agent/sesi baru wajib membaca [PROGRESS_AND_PLAN.md](./PROGRESS_AND_PLAN.md) terlebih dahulu sebelum membuat rencana atau mengubah kode.
- **Update setelah selesai:** Setiap selesai satu milestone, eksperimen, atau deployment, wajib memperbarui status tabel, angka hasil, MLflow run ID, dan daftar backlog di `PROGRESS_AND_PLAN.md`.

---

## 4. Dokumentasi & Deployment Web (`slides/` -> `skripsi.wedjaw.my.id`)
- **Prinsip UI:** **Clean, compact, dan langsung pada inti** (monochrome `#fafafa` / `#ffffff` + aksen emerald `#059669`, font `Plus Jakarta Sans` + `Geist Mono`). Hindari paragraf panjang—utamakan tabel ringkas, KPI card, grafik/diagram yang jelas, dan kesimpulan 1–2 kalimat per temuan.
- **Struktur rute:**
  - `/` (`index.html`) harus tetap menjadi homepage navigasi yang bersih dan ringkas ke semua halaman.
  - Setiap halaman baru (mis. `/models`, `/auc-report`, `/augmented`) wajib ditambahkan ke navigasi antar-halaman dan ke kartu di `index.html`.
- **Deploy & Verifikasi:** Deploy dari `slides/` dengan `npx wrangler deploy`, lalu verifikasi `HTTP 200` pada URL `https://skripsi.wedjaw.my.id/<route>`.

---

## 5. Git & Sinkronisasi Multi-Device
- **Single active remote:** Repo aktif utama adalah `jaweed3/skripsi-unida` (`main`). Repo `jaweed3/GrainSet` berstatus *archived/read-only*, sehingga semua skrip ML baru dan hasil `.json`/`.txt` dari `pc-putih` wajib disinkronkan ke `skripsi-unida/ml/` lalu di-commit & push.
- **Dilarang commit artefak berat:** Jangan pernah commit file `.pth`, `.onnx`, `.db`, `.DS_Store`, atau dataset gambar mentah ke Git.

---

## 6. Guardrail Infrastruktur (`pc-putih`)
- **Jangan matikan service background:** `mlflow-ui.service`, `cloudflared-mlflow.service` (`systemd --user`), dan Windows Scheduled Task `KeepWSLAlive` menjaga `https://ml.wedjaw.my.id` tetap hidup.
- **Jika muncul Error 1033:** Jalankan `schtasks /Run /TN KeepWSLAlive` di Windows `pc-putih` dan cek `systemctl --user status mlflow-ui cloudflared-mlflow`.
- **Keamanan MLflow:** Jangan menghapus `--allowed-hosts "*"` dan `--cors-allowed-origins "*"` pada `mlflow-ui.service` kecuali sudah diganti konfigurasi reverse-proxy yang valid (tanpa itu UI MLflow akan memblokir request dengan 403 / `INTERNAL_ERROR`).
