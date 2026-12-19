# Ringkasan Referensi Skripsi

Ringkasan 1 halaman per paper yang muncul di slide proposal, beserta status akses.
Terakhir diperbarui: 2026-12-19.

Status akses:
- **PDF lokal** -> ada di folder ini.
- **Open access (link)** -> bisa dibaca gratis di web.
- **Paywalled** -> hanya abstrak gratis; PDF butuh langganan (Elsevier/Springer).

---

## Inti (wajib dikuasai saat sidang)

### Fan dkk. (2023) - GrainSet - *Nature Scientific Data* 10:778
- DOI: `10.1038/s41597-023-02660-8` | **PDF lokal**: `fan-2023-grainset.pdf`
- Apa: database citra bulir serealia berskala besar (>350 ribu citra, anotasi ahli) mencakup gandum, jagung, sorgum, padi.
- Padi: 31.000 citra, 8 kategori mutu permukaan (Normal, Fusarium, Sprouted, Moldy, Pest-attacked, Broken, Unripe, Impurities).
- Baseline SE-ResNet50: akurasi 95,7%, F1 91,9% pada beras.
- Gap: model 26,1M parameter / 98,4 MB, berat untuk HP; tidak ada uji edge/XAI.

### Qin dkk. (2024) - MobileNetV4 - arXiv:2404.10518
- **PDF lokal**: `qin-2024-mobilenetv4.pdf`
- Apa: arsitektur keluarga MobileNetV4 dengan blok Universal Inverted Bottleneck (UIB) dan Mobile MQA; dioptimalkan Pareto-optimal di CPU/GPU/NPU perangkat bergerak.
- Catatan: paper ini tidak melaporkan angka pada GrainSet. Angka 95,23% / F1 92,19% adalah hasil uji kita sendiri (MobileNetV4-Small, 2,50M parameter, 9,52 MB), bukan klaim paper.

### Hou dkk. (2021) - Coordinate Attention - CVPR
- **PDF lokal**: `hou-2021-coordinate-attention.pdf`
- Apa: attention yang memfaktorkan global pooling jadi dua arah (horizontal X, vertikal Y), lalu digabung kembali. Model tahu "apa" *dan* "di mana" - berbeda dari SE yang hanya per-kanal. Tambahan parameter sangat kecil (~0,09M pada kasus kita).

### Jacob dkk. (2018) - Kuantisasi INT8 - CVPR
- **PDF lokal**: `jacob-2018-int8-quantization.pdf`
- Apa: dasar matematis PTQ INT8 dengan rumus `q = round(r/S) + Z`; aritmetika integer murni untuk inference efisien di ARM.
- Hasil uji kita sendiri: Dynamic INT8 kolaps ke 6,45% akurasi pada blok Conv2d+Hardswish+Sigmoid di CoordAtt; Static INT8 (kalibrasi QDQ 200 sampel) pulih ke 96,45% (F1 94,87%), ukuran 2,79 MB, 0,99 ms.

### Selvaraju dkk. (2017) - Grad-CAM - ICCV
- **PDF lokal**: `selvaraju-2017-gradcam.pdf`
- Apa: peta atensi berbasis gradien kelas terhadap feature map konvolusi terakhir; dasar metrik faithfulness yang kita pakai.

### Petsiuk dkk. (2018) - RISE (Deletion/Insertion AUC) - BMVC
- **PDF lokal**: `petsiuk-2018-rise.pdf`
- Apa: metrik faithfulness dengan mengukur penurunan keyakinan model saat piksel penting dihapus bertahap (Deletion AUC) atau dimasukkan bertahap dari citra kabur (Insertion AUC). Lower Deletion AUC = heatmap lebih jujur.

---

## Pembanding (state of the art)

### Moses (Bhupendra) dkk. (2022) - *Computers and Electronics in Agriculture* 195:106811
- DOI: `10.1016/j.compag.2022.106811` | **Paywalled** (tidak ada versi OA).
- Apa: dataset 8.048 citra beras giling perbesaran tinggi (4,5x) dengan 7 kelas kerusakan (healthy, broken, normal damage, full/half chalky, chalky discolored, discolored); membandingkan EfficientNet-B0, ResNet-50, InceptionV3, MobileNetV2/V3.
- Hasil: EfficientNet-B0 terbaik, akurasi keseluruhan 98,37%, ukuran 47 MB, waktu prediksi 0,122 s.
- Gap kita: dataset berbeda (bukan GrainSet), belum diuji kamera HP, tanpa INT8/XAI kuantitatif.

### Din dkk. (2024) - RiceNet - *Expert Systems with Applications* 235:121214
- DOI: `10.1016/j.eswa.2023.121214` | **Paywalled** (tidak ada versi OA).
- Apa: RiceNet, CNN khusus klasifikasi **varietas** beras (5 varietas Kashmir: Jehlum, Mushkibudji, SR-1, SR-2, SR-4), dataset tersedia publik di Hugging Face.
- Hasil: akurasi 94%.
- Gap kita: ini klasifikasi varietas, bukan mutu/cacat; model tidak dirancang untuk edge.

### Zareiforoush dkk. (2016) - *J. Food Sci. Technol.* 53(1):118-131
- DOI: `10.1007/s13197-015-1947-4` | **Open access**: https://pmc.ncbi.nlm.nih.gov/articles/PMC4711406/ (PDF diblokir reCAPTCHA, tapi teks lengkap gratis).
- Apa: computer vision beras giling Iran (varietas Hashemi), 57 fitur bentuk/tekstur/warna -> seleksi 12 fitur, empat klasifikasi metaheuristik (ANN, SVM, decision tree, Bayesian).
- Hasil: ANN 12-5-4 terbaik (98,72%), lalu SVM 98,48%, DT 97,50%, Bayes 96,89%. Empat kelas mutu proses (LPS/LPB/HPS/HPB).
- Gap kita: fitur tangan, bukan deep learning; klasifikasi derajat sosoh, bukan cacat spesifik; tanpa edge/INT8.

### Xia dkk. (2025) - arXiv:2502.13764
- **PDF lokal**: `xia-2025-rice-quality.pdf`
- Apa: mekanisme real-time klasifikasi + evaluasi mutu beras: YOLOv5+SimAM untuk deteksi, ConvNeXt-Tiny untuk klasifikasi, K-means untuk kadar kapur.
- Hasil: mAP deteksi 99,14%, klasifikasi ConvNeXt ~97,56%.
- Gap kita: latar industri yang seragam, belum uji perangkat nyata, tanpa XAI kuantitatif.

### Chen dkk. (2026) - *Scientific Reports* 16:18456
- DOI: `10.1038/s41598-026-49819-y` | **PDF lokal**: `chen-2026-grain-counting-nature.pdf`
- Apa: Swin Transformer untuk **menghitung biji-bijian** (dataset 1.247 citra), dibanding ResNet-50 dan DINO, dengan Grad-CAM dan LIME.
- Hasil: akurasi 98%.
- Gap kita: tugas hitung biji, bukan klasifikasi mutu; tanpa efisiensi/latensi HP.

### Saeedi Kelishami dkk. (2024) - arXiv:2404.13555
- **PDF lokal**: `saeedi-2024-persian-rice.pdf`
- Apa: foto kamera HP beras Persia; ResNet dan U-Net untuk deteksi/segmentasi bulir.
- Hasil: segmentasi ~93% IoU, tetapi **akurasi klasifikasi hanya 55%** - jujur ini lemah, bukan titik kuat.
- Gap kita: tidak menyasar cacat mutu, bukan model ringan, tanpa INT8.

### Saddami dkk. (2024) - arXiv:2408.01752
- **PDF lokal**: `saddami-2024-green-ai-rice-leaf.pdf`
- Apa: "Green AI" - CNN ringan untuk penyakit daun padi (MobileNetV2, EfficientNet-B0, dll.).
- Hasil: EfficientNet-B0 terbaik, 99,52%.
- Gap kita: objek daun padi, bukan bulir beras GrainSet.

---

## Regulasi

### BSN (2020) - SNI 6128:2020 Beras Giling
- **PDF lokal**: `sni-6128-2020-beras.pdf` (18 hlm)
- Apa: syarat mutu beras Indonesia. Kelas Premium/Medium 1/Medium 2 dengan batas butir kepala, patah, menir, butir rusak, butir kapur, benda asing, butir gabah.
- Pakai untuk: memetakan kelas GrainSet ke komponen mutu SNI (bersifat indikatif, berbasis hitungan butir).
