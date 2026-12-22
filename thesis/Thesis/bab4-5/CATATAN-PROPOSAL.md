# Catatan pembaruan proposal mengikuti hasil akhir

Proposal Bab 1-3 (`thesis/Proposal/mainmatter/`) sudah menyebut
MobileNetV4-Small, CoordAtt, INT8, Grad-CAM, ONNX, Flutter, dan
SNI 6128:2020, jadi substansinya sejalan dengan hasil akhir.
Yang perlu diperbarui saat proposal diadaptasi menjadi naskah skripsi
Bab 1-3 (file proposal tidak diubah oleh PR ini):

1. **Model final kandidat**: proposal masih membingkai beberapa
   kandidat; hasil akhir menunjukkan CoordAtt-ReLU6 sebagai kandidat
   utama (FP32 98,48%, static INT8 98,29%, 2,79 MB), dengan varian
   KD sebagai alternatif terkalibrasi (ECE 0,819%). Keputusan final
   menunggu arahan pembimbing; rumusan masalah/tujuan perlu menyebut
   ablation attention dan audit kuantisasi sebagai kontribusi.
2. **Kuantisasi**: tambahkan temuan dynamic INT8 runtuh pada
   Hardswish+Sigmoid dan solusi calibrated static INT8 (QDQ) ke
   latar belakang/metodologi, karena ini temuan asli penelitian.
3. **Aplikasi**: status aplikasi Android offline (Flutter + ONNX
   Runtime) dan rencana uji kamera HP nyata perlu masuk ruang
   lingkup; latensi 0,99 ms saat ini CPU x86, bukan HP.
4. **SNI 6128:2020**: pemetaan kelas masih indikatif; tabel pemetaan
   eksplisit perlu dibuat dan dinyatakan sebagai indikatif.
5. **Keterbatasan**: satu seed, test set dipakai memilih varian
   ablation, XAI di FP32; nyatakan di ruang lingkup agar konsisten
   dengan Bab 4-5.
6. **Naskah Thesis**: `thesis/Thesis/mainmatter/` masih template
   mentah (lipsum); Bab 1-3 naskah perlu diadaptasi dari proposal,
   Bab 4-5 memakai kerangka di folder ini.
