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

## Ketentuan fakultas (FST UNIDA Gontor, Teknik Informatika)

Pedoman resmi penulisan skripsi FST UNIDA tidak ditemukan terbuka di
web; hanya contoh skripsi TI UNIDA di repo institusi (sampul, lembar
pengesahan, pernyataan orisinalitas, kata pengantar). Karena itu
template LaTeX existing di `thesis/` dipakai sebagai rujukan format
paling otoritatif yang tersedia, dan kerangka Bab 4-5 mengikuti
struktur, penamaan bab, dan format template tersebut.

### Yang sudah mengikuti template existing
- Struktur 5 bab: Introduction, Literature Review, Research
  Methodology, Results and Discussion, Conclusion (main.tex Thesis).
- Judul bab bahasa Inggris huruf kapital, penomoran bab Romawi,
  section/subsection desimal (TEMPLATE.cls).
- A4, 12pt, Times New Roman, margin atas/kiri 4 cm, bawah/kanan 3 cm.
- Spasi 1,5 (onehalfspacing di main.tex), indentasi paragraf 1,27 cm.
- Sitasi biblatex gaya chicago-notes dengan biber, footnote citation.
- Tabel booktabs, daftar isi/tabel/gambar, frontmatter: cover,
  abstract, authorization, statement of originality, acknowledgements.
- Bahasa utama dokumen: template memuat polyglossia indonesian lalu
  english (setmainlanguage terakhir english); proposal berbahasa
  Indonesia, judul bab naskah berbahasa Inggris.

### Perlu Fatih konfirmasi ke prodi/fakultas (jangan diasumsikan)
1. Margin, font, dan ukuran font resmi (template: 4/4/3/3 cm,
   Times New Roman 12pt) masih berlaku?
2. Spasi resmi (template 1,5) dan spasi abstrak/kutipan/daftar pustaka.
3. Gaya sitasi resmi (template chicago-notes footnote) atau APA/IEEE?
4. Bahasa naskah: Indonesia atau Inggris, dan abstrak dwibahasa
   (Indonesia + Inggris, mungkin Arab) beserta batas kata.
5. Jumlah dan penamaan bab resmi, termasuk apakah Bab 4 wajib memuat
   pengujian aplikasi (internal/external) seperti template.
6. Format sampul, lembar pengesahan, pernyataan orisinalitas, dan
   kata pengantar versi terbaru fakultas.
7. Ketentuan jumlah halaman minimum/maksimum dan lampiran (kode,
   hasil uji, surat izin) yang wajib disertakan.
8. Apakah ada template resmi terbaru dari fakultas/prodi yang
   menggantikan template di repo ini.


## Sumber ketentuan resmi (dari Fatih, 2026-12-22)
- Template proposal skripsi (Google Docs): https://docs.google.com/document/d/1REpjd-t_Fm-wIi3WM8X7a2VAu8M0LL-T/edit (isi tidak terbaca otomatis, perlu dibuka manual)
- Template LaTeX resmi prodi: https://github.com/pptikunida/latex-thesis-unida (THESIS + THESIS PROPOSAL, XeLaTeX, biblatex/biber, polyglossia, Zotero Better BibTeX, sitasi footcite). Struktur thesis/ di repo ini berasal dari template tersebut.
- Panduan unggah tugas akhir perpustakaan: https://library.unida.gontor.ac.id/unggah (sampul JPG/PNG maks 2MB, lembar pengesahan PDF maks 5MB, Bab 1-2 PDF maks 20MB, full text PDF maks 50MB, judul ID+EN, nama file Nama_JudulSingkat.pdf, review 2-3 hari kerja). Contoh TA di halaman itu skripsi berbahasa Arab, full text terkunci login SSO.
