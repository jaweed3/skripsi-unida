# Proposal dan Skripsi (Typst)

Migrasi proposal dan skripsi dari LaTeX (`thesis/Proposal`,
`thesis/Thesis`) ke Typst. Versi LaTeX tidak diubah.

- `proposal/` proposal skripsi lengkap: sampul, lembar pengesahan,
  daftar isi, tabel, dan gambar, CHAPTER I sampai III, bibliography
  Chicago, lampiran hasil preliminary. Isi bab hasil konversi pandoc
  dari `chapter-1..3.tex` dan `appendix.tex` di branch
  `proposal/overhaul-20261226`, lalu dirapikan manual.
- `skripsi/` skripsi: halaman awal sesuai Buku Panduan Skripsi FST,
  Bab I sampai III diadaptasi dari proposal, Bab IV dan V kerangka
  yang diisi setelah eksperimen konfirmatori selesai.

Format mengikuti template `08-proposal-skripsi` dan `06-skripsi`
dari repo jaweed3/template-laporan-typst, yang insyaallah sudah
disesuaikan dengan Buku Panduan Skripsi FST UNIDA Gontor.

Compile:

```sh
typst compile proposal/main.typ
typst compile skripsi/main.typ
```

Catatan migrasi: diagram kerangka konseptual TikZ diganti diagram
kotak sederhana di Typst. Jumlah halaman proposal versi Typst lebih
banyak dari versi LaTeX karena tabel dan gambar tidak dipadatkan
seperti di LaTeX.
