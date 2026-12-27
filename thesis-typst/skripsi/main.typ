// ============================================================
// Skripsi Fatih, migrasi ke Typst memakai format template
// 06-skripsi dari repo jaweed3/template-laporan-typst yang mengikuti
// Buku Panduan Skripsi FST. Bab I sampai III diadaptasi dari proposal
// (thesis-typst/proposal), Bab IV dan V kerangka hasil dan kesimpulan
// yang diisi setelah eksperimen konfirmatori dan aplikasi selesai.
//
// Cara pakai: ganti variabel di bawah, tulis isi tiap bab,
// lalu compile: typst compile main.typ
//
// Format bawaan mengikuti Buku Panduan Skripsi FST yang resmi:
// margin kiri dan atas 4 cm, kanan dan bawah 3 cm, spasi 2, jarak
// antarparagraf 6pt, judul bab huruf kapital, struktur halaman awal
// dan bab sesuai panduan. Format PDF acuan berbeda (margin 2,54 cm,
// spasi 1,5); ubah sesuai-panduan menjadi false bila format acuan
// yang mau dipakai. Perbandingan lengkap ada di FORMAT.md.
// ============================================================

#let sesuai-panduan = true
#let judul = "MOBILE EDGE-AI-BASED RICE KERNEL QUALITY CLASSIFICATION WITH GRAD-CAM EXPLAINABILITY AUDIT AND INT8 QUANTIZATION"
#let nama = "Fatih Jawwad Al Mumtaz"
#let nim = "432022611076"
#let program-studi = "INFORMATICS ENGINEERING STUDY PROGRAM"
#let fakultas = "FACULTY OF SCIENCE AND TECHNOLOGY"
#let universitas = "UNIVERSITY DARUSSALAM GONTOR"
#let tahun = "2026/1448"
#let kota-tanggal = "Ponorogo, 12 January 2026"
#let tanggal-sidang = "February 02, 2026"
#let tanggal-pengesahan = "February 07, 2026"
#let pembimbing-utama = ("Nama Pembimbing Utama, M.Pd.", "NIY. 000000")
#let pembimbing = ("Nama Pembimbing, M.Kom.", "NIY. 000000")
#let penguji = ("Nama Penguji, S.ST., M.T.", "NIY. 000000")
#let dekan = ("Nama Dekan, M.Sc.", "NIY. 000000")
#let ketua-prodi = ("Nama Ketua Program Studi, S.ST., M.T.", "NIY. 000000")
// Logo UNIDA Gontor, tinggi 135pt sesuai ukuran di PDF acuan
// (kotak gambar aslinya 99 x 135pt).
#let logo = image("assets/logo.png", height: 135pt)

// ---------- Format terukur ----------
// A4. Margin kiri 72pt, kanan 69pt (tepi teks kanan di 526,3pt),
// atas 72pt, bawah 72pt. Font Times New Roman 12pt.
// Jarak antarbaris isi 20,7pt (spasi 1,5 ala Word).
#set page(paper: "a4", margin: if sesuai-panduan { (left: 4cm, right: 3cm, top: 4cm, bottom: 3cm) } else { (left: 72pt, right: 72pt, top: 72pt, bottom: 72pt) })
#set text(font: ("Times New Roman", "Liberation Serif", "Linux Libertine O"), size: 12pt, lang: "en")
#set par(justify: true, leading: if sesuai-panduan { 19.8pt } else { 12.9pt }, spacing: if sesuai-panduan { 23.5pt } else { 24.6pt }, first-line-indent: (amount: 36pt, all: true))

// Judul bab: tebal 12pt di tengah, "Chapter N Judul".
// Subbab: tebal 12pt, nomor "1.1." menjorok 18pt.
// Sub-subbab: tebal 12pt, nomor "1.1.1." menjorok 36pt.
#set heading(numbering: (..nums) => {
  if nums.len() == 1 { "Chapter " + str(nums.at(0)) }
  else { nums.pos().map(str).join(".") + "." }
})
#show heading: set text(size: 12pt, weight: "bold")
#show heading.where(level: 1): it => {
  counter(figure.where(kind: image)).update(0)
  counter(figure.where(kind: table)).update(0)
  if it.numbering != none { pagebreak(weak: true) }
  align(center, block(above: 0pt, below: 12.7pt, if sesuai-panduan and it.numbering != none { upper(it) } else { it }))
}
#show heading.where(level: 2): it => pad(left: 18pt, block(above: 20.7pt, below: 0pt, it)) + v(13.8pt)
#show heading.where(level: 3): it => pad(left: 36pt, block(above: 20.7pt, below: 0pt, it)) + v(13.8pt)

// Judul halaman depan (ABSTRACT, Table of contents, dst):
// tebal 12pt di tengah, tanpa nomor bab.
#let judul-depan(teks, outlined: true) = heading(level: 1, numbering: none, outlined: outlined)[#teks]

// Isi bab menjorok 18pt dari margin kiri, baris pertama
// tambahan 36pt. Lihat FORMAT.md soal variasi antar bab di PDF asli.
#let isi-bab(body) = pad(left: 18pt, body)

// Keterangan tabel dan gambar: miring 11pt di tengah,
// nomor per bab dengan format "Table 2. 1" dan "Figure 2. 1".
#set figure(numbering: n => str(counter(heading).get().first()) + ". " + str(n))
#show figure.caption: set text(size: 11pt, style: "italic")
#set figure.caption(separator: [  ])
#show figure.where(kind: table): set figure(supplement: [Table])
#show figure.where(kind: table): set figure.caption(position: top)
#show figure.where(kind: image): set figure(supplement: [Figure])
#show figure.where(kind: image): set figure.caption(position: bottom)
// Tabel: garis abu-abu, kepala tabel tebal 12pt berlatar
// biru muda, isi sel 11pt di tengah.
#show table.cell.where(y: 0): set text(size: 12pt, weight: "bold")
#show table: set text(size: 11pt)
#set table(
  stroke: 0.5pt + rgb(191, 191, 191),
  fill: (_, y) => if y == 0 { rgb(217, 226, 243) },
  align: center + horizon,
  inset: 5pt,
)

// Catatan kaki: Calibri 10pt, garis pemisah 144pt.
#show footnote.entry: set text(font: ("Calibri", "Carlito", "DejaVu Sans"), size: 10pt)
#set footnote.entry(separator: line(length: 144pt, stroke: 0.7pt), indent: 0pt)

// Daftar isi: bab tebal miring 12pt, subbab Calibri 10pt.
#show outline.entry.where(level: 1): set text(weight: "bold", style: "italic")
#show outline.entry.where(level: 2): set text(font: ("Calibri", "Carlito", "DejaVu Sans"), size: 10pt)
#set outline(indent: n => if n == 0 { 0pt } else { 22pt })
#show outline.entry.where(level: 1): set block(spacing: 12.8pt)
#show outline.entry.where(level: 2): set block(spacing: 6.8pt)

// Nomor halaman di tengah bawah, Times New Roman 12pt.
// Nomor halaman diatur langsung dengan set page di titik
// pergantian format (romawi kecil, lalu arab).

// ---------- Sampul dan halaman judul (tanpa nomor) ----------
#let halaman-sampul() = page(numbering: none)[
  #set par(justify: false, first-line-indent: 0pt)
  #align(center)[
    #v(12.5pt)
    #block(width: 430pt)[#text(weight: "bold")[#judul]]
    #v(11pt)
    #text(weight: "bold")[THESIS]
    #v(2pt)
    To fulfill some of the requirements \
    Obtaining a Bachelor's Degree in Informatics Engineering
    #v(40pt)
    Compiled by: \
    #nama \
    NIM: #nim
    #v(26pt)
    #logo
    #v(62pt)
    #program-studi \
    #fakultas \
    #universitas \
    #tahun
  ]
]
#halaman-sampul()
#halaman-sampul()

// ---------- Abstrak (i) ----------
#set page(numbering: "i", number-align: bottom + center)
#counter(page).update(1)
#page[
  #judul-depan[ABSTRACT]
  #set par(first-line-indent: 0pt)
  [Abstract ditulis setelah hasil akhir tersedia: latar belakang,
  tujuan, metode, hasil utama dengan angka, dan kesimpulan.]

  #v(52pt)
  #text(weight: "bold")[Keywords: rice kernel classification, MobileNetV4, Grad-CAM, INT8 quantization, edge AI]
]

// ---------- Halaman pengesahan ----------
#page[
  #set par(justify: false, first-line-indent: 0pt, leading: 6pt, spacing: 14pt)
  #align(center)[
    #v(6pt)
    #text(weight: "bold")[THESIS] \
    #block(width: 430pt)[#text(weight: "bold")[#judul]]
    #v(14pt)
    #text(weight: "bold")[Prepared and Presented by:] \
    #nama \
    NIM: #nim
    #v(18pt)
    #text(weight: "bold")[Has been approved by the board of examiners of Graduate Program On:] \
    #text(weight: "bold")[#tanggal-sidang]
    #v(18pt)
    #text(weight: "bold")[Board of Examiners]
    #v(10pt)
    #grid(columns: (1fr, 1fr), column-gutter: 40pt,
      align(center)[Major Advisor #v(40pt) #underline[#pembimbing-utama.at(0)] \ #pembimbing-utama.at(1)],
      align(center)[Advisor #v(40pt) #underline[#pembimbing.at(0)] \ #pembimbing.at(1)],
    )
    #v(22pt)
    Examiner #v(40pt) #underline[#penguji.at(0)] \ #penguji.at(1)
    #v(26pt)
    This thesis declared and accepted in partial fulfillment of the \
    obtain for Bachelor of Computer Science degree
    #v(12pt)
    Date: #tanggal-pengesahan
    #v(16pt)
    #grid(columns: (1fr, 1fr), column-gutter: 40pt,
      align(center)[Dean Faculty \ Science and Technology #v(40pt) #underline[#dekan.at(0)] \ #dekan.at(1)],
      align(center)[Head of Departement \ Informatics Enginnering #v(40pt) #underline[#ketua-prodi.at(0)] \ #ketua-prodi.at(1)],
    )
  ]
]

// ---------- Pernyataan orisinalitas (ii) ----------
#page[
  #judul-depan(outlined: false)[STATEMENT OF ORIGINALITY]
  #pad(left: 36pt, right: 36pt)[
    I declare truly that to the best of my knowledge, in this thesis
    manuscript there are no scientific works that have ever been submitted
    by others to obtain an academic degree at a university, and there are
    no works or opinions written or published by others, except those that
    are cited in writing in this manuscript and mentioned in the
    bibliography.

    If it turns out that this thesis manuscript can be proven to have
    elements of plagiarism, I am willing to drop this thesis and the
    academic degree that I have obtained (bachelor's) be canceled, and
    processed in accordance with the applicable laws and regulations
    (Law No. 20 of 2003, Article 25 paragraph 2 and article 70).

    #v(36pt)
    #align(right)[
      #set par(justify: false, first-line-indent: 0pt)
      #kota-tanggal
      #v(64pt)
      #text(weight: "bold")[#underline[#nama]] \
      #text(weight: "bold")[NIM: #nim]
    ]
  ]
]

// ---------- Kata pengantar (iii) ----------
#page[
  #judul-depan(outlined: false)[FOREWORD]
  Puja and praise Gratitude for the presence of Allah SWT who has given
  His blessings and guidance so that the thesis with the title
  "#judul" can be completed. This thesis is one of the requirements to
  complete studies and obtain a Bachelor's degree in Computer Science
  S-1 in the Informatics Engineering Study Program, University of
  Darussalam Gontor.

  This series of thesis work will not be completed until now except with
  the help of various parties. Therefore, the author would like to
  express his gratitude for the help and support given to:

  #pad(left: 36pt)[
    #set par(first-line-indent: 0pt, leading: 6pt, spacing: 12pt)
    + Al-Ustadz Prof. Dr. Hamid Fahmy Zarkasyi, M.A.Ed., M.Phil., as the
      Rector of University of Darussalam Gontor and all his staff, as
      well as all lecturers of University of Darussalam Gontor Ponorogo
      who have educated the writer.
    + Al-Ustadz Dr. Haris Setyaningrum, M.Sc. as the Dean of the Faculty
      of Science and Technology and his staff.
    + Al-Ustadz Dihin Muriyatmoko, S.ST., M.T. as the Head of the
      Informatics Engineering Study Program, Universitas Darussalam
      Gontor.
    + Nama pembimbing utama dan pembimbing sebagai pembimbing skripsi.
    + Kedua orang tua dan keluarga penulis atas doa dan dukungannya.
    + Seluruh keluarga besar Program Studi Teknik Informatika
      Universitas Darussalam Gontor.
  ]

  The author realizes that this thesis is still far from perfect, due
  to the limited experience he has. Therefore, the author expects
  constructive criticism and suggestions for the perfection of this
  thesis. Finally, the author hopes that this article can be a
  reference and reference for those who need it.

  #v(24pt)
  #align(right)[
    #set par(justify: false, first-line-indent: 0pt)
    #kota-tanggal
    #v(64pt)
    #text(weight: "bold")[#underline[#nama]] \
    #text(weight: "bold")[NIM: #nim]
  ]
]

// ---------- Daftar isi, tabel, gambar ----------
#page[
  #judul-depan[Table of contents]
  #v(45pt)
  #outline(title: none, depth: 2)
]
#page[
  #judul-depan[List of Tables]
  #show outline.entry: set text(style: "italic", size: 10pt)
  #outline(title: none, target: figure.where(kind: table))
]
#page[
  #judul-depan[List of Images]
  #show outline.entry: set text(style: "italic", size: 10pt)
  #outline(title: none, target: figure.where(kind: image))
]
#page[
  #judul-depan[List of Appendices]
  #set par(first-line-indent: 0pt, spacing: 8.8pt)
  Appendix 1. Title of the first appendix #box(width: 1fr, repeat[.]) 1 \
  Appendix 2. Title of the second appendix #box(width: 1fr, repeat[.]) 2
]

// ---------- Isi: nomor halaman arab dari 1 ----------
#set page(numbering: "1", number-align: bottom + center)
#counter(page).update(1)
#counter(heading).update(0)
#set figure(numbering: "1", gap: 10pt)

#include "chapters/chapter-1.typ"
#include "chapters/chapter-2.typ"
#include "chapters/chapter-3.typ"

= Results and Discussion
== Results
[Hasil eksperimen konfirmatori: perbandingan varian MobileNetV4-Small
tiga seed, audit Grad-CAM, kuantisasi INT8, dan uji foto ponsel.
Tabel hasil preliminary ada di lampiran proposal.]

== Discussion
[Pembahasan hasil terhadap hipotesis proposal, keterbatasan, dan
implikasi untuk penggunaan di penggilingan kecil.]

= Conclusion and Suggestions
== Conclusion
[Kesimpulan menjawab rumusan masalah proposal.]

== Suggestions
[Saran untuk penelitian berikutnya dan penggunaan di lapangan.]

// ---------- Bibliography ----------
#page[
  #judul-depan[BIBLIOGRAPHY]
  #show bibliography: set par(first-line-indent: 0pt, hanging-indent: 36pt, spacing: 23.5pt)
  #bibliography("references.bib", title: none, style: "chicago-notes", full: true)
]

// ---------- Appendix ----------
#page[
  #judul-depan[APPENDIX]
  #set par(first-line-indent: 0pt)
  [Dokumentasi aplikasi, tangkapan layar, dan data pendukung.]
]
