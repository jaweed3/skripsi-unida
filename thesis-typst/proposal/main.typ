// ============================================================
// Proposal skripsi Fatih, migrasi dari LaTeX
// (thesis/Proposal di repo ini, branch proposal/overhaul-20261226)
// ke Typst, memakai format template 08-proposal-skripsi dari repo
// jaweed3/template-laporan-typst. Isi bab hasil konversi pandoc dari
// chapter-1..3.tex dan appendix.tex, lalu dirapikan manual.
//
// Cara pakai: ganti variabel di bawah, tulis isi tiap bagian,
// lalu compile: typst compile main.typ
//
// Format dan struktur bawaan mengikuti Buku Panduan Skripsi FST
// yang resmi: bahasa Inggris, margin kiri dan atas 4 cm kanan dan
// bawah 3 cm, spasi 2, jarak antarparagraf 6pt, sitasi Chicago
// footnote, struktur BAB I sampai BAB III. Format PDF acuan berbeda
// (bahasa Indonesia, spasi tunggal, sitasi APA, bagian 1 sampai 7);
// ubah sesuai-panduan menjadi false hanya untuk margin, spasi, dan
// gaya daftar pustaka versi acuan. Perbandingan lengkap ada di
// FORMAT.md.
// ============================================================

#let sesuai-panduan = true
#let judul = [MOBILE EDGE-AI-BASED RICE KERNEL QUALITY CLASSIFICATION WITH GRAD-CAM EXPLAINABILITY AUDIT AND INT8 QUANTIZATION]
#let nama = "Fatih Jawwad Al Mumtaz"
#let nim = "432022611076"
#let tanggal-uji = "April 28, 2026"
#let penguji-1 = ("Name of Examiner I, M.Kom.", "NIY. ")
#let penguji-2 = ("Name of Examiner II, M.Kom.", "NIY. ")
#let kaprodi = ("Name of Head of Study Program, S.ST., M.T.", "NIY. 000000")
#let tahun = "2026/1448"

// ---------- Format terukur ----------
// A4, margin kiri 113,4pt (4 cm), kanan 82,7pt, atas 85pt (3 cm).
// Times New Roman 12pt, spasi tunggal 13,8pt, jarak antarparagraf
// 23,8pt, indentasi baris pertama 36pt.
#set page(paper: "a4", margin: if sesuai-panduan { (left: 4cm, right: 3cm, top: 4cm, bottom: 3cm) } else { (left: 113.4pt, right: 85.7pt, top: 85pt, bottom: 72pt) })
#set text(font: ("Times New Roman", "Liberation Serif", "Linux Libertine O"), size: 12pt, lang: "en")
#set par(justify: true, leading: if sesuai-panduan { 19.8pt } else { 5.5pt }, spacing: if sesuai-panduan { 23.5pt } else { 15.4pt }, first-line-indent: (amount: 36pt, all: true))

// Judul bagian tebal 12pt: "1. Latar Belakang Masalah",
// "6.1. Penelitian Terdahulu", "6.2.1 Landasan Teori".
#set heading(numbering: (..nums) => {
  if nums.len() == 1 { "CHAPTER " + numbering("I", nums.at(0)) }
  else { nums.pos().map(str).join(".") }
})
#show heading: set text(size: 12pt, weight: "bold")
#show heading.where(level: 1): it => {
  counter(figure.where(kind: table)).update(0)
  counter(figure.where(kind: image)).update(0)
  if it.numbering != none { pagebreak(weak: true) }
  align(center, block(above: 0pt, below: 0pt, upper(it))) + v(15.5pt)
}
#show heading.where(level: 2): it => pad(left: 18pt, block(above: 10pt, below: 0pt, it)) + v(10pt)
#show heading.where(level: 3): it => pad(left: 36pt, block(above: 10pt, below: 0pt, it)) + v(10pt)
#let judul-depan(teks, outlined: false) = {
  pagebreak(weak: true)
  align(center, heading(level: 1, numbering: none, outlined: outlined)[#teks]) + v(8pt)
}

// Daftar isi, tabel, gambar: entri 12pt biasa, jarak antarentri
// 16,8pt, subbagian menjorok 18pt per tingkat.
#show outline.entry: set text(size: 12pt)
#show outline.entry: set block(spacing: 8.8pt)
#set outline(indent: n => n * 18pt)

// Keterangan tabel di atas dan gambar di bawah, 12pt biasa di
// tengah. Nomor keterangan ditulis manual di teks caption
// ("Tabel 6.1 ...", "Gambar 7.1 ...") supaya daftar tabel dan
// daftar gambar menampilkan nomor yang sama persis.
#set figure(numbering: "1", gap: 10pt)
#show figure.where(kind: table): set figure.caption(position: top)
#show figure.where(kind: image): set figure.caption(position: bottom)
#show figure.caption: set text(size: 12pt)
#show figure.caption: set par(justify: false, first-line-indent: 0pt)
#set figure.caption(separator: [ ])

// Tabel: garis hitam, kepala tabel tebal di tengah, isi 12pt.
#show table.cell.where(y: 0): set text(weight: "bold")
#set table(stroke: 0.7pt + black, inset: (x: 5pt, y: 4pt))

// Daftar bernomor: nomor menjorok 18pt, teks menggantung 36pt.
#set enum(indent: 18pt, body-indent: 15pt, spacing: 6pt)

// ---------- Sampul (tanpa nomor halaman) ----------
#page(numbering: none)[
  #set par(justify: false, first-line-indent: 0pt, leading: 10.6pt, spacing: 12pt)
  #align(center)[
    #text(size: 16pt, weight: "bold")[#judul]
    #v(50pt)
    #image("assets/logo.png", width: 35%)
    #v(24pt)
    #text(size: 14pt)[#upper(nama)] \
    #text(size: 14pt)[NIM: #nim]
    #v(60pt)
    #text(size: 14pt, weight: "bold")[
      DEPARTMENT OF INFORMATICS ENGINEERING \
      FACULTY OF SCIENCE AND TECHNOLOGY \
      UNIVERSITY OF DARUSSALAM GONTOR \
      #tahun
    ]
  ]
]

// ---------- Lembar pengesahan ----------
#page(numbering: "i", number-align: bottom + center)[
  #counter(page).update(1)
  #set par(justify: false, first-line-indent: 0pt, leading: 6pt, spacing: 14pt)
  #align(center)[#text(weight: "bold")[APPROVAL SHEET]]
  #v(20pt)
  #table(columns: (3.2cm, 0.3cm, 1fr), stroke: none, align: left,
    [Title], [:], [Mobile Edge-AI-Based Rice Kernel Quality Classification with Grad-CAM Explainability Audit and INT8 Quantization],
    [Name], [:], [Fatih Jawwad Al Mumtaz],
    [Student ID], [:], [432022611076],
    [Department], [:], [Informatics Engineering],
    [Faculty], [:], [Science and Technology, University of Darussalam Gontor],
  )
  #v(14pt)
  This thesis proposal is submitted for examination in the proposal
  seminar. Approval signatures are completed after the seminar and
  revision process, using the official study program form.
  #v(20pt)
  #grid(columns: (1fr, 1fr), column-gutter: 24pt, row-gutter: 36pt,
    [Supervisor, #v(48pt) #line(length: 90%) Name and academic title],
    [Head of Study Program, #v(48pt) #line(length: 90%) Name and academic title],
    [Proposal Seminar Lecturer, #v(48pt) #line(length: 90%) Name and academic title],
    [Directorate of Islamization of Knowledge, #v(48pt) #line(length: 90%) Name and academic title],
    [Examiner 1, #v(48pt) #line(length: 90%) Name and academic title],
    [Examiner 2, #v(48pt) #line(length: 90%) Name and academic title],
  )
  #v(24pt)
  Ponorogo, #box(width: 4cm, line(length: 100%))
]

// ---------- Daftar isi, tabel, gambar ----------
#judul-depan[TABLE OF CONTENTS]
#v(-8pt)
#outline(title: none, depth: 2)

#judul-depan[LIST OF TABLES]
#v(-8pt)
#outline(title: none, target: figure.where(kind: table))

#judul-depan[LIST OF FIGURES]
#v(-8pt)
#outline(title: none, target: figure.where(kind: image))

// ---------- Isi ----------
#pagebreak()
#set page(numbering: "1", number-align: bottom + center)
#counter(page).update(1)
#counter(heading).update(0)

#include "chapters/chapter-1.typ"
#include "chapters/chapter-2.typ"
#include "chapters/chapter-3.typ"

// ---------- Daftar pustaka Chicago footnote ----------
#judul-depan(outlined: true)[BIBLIOGRAPHY]
#v(8pt)
#set par(first-line-indent: 0pt, hanging-indent: 36pt, spacing: 23.5pt)
#bibliography("references.bib", title: none, style: "chicago-notes", full: true)

// ---------- Lampiran ----------
#pagebreak()
#counter(heading).update(0)
#include "chapters/appendix.typ"
