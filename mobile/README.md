# Aplikasi Mobile Skripsi: Mutu Bulir Padi

Scaffold aplikasi Android **offline on-device inference** berbasis Flutter +
ONNX Runtime Mobile untuk klasifikasi mutu bulir padi 8 kelas GrainSet, dengan
pemetaan **indikatif** ke standar mutu SNI 6128:2020.

Status: scaffold awal, **belum teruji di perangkat**. Model final belum
dikunci pembimbing, jadi aplikasi ini model-agnostik: berkas ONNX di aset
bisa diganti tanpa mengubah kode selama kontrak input/output sama.

## Struktur

```text
mobile/
├── pubspec.yaml
├── lib/
│   ├── main.dart
│   ├── config/labels.dart          # 8 kelas GrainSet + label SNI indikatif
│   ├── models/prediction.dart
│   ├── screens/home_screen.dart    # kamera/galeri, hasil, probabilitas
│   └── services/inference_service.dart
├── assets/models/                  # taruh model.onnx di sini (tidak di-commit)
└── android/app/src/main/AndroidManifest.xml
```

## Menyiapkan proyek

Scaffold ini hanya berisi kode Dart, konfigurasi, dan manifest. Folder
platform Flutter belum lengkap. Dari folder `mobile/` jalankan:

```bash
flutter create . --project-name skripsi_unida_mobile --org id.ac.unida
flutter pub get
```

Perintah `flutter create .` melengkapi folder `android/`, `ios/`, dan berkas
platform lain. Periksa diff-nya sebelum commit, terutama agar
`AndroidManifest.xml` dan `pubspec.yaml` dari scaffold ini tidak tertimpa
tanpa sengaja. Izin kamera sudah dinyatakan di manifest scaffold.

## Menaruh model

Ekspor model final dari pc-putih, lalu salin sebagai:

```text
assets/models/model.onnx
```

Detail kontrak model ada di `assets/models/README.md`. Jangan commit berkas
`.onnx`; catat varian, tanggal ekspor, dan hash model pada laporan pengujian.

## Menjalankan

```bash
flutter pub get
flutter run
```

Ambil foto bulir dari kamera atau pilih dari galeri. Aplikasi menampilkan
tiga prediksi teratas, probabilitas, label SNI indikatif, dan latensi
inferensi di perangkat.

## Preprocessing

`InferenceService` mengikuti pipeline evaluasi `ml/eval_rice.py`: resize
224x224 lalu normalisasi mean/std yang sama. Urutan kanal RGB/BGR wajib
diverifikasi terhadap pipeline training sebelum hasil uji kamera nyata
dipakai sebagai bukti skripsi.

## Uji kamera nyata

Ambil 20-50 foto bulir beras dengan kamera HP pada pencahayaan dan alas
non-scanner, jalankan aplikasi, dan catat prediksi, probabilitas, latensi,
serta kondisi foto. Ini pengujian domain shift yang belum terbukti dari
dataset GrainSet saja.

## Keterbatasan

- Belum teruji di perangkat Android nyata.
- Model final belum dipilih; angka akurasi eksperimen tidak otomatis berlaku
  untuk foto kamera HP.
- Pemetaan SNI 6128:2020 bersifat indikatif, bukan penetapan mutu resmi.
- Belum ada riwayat hasil, Grad-CAM di aplikasi, atau mode tumpukan beras.
