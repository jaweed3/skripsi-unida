# Model ONNX

Taruh berkas model final di folder ini dengan nama persis:

```text
assets/models/model.onnx
```

Sumber model adalah hasil ekspor dari pc-putih, misalnya
`best_model_int8_static.onnx` dari varian yang akhirnya dipilih pembimbing
(CoordAtt-ReLU6 static INT8 atau varian knowledge distillation). Model final
belum dikunci, karena itu scaffold ini model-agnostik.

Kontrak model yang diharapkan aplikasi:

- Input float32 NCHW `[1, 3, 224, 224]`
- Output logits `[1, 8]`
- Urutan kelas sama dengan `lib/config/labels.dart` dan `CLASS_NAMES`
  di `ml/eval_rice.py`

Jangan commit berkas `.onnx` ke git. Berkas itu aset build lokal; catat
nama varian, tanggal ekspor, dan hash-nya di laporan pengujian.
