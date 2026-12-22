import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:image/image.dart' as img;
import 'package:onnxruntime/onnxruntime.dart';

import '../config/labels.dart';
import '../models/prediction.dart';

/// Inferensi offline ONNX Runtime Mobile.
///
/// Model-agnostik: ganti berkas assets/models/model.onnx dengan hasil ekspor
/// final (mis. CoordAtt-ReLU6 static INT8 atau varian KD) tanpa mengubah kode,
/// selama kontraknya sama: input float32 NCHW [1,3,224,224], output logits
/// [1,8] mengikuti urutan grainLabels.
///
/// Preprocessing mengikuti pipeline evaluasi ml/eval_rice.py:
/// Resize(224,224) lalu Normalize(mean=MEANS, std=STDS) dengan
/// MEANS=(0.308562,0.251994,0.187898)[::-1] dan
/// STDS=(0.240441,0.197289,0.149387)[::-1].
/// PERINGATAN: verifikasi urutan kanal (RGB vs BGR) terhadap pipeline
/// training sebelum uji kamera nyata; kesalahan urutan kanal adalah sumber
/// domain shift yang diam-diam menurunkan akurasi.
class InferenceService {
  static const String modelAsset = 'assets/models/model.onnx';
  static const int inputSize = 224;
  static const List<double> means = [0.187898, 0.251994, 0.308562];
  static const List<double> stds = [0.149387, 0.197289, 0.240441];

  OrtSession? _session;

  Future<void> load() async {
    if (_session != null) return;
    OrtEnv.instance.init();
    final options = OrtSessionOptions()
      ..setIntraOpNumThreads(4)
      ..setSessionGraphOptimizationLevel(GraphOptimizationLevel.ortEnableAll);
    _session = OrtSession.fromAsset(modelAsset, options);
  }

  Future<List<Prediction>> classify(File imageFile, {int topK = 3}) async {
    await load();
    final session = _session!;
    final stopwatch = Stopwatch()..start();

    final input = _preprocess(await imageFile.readAsBytes());
    final tensor = OrtValueTensor.createTensorWithDataList(
      input,
      [1, 3, inputSize, inputSize],
    );
    final runOptions = OrtRunOptions();
    final outputs = session.run(runOptions, {session.inputNames.first: tensor});
    final logits = (outputs.first!.value as List).first as List;

    tensor.release();
    runOptions.release();
    for (final output in outputs) {
      output?.release();
    }
    stopwatch.stop();

    final probabilities = _softmax(
      logits.map((value) => (value as num).toDouble()).toList(),
    );
    final ranked = List<int>.generate(probabilities.length, (i) => i)
      ..sort((a, b) => probabilities[b].compareTo(probabilities[a]));

    return ranked.take(topK).map((index) {
      return Prediction(
        label: grainLabels[index],
        probability: probabilities[index],
        latencyMs: stopwatch.elapsedMilliseconds,
      );
    }).toList();
  }

  Float32List _preprocess(Uint8List bytes) {
    final decoded = img.decodeImage(bytes);
    if (decoded == null) {
      throw const FormatException('Gambar tidak dapat dibaca.');
    }
    final resized = img.copyResize(
      decoded,
      width: inputSize,
      height: inputSize,
      interpolation: img.Interpolation.linear,
    );
    final data = Float32List(3 * inputSize * inputSize);
    var offset = 0;
    for (var channel = 0; channel < 3; channel++) {
      for (var y = 0; y < inputSize; y++) {
        for (var x = 0; x < inputSize; x++) {
          final pixel = resized.getPixel(x, y);
          final value = switch (channel) {
            0 => pixel.r,
            1 => pixel.g,
            _ => pixel.b,
          };
          data[offset++] = (value / 255.0 - means[channel]) / stds[channel];
        }
      }
    }
    return data;
  }

  List<double> _softmax(List<double> logits) {
    final maxLogit = logits.reduce(math.max);
    final exps = logits.map((v) => math.exp(v - maxLogit)).toList();
    final sum = exps.reduce((a, b) => a + b);
    return exps.map((v) => v / sum).toList();
  }

  void dispose() {
    _session?.release();
    _session = null;
  }
}
