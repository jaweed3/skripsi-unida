import '../config/labels.dart';

class Prediction {
  const Prediction({
    required this.label,
    required this.probability,
    required this.latencyMs,
  });

  final GrainLabel label;
  final double probability;
  final int latencyMs;

  String get probabilityPercent =>
      '${(probability * 100).toStringAsFixed(1)}%';
}
