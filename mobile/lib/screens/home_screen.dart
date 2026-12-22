import 'dart:io';

import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';

import '../models/prediction.dart';
import '../services/inference_service.dart';

class HomeScreen extends StatefulWidget {
  const HomeScreen({super.key});

  @override
  State<HomeScreen> createState() => _HomeScreenState();
}

class _HomeScreenState extends State<HomeScreen> {
  final ImagePicker _picker = ImagePicker();
  final InferenceService _inference = InferenceService();

  File? _image;
  List<Prediction> _predictions = const [];
  bool _busy = false;
  String? _error;

  @override
  void dispose() {
    _inference.dispose();
    super.dispose();
  }

  Future<void> _pick(ImageSource source) async {
    final picked = await _picker.pickImage(source: source, imageQuality: 95);
    if (picked == null) return;
    setState(() {
      _image = File(picked.path);
      _busy = true;
      _error = null;
      _predictions = const [];
    });
    try {
      final results = await _inference.classify(_image!);
      if (!mounted) return;
      setState(() => _predictions = results);
    } catch (error) {
      if (!mounted) return;
      setState(() => _error = 'Inferensi gagal: $error');
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: const Text('Mutu Bulir Padi')),
      body: ListView(
        padding: const EdgeInsets.all(16),
        children: [
          if (_image != null)
            ClipRRect(
              borderRadius: BorderRadius.circular(12),
              child: Image.file(_image!, height: 280, fit: BoxFit.cover),
            )
          else
            const SizedBox(
              height: 280,
              child: Center(
                child: Text('Pilih foto bulir padi dari kamera atau galeri.'),
              ),
            ),
          const SizedBox(height: 16),
          Row(
            children: [
              Expanded(
                child: FilledButton.icon(
                  onPressed: _busy ? null : () => _pick(ImageSource.camera),
                  icon: const Icon(Icons.photo_camera),
                  label: const Text('Kamera'),
                ),
              ),
              const SizedBox(width: 12),
              Expanded(
                child: OutlinedButton.icon(
                  onPressed: _busy ? null : () => _pick(ImageSource.gallery),
                  icon: const Icon(Icons.photo_library),
                  label: const Text('Galeri'),
                ),
              ),
            ],
          ),
          const SizedBox(height: 24),
          if (_busy) const Center(child: CircularProgressIndicator()),
          if (_error != null)
            Text(_error!, style: TextStyle(color: Theme.of(context).colorScheme.error)),
          for (final prediction in _predictions)
            Card(
              child: ListTile(
                title: Text(prediction.label.nameId),
                subtitle: Text(
                  '${prediction.label.code} - ${prediction.label.sniIndikatif}',
                ),
                trailing: Text(prediction.probabilityPercent),
              ),
            ),
          if (_predictions.isNotEmpty) ...[
            const SizedBox(height: 8),
            Text(
              'Latensi inferensi: ${_predictions.first.latencyMs} ms. '
              'Pemetaan SNI bersifat indikatif, bukan penetapan mutu resmi.',
              style: Theme.of(context).textTheme.bodySmall,
            ),
          ],
        ],
      ),
    );
  }
}
