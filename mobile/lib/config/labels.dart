/// Delapan kelas GrainSet, urutan sama persis dengan CLASS_NAMES di
/// ml/eval_rice.py repo skripsi-unida. Urutan ini menentukan arti indeks
/// keluaran model; jangan diubah tanpa mengekspor ulang model.
class GrainLabel {
  const GrainLabel(this.code, this.nameId, this.sniIndikatif);

  final String code;
  final String nameId;

  /// Pemetaan INDIKATIF ke SNI 6128:2020, bukan penetapan mutu resmi.
  /// Tabel pemetaan final menunggu keputusan di naskah skripsi.
  final String sniIndikatif;
}

const List<GrainLabel> grainLabels = [
  GrainLabel('0_NOR', 'Normal', 'Indikatif: bulir utuh bermutu baik'),
  GrainLabel('1_F&S', 'Fusarium / kisut', 'Indikatif: butir rusak'),
  GrainLabel('2_SD', 'Berkecambah (sprouted)', 'Indikatif: butir rusak'),
  GrainLabel('3_MY', 'Berjamur (moldy)', 'Indikatif: butir rusak'),
  GrainLabel('4_AP', 'Dimakan hama', 'Indikatif: butir rusak'),
  GrainLabel('5_BN', 'Patah (broken)', 'Indikatif: butir patah'),
  GrainLabel('6_UN', 'Belum masak (unripe)', 'Indikatif: butir muda/kapur'),
  GrainLabel('7_IM', 'Kotoran (impurities)', 'Indikatif: benda asing/kotoran'),
];
