#heading(level: 1, numbering: none, outlined: true)[APPENDIX: PRELIMINARY STUDY RESULTS]
This appendix summarizes the author's preliminary experiments. They
establish feasibility for the proposed research. They are not final
results: variants were compared on the test set, training used a single
seed, latency was measured on a desktop CPU, temperature scaling has not
yet been applied, and no phone photograph test has been conducted. The
mitigations are described in Sections~3.6 and 3.7.

#heading(level: 2, numbering: none)[Classification, Calibration, and
Explanation Audit]
<classification-calibration-and-explanation-audit>
All MobileNetV4-Small variants were trained with domain-safe
augmentation, square-root class weights, label smoothing 0.05, at most
20 epochs, and early stopping patience of 7. Classification figures use
the 3,100-image test set. Grad-CAM figures use 400 stratified samples
and explain the ground-truth class. ECE uses 15 equal-width confidence
bins and is reported before temperature scaling.

#block[
#figure(
  align(center)[#table(
    columns: 8,
    align: (left,right,right,right,right,right,right,right,),
    table.header([#strong[Variant]], [#strong[Param.
      (M)]], [#strong[Acc. (%)]], [#strong[Macro F1
      (%)]], [#strong[PR-AUC (%)]], [#strong[ECE
      (%)]], [#strong[Del./Ins. AUC]], [#strong[Inside (%)]],),
    table.hline(),
    [Baseline+DomainAug], [2.503], [96.45], [94.97], [98.39], [9.434], [0.6577/0.7431], [56.97],
    [CoordAtt
    (Ref)], [2.592], [98.03], [96.82], [98.68], [10.091], [0.4560/0.7990], [57.25],
    [CBAM], [2.619], [96.81], [95.51], [98.15], [9.394], [0.5931/0.8153], [56.34],
    [SimAM], [2.503], [98.10], [96.88], [99.25], [10.155], [0.5344/0.8098], [59.23],
    [CoordAtt
    (ReLU6)], [2.592], [98.48], [97.41], [98.75], [10.497], [0.6006/0.7226], [56.32],
    [MultiStage
    CoordAtt], [2.594], [98.00], [96.92], [98.81], [10.238], [0.5293/0.8080], [58.44],
    [Compact
    GeM], [1.637], [97.87], [96.47], [99.09], [11.181], [0.4916/0.8076], [65.01],
    [Compact
    CoordAtt], [1.725], [97.61], [96.40], [98.58], [10.624], [0.4527/0.8338], [60.94],
    [CoordAtt +
    KD], [2.592], [97.16], [95.56], [99.28], [0.819], [0.6172/0.8197], [58.32],
  )]
  , caption: [Preliminary classification, calibration, and Grad-CAM
  results. Lower Deletion AUC and ECE are better. Higher macro F1,
  PR-AUC, Insertion AUC, and Inside-Kernel ratio are better.]
  , kind: table
  )
 <tab:preliminary-classification>
]
#heading(level: 2, numbering: none)[INT8 Quantization Audit]
<int8-quantization-audit>
Static INT8 uses calibrated QDQ quantization with 200 calibration images
from the training data. Dynamic INT8 uses ONNX Runtime dynamic
quantization. Desktop latency uses ONNX Runtime with four intra-operator
threads and excludes image loading and preprocessing. Agreement is the
percentage of INT8 predictions matching the FP32 model. The retention
gate is a static INT8 macro F1 drop of at most 1.0 point from FP32.

#block[
#figure(
  align(center)[#table(
    columns: 7,
    align: (left,right,right,right,right,right,right,),
    table.header([#strong[Variant]], [#strong[Dynamic Acc.
      (%)]], [#strong[Static Acc./F1 (%)]], [#strong[F1
      Drop]], [#strong[Size (MB)]], [#strong[Agreement
      (%)]], [#strong[Gate]],),
    table.hline(),
    [Baseline+DomainAug], [68.65], [95.32/93.87], [1.10], [2.67], [98.26], [Fail],
    [CoordAtt
    (Ref)], [6.45], [96.45/94.87], [1.95], [2.79], [98.03], [Fail],
    [CBAM], [30.52], [92.68/92.10], [3.41], [2.79], [95.42], [Fail],
    [SimAM], [10.00], [97.55/96.05], [0.83], [2.67], [98.71], [Pass\*],
    [CoordAtt
    (ReLU6)], [39.13], [98.29/96.99], [0.42], [2.79], [99.32], [Pass\*],
    [MultiStage
    CoordAtt], [17.84], [70.10/80.17], [16.75], [2.81], [71.19], [Fail],
    [Compact
    GeM], [85.84], [96.58/94.76], [1.71], [1.83], [97.87], [Fail],
    [Compact
    CoordAtt], [82.48], [96.48/95.14], [1.26], [1.95], [98.39], [Fail],
    [CoordAtt +
    KD], [--], [95.58/93.57], [1.99], [2.79], [98.06], [Fail],
  )]
  , caption: [Preliminary INT8 quantization audit. Only SimAM and
  CoordAtt (ReLU6) pass the preliminary retention and size gates. Phone
  latency has not been measured.]
  , kind: table
  )
 <tab:preliminary-int8>
]
Passes the preliminary retention and size gates only. The phone latency
gate is untested.

Four findings shape the proposed research. First, CoordAtt with ReLU6
inside the attention module retained performance best under static INT8.
Accuracy fell by 0.19 points, from 98.48% to 98.29%, and macro F1 fell
by 0.42 points. The Hardswish CoordAtt reference lost 1.95 macro F1
points, and the multi-stage Hardswish variant collapsed to 70.10%
accuracy. Dynamic INT8 was worse still. CoordAtt fell to 6.45% accuracy,
and even CoordAtt (ReLU6) reached only 39.13%. Dynamic INT8 desktop
latency was also much higher than FP32 latency in the preliminary audit,
around 16 ms per image for attention variants. This pattern may reflect
operator fallback or quantization configuration. It will not be reported
as a pure activation effect until the operator audit in Section 3.5.4 is
complete.

Second, activation alone does not explain retention. SimAM uses sigmoid
gating and passed the preliminary retention gate. CBAM uses ReLU in its
channel MLP and failed by a wide margin. Attention type, position, and
graph structure are confounded with activation choice.

Third, the compact variants traded accuracy and INT8 retention for
smaller files and stronger explanation focus. Compact GeM reached a
65.01% Inside-Kernel ratio at 1.83 MB. Compact CoordAtt reached the best
Deletion AUC (0.4527) and Insertion AUC (0.8338) at 1.95 MB. Both failed
the preliminary retention gate, so explanation focus alone does not make
them deployment-ready.

Fourth, knowledge distillation bought calibration at a cost. ECE fell to
0.819%, compared with about 9% to 11% for label-smoothed non-distilled
variants. Accuracy, macro F1, and static INT8 retention were worse than
CoordAtt (Ref). Explanation evidence was mixed: Insertion AUC and
Inside-Kernel ratio improved slightly, while Deletion AUC worsened from
0.4560 to 0.6172. Temperature scaling must therefore be tested before
distillation is chosen for calibration.

One bookkeeping discrepancy must be resolved before final reporting. Two
result files record Compact CoordAtt FP32 performance as 97.61% accuracy
and 96.40% macro F1 in one file and 97.65% and 96.43% in another. That
suggests two checkpoints were evaluated. The tables above use the first
pair. The final thesis will report only the checkpoint that can be
traced to a single configuration.

#figure([
    align(center)[#table(
      columns: 4,
      align: (center,center,center,center,),
      [], [], [], [],
    )]

  #box(image("../assets/sample_0_0_NOR_0.png", width: 96.0%))
  #box(image("../assets/sample_3_3_MY_0.png", width: 96.0%))],
  caption: [
    Preliminary Grad-CAM comparison on two test samples. Columns show
    the original two-view kernel, Swin-Tiny, SE-ResNet50, and
    MobileNetV4-Small. Top: a Normal kernel misclassified by SE-ResNet50
    and MobileNetV4-Small. Bottom: a Moldy kernel misclassified by
    Swin-Tiny as Broken. The failure pattern differs by architecture,
    which motivates the quantitative faithfulness audit.
  ]
)
<fig:gradcam-preliminary>
