= INTRODUCTION
<introduction>
== Background of the Study
<background-of-the-study>
Rice is the staple food of most Indonesians, so its quality affects food
security, fair pricing, and safe consumption. In Indonesia, milled rice
quality is regulated by SNI 6128:2020. SNI stands for #emph[Standar
Nasional Indonesia] (Indonesian National Standard), and the standard is
issued by the National Standardization Agency. @bsn2020sni In practice,
quality assessment at small rice mills and local warehouses still relies
heavily on human visual inspection. That process can be slow and
subjective. When the same harvest receives different judgments from
different inspectors, pricing becomes less consistent and less
transparent.

Computer vision and deep learning offer a way to make this inspection
more repeatable. Fan et al. @fan2023grainset built GrainSet, a database
of more than 350,000 single-kernel images of four cereals. Its rice
subset contains about 31,000 images in eight classes, of which 30,962
appear in the official split files used in this research: Normal,
Fusarium and Shriveled, Sprouted, Moldy, Attacked by Pests, Broken,
Unripe, and Impurities. Each processed GrainSet image presents aligned
upper and lower views of one kernel, captured with a custom-built
imaging device. The rice kernels came from China and Cambodia, so
transfer to Indonesian varieties cannot be assumed. Fan et al. report
that the deposited database uses a Creative Commons Attribution 4.0
license, while the project page states a non-commercial share-alike
license. This research therefore treats GrainSet as academic research
data and will not claim commercial rights until that discrepancy is
resolved with the dataset provider. @fan2023grainset

The GrainSet reference model, a ResNet-50 with a Squeeze-and-Excitation
module, reached 95.7% accuracy and a 91.9% F1-score on the rice subset
under a whole-set setting. @fan2023grainset F1-score balances precision
and recall. Macro F1 averages the F1-score of every class with equal
weight, which matters here because the Normal class dominates the
dataset. Other studies confirm that image-based rice inspection is
feasible, both with high-magnification industrial
images @bhupendra2022damage and with ordinary cell phone
photographs. @saeedi2024cellphone A recent Indonesian study on the same
GrainSet rice subset also showed that class imbalance handling matters.
With weighted sampling and augmentation, a ResNet50 reached 98.87%
accuracy and a macro F1-score of 0.9799. Its data split differs from the
official GrainSet split used in this proposal, so the numbers are not
directly comparable. @anhar2026grain

A gap remains between laboratory results and field use. First, reference
models are large. In the author's preliminary test
(Table @tab:pendahuluan), SE-ResNet50 has 26.10 million parameters and a
97.67 MB model file, while MobileNetV4-Small has 2.503 million
parameters and a 9.52 MB file. File size and parameter count, not
desktop latency, are the defensible reasons to prefer a lightweight
model for a phone application. Second, rural mills do not always have a
stable internet connection, so cloud inference is not a dependable
option. Third, GrainSet images were captured with a custom device under
controlled conditions, whereas field users will take photographs with a
phone camera. Lightweight architectures such as
MobileNetV4,@qin2024mobilenetv4 EfficientNet,@tan2019efficientnet and
MobileNetV3,@howard2019mobilenetv3 combined with INT8 quantization,
meaning the representation of weights and activations as 8-bit
integers,@jacob2018quantization make on-device inference, often called
Edge AI, a relevant direction. ONNX, the Open Neural Network Exchange
format, is used as the common model format for the desktop audit and the
Android application.

The author's preliminary study used the official 3,100-image GrainSet
rice test set. MobileNetV4-Small reached 95.23% accuracy and 92.19%
macro F1, about 1.2 accuracy points below SE-ResNet50 at 96.42%, with
roughly one tenth of the parameters. Dynamic INT8 quantization shrank
the domain-augmented MobileNetV4-Small baseline from 9.52 MB to 2.52 MB,
but its accuracy fell from 96.45% to 68.65%. Calibrated static INT8
produced a 2.67 MB file at 95.32% accuracy. File size alone therefore
does not make a model deployable. the Appendix reports the
full preliminary ablation, including attention variants and knowledge
distillation. Those results establish feasibility. They are not final
results, and the final model has not been locked.

#block[
#figure(
  align(center)[#table(
    columns: 6,
    align: (left,center,center,center,center,center,),
    table.header([#strong[Model]], [#strong[Param. (M)]], [#strong[FP32
      (MB)]], [#strong[Acc. (%)]], [#strong[Macro F1
      (%)]], [#strong[Desktop Lat. (ms)]],),
    table.hline(),
    [SE-ResNet50
    (reference)], [26.100], [97.67], [96.42], [94.48], [404.0],
    [Swin-Tiny], [27.530], [107.65], [95.16], [92.43], [51.8],
    [EfficientNet-B0], [4.020], [15.30], [95.71], [93.00], [4.7],
    [MobileNetV4-Small], [2.503], [9.52], [95.23], [92.19], [1.7],
    [MobileNetV3-Large], [4.210], [16.06], [95.03], [92.55], [3.1],
  )]
  , caption: [Preliminary baseline results on the 3,100-image GrainSet
  rice test set. Desktop latency is reported for completeness and is not
  used as evidence of phone performance. The unusually high SE-ResNet50
  desktop latency may reflect operator or threading behavior and will be
  investigated rather than treated as an architecture property.]
  , kind: table
  )
 <tab:pendahuluan>
]
Accuracy alone is not enough. The test set contains 2,000 Normal images,
150 images in each of six defect classes, and 200 Impurities images.
Macro F1 is therefore the primary classification metric. The research
also reports macro PR-AUC, the area under the precision-recall curve
averaged over classes, and ECE, the Expected Calibration Error, which
measures whether stated confidence matches observed correctness. Users
and examiners also need to know whether the model attends to the kernel
rather than the background. Grad-CAM, or Gradient-weighted Class
Activation Mapping,@selvaraju2017gradcam visualizes the image regions
that influence a model decision. It has also been used with a Swin
Transformer for grain counting. @chen2026swin In a preliminary check of
16 samples, two per class, SE-ResNet50, Swin-Tiny, and MobileNetV4-Small
each classified 15 samples correctly. Their failure pattern differed:
SE-ResNet50 and MobileNetV4-Small missed the same Normal sample, while
Swin-Tiny missed a Moldy sample. Similar accuracy can therefore hide
different behavior. This proposal audits explanations quantitatively
through Deletion AUC, Insertion AUC, and the Inside-Kernel Energy Ratio
instead of relying on heatmap images alone.

From an Islamic perspective, objective quality assessment is consistent
with the prohibition of fraud in measure and weight in Surah
Al-Mutaffifin \[83\]: 1--3 and with the command to consume what is
lawful and good, or #emph[halal] and #emph[tayyib], in Surah Al-Baqarah
\[2\]: 168. @kemenag2019quran A repeatable inspection aid can support
protection of farmers' property (#emph[hifz al-mal]) and consumers'
health (#emph[hifz al-nafs]), especially because moldy kernels may be
unsafe. This value basis is developed further in Section 2.1.8.

The status of the work must be stated plainly. The preliminary baseline
comparison, architecture ablation, quantitative Grad-CAM audit, dynamic
and static INT8 audit, and knowledge distillation experiment have
already been completed as feasibility studies. The research proposed
here is the confirmatory and deployment part: retraining finalists with
multiple seeds, selecting the final model with validation-based
criteria, checking whether the quantization collapse is an operator
artifact, applying temperature scaling for calibration, building the
offline Kotlin Android application, and testing it on independently
labeled phone photographs. The topic is aligned with the supervisor's
research program on rice kernel quality. The author's thesis scope is
the lightweight model audit and the mobile application. No grant name,
funding claim, or detection task is claimed in this proposal.

== Problem Statement
<problem-statement>
Based on the background above, the research problems are formulated as
follows:

#block[
Which MobileNetV4-Small configuration, among domain-safe augmentation
(mild geometric and lighting variation that preserves kernel color
cues), square-root class weighting, attention modules, head
simplification, and knowledge distillation from Swin-Tiny, performs best
against SE-ResNet50, Swin-Tiny, EfficientNet-B0, and MobileNetV3-Large
on the imbalanced eight-class GrainSet rice subset when judged by macro
F1, macro PR-AUC, and calibrated ECE?

How faithful are the Grad-CAM explanations of each architecture and
MobileNetV4-Small variant when measured through Deletion AUC, Insertion
AUC, and the Inside-Kernel Energy Ratio, and are the differences large
enough to matter for model selection?

How do dynamic INT8 and calibrated static INT8 post-training
quantization affect file size, latency, and performance retention, and
how much of the observed collapse is explained by the activation inside
the attention module rather than by operator fallback or quantization
configuration?

Can the selected static INT8 model run offline in a Kotlin Android
application with 95th-percentile inference latency below 200 ms per
kernel on the target phone, and how much accuracy is lost when GrainSet
two-view scanner images are replaced by independently labeled two-side
phone photographs?

]
== Research Objectives
<research-objectives>
The objectives of this research are as follows:

#block[
To compare MobileNetV4-Small configurations against SE-ResNet50,
Swin-Tiny, EfficientNet-B0, and MobileNetV3-Large on GrainSet using
macro F1, macro PR-AUC, and ECE after validation-fitted temperature
scaling.

To analyze Grad-CAM explanation faithfulness visually and quantitatively
with Deletion AUC, Insertion AUC, and the Inside-Kernel Energy Ratio,
including paired uncertainty estimates.

To audit dynamic INT8 and calibrated static INT8 quantization, including
file size, desktop and phone latency, performance retention, prediction
agreement, and operator-level causes of collapse.

To implement an offline Kotlin Android application using the selected
static INT8 model and to measure its latency, capture burden, and
accuracy drop on independently labeled phone photographs.

]
== Scope and Limitations
<scope-and-limitations>
To keep the research focused, its scope is limited as follows:

#block[
Training and testing use the rice subset of GrainSet, with 30,962 images
in the official split files and eight classes. Phone photographs are
collected only for robustness testing and are never used for training.

The baseline comparison covers five architectures: SE-ResNet50,
Swin-Tiny, EfficientNet-B0, MobileNetV3-Large, and MobileNetV4-Small.
The ablation study covers eight MobileNetV4-Small training
configurations, including the domain-augmented baseline. Knowledge
distillation is a ninth MobileNetV4-Small training configuration.

Compression is limited to INT8 post-training quantization and knowledge
distillation. Quantization-aware training and pruning are not covered.
Temperature scaling is used only to calibrate confidence; it does not
change predicted classes.

The primary test device is the author's Infinix NOTE 40. The minimum
target is an ARM64 Android device with at least 3 GB of RAM running
Android 10 or newer. Desktop CPU latency is not claimed as phone
latency.

The application output is a kernel class, calibrated confidence, and a
count-based session composition with indicative SNI-related parameter
estimates. It does not output an official Premium, Medium I, or Medium
II grade and does not replace laboratory testing for trade or
certification.

The model classifies one kernel at a time from paired photographs of its
two sides. Detection and counting of many overlapping kernels in one
pile photograph are outside the scope. Because a meaningful composition
requires many kernels, capture time is measured as part of the field
test. The prototype is not claimed to be practical for routine grading
until that burden is known.

Grad-CAM is an offline audit tool for the researcher and supervisor. It
is not shown to farmers in the primary application, because a heatmap
can look convincing without proving that the prediction is correct.

]
== Significance of the Research
<significance-of-the-research>
This research is expected to provide the following benefits:

#block[
For the student: documented competence in the parts of Edge AI that are
usually hidden by a single accuracy number, namely imbalance handling,
calibration, explanation faithfulness, quantization failure analysis,
and on-device measurement.

For the university: a reproducible Indonesian case study of lightweight
computer vision for food quality, including local field photographs,
labeling protocol, and an explicit Islamic value framework for honest
measurement.

For society: evidence about whether an offline phone tool could
eventually support more consistent rice quality inspection. This is a
potential benefit, not a promised service, because user testing with
farmers and mill operators is outside the present scope.

For other researchers: comparative data on architectures, Grad-CAM
faithfulness, calibration, and quantization behavior on a real Android
device, which can be extended to Indonesian local rice varieties and
multi-kernel detection.

]
