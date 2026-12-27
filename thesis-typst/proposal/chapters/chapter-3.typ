= RESEARCH METHODOLOGY
<research-methodology>
== Type and Approach of the Research
<type-and-approach-of-the-research>
The research combines controlled model experiments with Android software
development. Preliminary experiments have already established
feasibility and are reported in Chapter 1 and the Appendix.
The proposed work confirms or rejects the hypotheses in Section 2.4
under stricter conditions: multiple seeds, validation-based finalist
selection, temperature scaling, operator-level quantization audit, and
independently labeled phone photographs. No preliminary number is
presented as a final result.

== Research Object
<research-object>
The research object is the quality class of a single milled rice kernel
as seen in a two-view image. The classes are the eight GrainSet rice
classes: Normal, Fusarium and Shriveled, Sprouted, Moldy, Attacked by
Pests, Broken, Unripe, and Impurities. @fan2023grainset
Figure @fig:classes shows one example of each class. Each example
contains aligned upper and lower views of the same kernel, as produced
by the GrainSet imaging device. The object is deliberately limited to
single kernels because the training data, explanation audit, and
indicative composition output are defined at kernel level. A pile of
overlapping kernels is a detection problem and is outside the scope
stated in Section 1.4.

#figure([
    align(center)[#table(
      columns: 4,
      align: (center,center,center,center,),
      [#box(image("../assets/sample_0_0_NOR_0.png", width: 21.0%))], [#box(image("../assets/sample_1_1_F_S_0.png", width: 21.0%))], [#box(image("../assets/sample_2_2_SD_0.png", width: 21.0%))], [#box(image("../assets/sample_3_3_MY_0.png", width: 21.0%))],
      [Normal], [Fusarium & Shriveled], [Sprouted], [Moldy],
      [#box(image("../assets/sample_4_4_AP_0.png", width: 21.0%))], [#box(image("../assets/sample_5_5_BN_0.png", width: 21.0%))], [#box(image("../assets/sample_6_6_UN_0.png", width: 21.0%))], [#box(image("../assets/sample_7_7_IM_0.png", width: 21.0%))],
      [Attacked by Pests], [Broken], [Unripe], [Impurities],
    )]

  ],
  caption: [
    One two-view example from each GrainSet rice class. Each panel shows
    aligned upper and lower views of one kernel.
  ]
)
<fig:classes>

== Data Sources and Data Collection
<data-sources-and-data-collection>
The main data source is the rice subset of the public GrainSet
dataset. @fan2023grainset The official split files used here contain
30,962 images: 24,767 training images, 3,095 validation images, and
3,100 test images. Table @tab:class-distribution gives the class
distribution. Training data are used for weight updates, class weight
computation, and INT8 calibration sampling. Validation data are used for
checkpoint selection, finalist selection, and temperature fitting. Test
data are reserved for final reporting after the finalist and selection
rule are frozen. The preliminary study already used the test set to
compare variants, so residual selection bias cannot be erased. It is
stated as a limitation, and confirmatory selection will not use test
metrics.

#block[
#figure(
  align(center)[#table(
    columns: 5,
    align: (left,right,right,right,right,),
    table.header([#strong[Class]], [#strong[Training]], [#strong[Validation]], [#strong[Test]], [#strong[Total]],),
    table.hline(),
    [Normal], [15,980], [2,020], [2,000], [20,000],
    [Fusarium and Shriveled], [1,191], [145], [150], [1,486],
    [Sprouted], [1,194], [156], [150], [1,500],
    [Moldy], [1,223], [127], [150], [1,500],
    [Attacked by Pests], [1,208], [142], [150], [1,500],
    [Broken], [1,198], [143], [150], [1,491],
    [Unripe], [1,185], [150], [150], [1,485],
    [Impurities], [1,588], [212], [200], [2,000],
    [#strong[Total]], [#strong[24,767]], [#strong[3,095]], [#strong[3,100]], [#strong[30,962]],
  )]
  , caption: [Class distribution in the GrainSet rice split files used
  in this research]
  , kind: table
  )
 <tab:class-distribution>
]
The field test uses phone photographs of Indonesian rice kernels. The
target is 240 kernels, 30 per class, with 160 kernels, 20 per class, as
the minimum for the primary overall accuracy estimate. At 240 kernels,
the worst-case 95% interval for overall accuracy is about
$plus.minus$6.3 percentage points. Per-class field results remain
exploratory because 30 kernels per class give a worst-case interval of
about $plus.minus$18 points. If a defect class cannot be obtained in
sufficient numbers, the obtained count is reported and no balanced field
claim is made.

Each kernel is photographed on both sides. The application composes the
two photographs into one two-view image that resembles the GrainSet
input format. A one-side classification is also recorded as a secondary
sensitivity check. Kernels are placed one at a time on a plain
contrasting surface, fill most of the frame, and are photographed under
daylight or ordinary room light without flash where possible. Device
model, Android version, lighting, background, rice source, and capture
time are recorded. No field photograph is used for training, temperature
fitting, or INT8 calibration.

Field labels are not assigned by the author alone. A written labeling
guide is prepared from GrainSet class examples and SNI definitions
before collection. Two raters label every kernel independently, without
seeing model output or each other's labels. The second rater is a
trained student, lecturer, or experienced mill operator, depending on
availability, and the rater's role is reported. Disagreements are
adjudicated by the supervisor or another qualified reviewer. Cohen's
kappa is reported for rater agreement. Kernels that remain unresolved
are excluded from the primary accuracy denominator, counted separately,
and shown as failure cases. Labels are finalized before inference
results are unblinded.

== Tools and Materials
<tools-and-materials>
The materials are the GrainSet rice subset, Indonesian rice kernels for
phone photographs, the labeling guide, and the SNI 6128:2020 standard
document for the indicative mapping. @bsn2020sni The tools are a GPU
training computer, Python with PyTorch for training and Grad-CAM
analysis, ONNX export with opset 14, ONNX Runtime for quantization and
latency measurement,@onnxruntimequantization and the author's Infinix
NOTE 40 as the primary Android test device. The minimum target is ARM64,
Android 10 or newer, and at least 3 GB of RAM.

The application is developed natively in Kotlin with ONNX Runtime
Mobile. Native development keeps camera capture, two-view composition,
preprocessing, inference, and result display under direct control. ONNX
Runtime is used because the same graph is audited on desktop and
deployed on Android. The CPU execution provider is the primary phone
configuration for the quantized model, following official mobile
guidance. @onnxruntimemobile NNAPI and XNNPACK are secondary
configurations only, with operator partitioning and accuracy reported if
they are tested. Experiment configurations, seeds, package versions,
checkpoints, and metric outputs are stored with the research code so
that every reported number can be traced to a configuration and result
file.

== Research Stages
<research-stages>
The research has five stages. Stage 1 establishes the baseline
comparison. Stage 2 defines the training recipe. Stage 3 modifies the
architecture. Stage 4 audits quantization. Stage 5 builds and
field-tests the application. Preliminary versions of Stages 1 to 4 are
complete. The proposed work repeats the decisive parts under
confirmatory conditions and completes Stage 5.

=== Stage 1: Baseline Evaluation and Quantitative XAI
<stage-1-baseline-evaluation-and-quantitative-xai>
The heavy reference models, SE-ResNet50 and Swin-Tiny, are compared with
MobileNetV4-Small, EfficientNet-B0, and MobileNetV3-Large. Preliminary
training recipes were not identical across architectures, so the
baseline table is a system-level comparison, not a pure architecture
effect. The domain-augmented MobileNetV4-Small baseline is the control
for architecture modification because it shares the Stage 2 recipe.

The preliminary quantitative XAI audit used 400 stratified test samples,
50 images per class, with the same samples for every model. For
confirmatory finalist selection, the same protocol is repeated on 400
stratified validation samples so that test explanations do not influence
the choice. Grad-CAM target layers are fixed before analysis: the last
block of SE-ResNet50 layer 4, the final Swin-Tiny block normalization
layer with tokens reshaped to $7 times 7$, the MobileNetV4 attention
module output for attention variants, the EfficientNet-B0 head
convolution, and the last MobileNetV3-Large block. The explained class
is the ground-truth class, matching the preliminary audit.
Predicted-class explanations for errors are shown qualitatively.

Deletion and Insertion use 20 steps. Pixels are ordered by descending
Grad-CAM value. Deletion replaces the highest-ranked pixels with a
Gaussian-blurred version of the same image, using a $31 times 31$
kernel. Insertion starts from the blurred image and reveals the
highest-ranked original pixels. The tracked score is the ground-truth
class probability. Inside-Kernel Energy Ratio uses an Otsu threshold
mask after Gaussian blur and morphological closing. Mask area fraction,
mask failure cases, and two baselines, a uniform heatmap and a center
Gaussian heatmap, are reported so that a high ratio is not confused with
a large mask or a centered kernel.

=== Stage 2: Domain-Safe Augmentation and Class Imbalance Handling
<stage-2-domain-safe-augmentation-and-class-imbalance-handling>
All MobileNetV4-Small variants use $224 times 224$ inputs. Images are
read in BGR channel order to match the preliminary pipeline.
Normalization means are $\( 0.187898 \, 0.251994 \, 0.308562 \)$ and
standard deviations are $\( 0.149387 \, 0.197289 \, 0.240441 \)$ in BGR
order. The Android preprocessing must reproduce the same resize, channel
order, and normalization. A desktop-to-phone preprocessing parity test
is required before field accuracy is interpreted.

Domain-safe augmentation is fixed as follows: RandomRotate90 with
probability 0.5, horizontal flip with probability 0.5, vertical flip
with probability 0.5, ShiftScaleRotate with shift limit 0.05, scale
limit 0.10, rotation limit $30^compose$, constant border, and
probability 0.5, RandomBrightnessContrast with brightness and contrast
limits of 0.12 and probability 0.4, and CoarseDropout with at most four
$16 times 16$ holes and probability 0.25. Extreme color distortion such
as RGBShift is not used because it can destroy color features that
define the Unripe and Moldy classes.

Class weights are square-root inverse frequency weights computed from
the training split:
$ w_c = frac(sqrt(N \/ n_c), 1 / C sum_(j = 1)^C sqrt(N \/ n_j)) \, $
where $N$ is the number of training images and $n_c$ is the count for
class $c$. The loss is weighted cross-entropy with label smoothing 0.05.
Models start from ImageNet-pretrained timm weights where available.
Training uses AdamW with learning rate $5 times 10^(- 4)$, weight decay
$10^(- 4)$, batch size 64, cosine annealing to $10^(- 6)$, at most 20
epochs for ablation variants, and early stopping patience of 7 epochs by
validation macro F1. Finalists are retrained with at least three seeds.
The seed values, data order, augmentation randomness, and checkpoint
epoch are recorded for every run.

=== Stage 3: Architecture Ablation and Knowledge Distillation
<stage-3-architecture-ablation-and-knowledge-distillation>
The ablation study contains eight MobileNetV4-Small training
configurations (Table @tab:ablation-plan). All variants use the Stage 2
recipe. The activation column names only the activation inside the
attention module or compact head. It does not mean that the whole
MobileNetV4 backbone activation was replaced.

#block[
Attention mechanism: CoordAtt with Hardswish inside the module, CBAM,
and parameter-free SimAM are compared at the final $960 times 7 times 7$
feature map.

Attention position and internal activation: CoordAtt is inserted at two
stages ($14 times 14$ and $7 times 7$), and a ReLU6 variant replaces
Hardswish only inside CoordAtt.

Head compression and GeM pooling: the classification head is reduced
from 1,280 channels to 384 channels with GeM pooling. Compact GeM
contains SimAM. Compact CoordAtt contains CoordAtt with ReLU6 inside the
module. A no-attention compact control is added in the confirmatory
stage.

Knowledge distillation: soft logits are transferred from the frozen
Swin-Tiny teacher to MobileNetV4-Small with CoordAtt. Temperature is
$T = 4$, hard-label loss weight is $alpha = 0.5$, the hard loss uses the
same class weights and label smoothing 0.05, and the KL term is
multiplied by $T^2$. The student starts from pretrained weights. The
teacher checkpoint and recipe are recorded.

]
#block[
#figure(
  align(center)[#table(
    columns: 4,
    align: (left,left,left,center,),
    table.header([#strong[Variant]], [#strong[Main
      Modification]], [#strong[Module Activation]], [#strong[Param.
      (M)]],),
    table.hline(),
    [Baseline+DomainAug], [Domain-safe augmentation, class
    weights], [--], [2.503],
    [CoordAtt (Ref)], [CoordAtt at
    $960 times 7 times 7$], [Hardswish], [2.592],
    [CBAM], [Channel and spatial attention ($7 times 7$)], [ReLU in
    MLP], [2.619],
    [SimAM], [Parameter-free 3D attention], [Sigmoid gate], [2.503],
    [CoordAtt (ReLU6)], [CoordAtt with ReLU6 inside
    module], [ReLU6], [2.592],
    [MultiStage CoordAtt], [CoordAtt at $14 times 14$ and
    $7 times 7$], [Hardswish], [2.594],
    [Compact GeM], [SimAM, GeM pooling, 384-channel head], [Sigmoid
    gate, ReLU6 head], [1.637],
    [Compact CoordAtt], [CoordAtt (ReLU6), GeM pooling, 384-channel
    head], [ReLU6], [1.725],
  )]
  , caption: [Ablation configurations of MobileNetV4-Small. All variants
  use domain-safe augmentation and square-root class weights. Activation
  refers to the attention module or compact head, not the whole
  backbone.]
  , kind: table
  )
 <tab:ablation-plan>
]
=== Stage 4: ONNX Compression and INT8 Quantization Audit
<stage-4-onnx-compression-and-int8-quantization-audit>
Models are exported to ONNX format, opset 14, in FP32 precision. Dynamic
INT8 uses ONNX Runtime dynamic quantization with QInt8 weights. Static
INT8 uses QDQ format, QUInt8 activations, QInt8 weights, per-channel
weight quantization, and 200 stratified calibration images, 25 per
class, sampled from training data with a recorded
seed. @onnxruntimequantization Calibration images never come from the
test or field sets. Package versions and calibration method are recorded
because PTQ results can change across tool versions.

The audit records file size, accuracy, macro F1, prediction agreement
with FP32, mean latency, and 95th-percentile latency. Desktop latency
uses batch size 1, four intra-operator threads, one inter-operator
thread, 20 warmup images, and the remaining test images for timing.
Preliminary desktop latency excludes image loading and preprocessing.
Phone latency is reported in two forms: model-only latency after
preprocessing, and end-to-end latency from completed capture to
displayed result. Phone timing uses at least 50 warmup runs and 300
timed runs per configuration, airplane mode, recorded battery and
thermal state, and the CPU execution provider as the primary
configuration.

Operator analysis is part of the audit. For the finalist and the
collapsed CoordAtt variants, the ONNX graph is inventoried by operator
type before and after quantization. Quantized, dequantized, and fallback
operators are listed. Activation ranges around the attention module are
compared between FP32, dynamic INT8, and static INT8. Two sensitivity
tests are run: excluding the attention module from quantization, and
changing calibration set size. If excluding attention removes the
collapse, the finding is reported as an attention-operator interaction.
If it does not, the backbone quantization path is investigated before
any activation claim is made.

The selected static INT8 model is integrated into the Android
application. A test build also runs the dynamic INT8 form of the same
finalist on the phone so that dynamic latency and field accuracy are
measured on the target device. The release prototype uses static INT8
only.

=== Stage 5: Offline Android Application and Phone Camera Test
<stage-5-offline-android-application-and-phone-camera-test>
The selected static INT8 model is integrated into a native Kotlin
Android application using ONNX Runtime Mobile. The application guides
paired capture of both kernel sides, composes the two-view image,
applies the same preprocessing as training, and runs inference without
an internet connection. It shows the predicted class, temperature-scaled
confidence, and the top three alternatives. Over a session, it
accumulates a count-based kernel composition and indicative SNI-related
parameter estimates with an explicit estimate label. @bsn2020sni It does
not show an official grade. Grad-CAM is not shown in the primary
application.

The field test records overall accuracy with a Wilson interval,
per-class counts, rater agreement, unresolved labels, scanner-to-phone
accuracy drop, one-side sensitivity, model-only latency, end-to-end
latency, capture time per kernel, application size, offline behavior
with connectivity disabled, and failure cases by lighting, background,
rice source, and kernel class. A session composition is reported with
its kernel count and binomial uncertainty. A composition from a small
session is not presented as a grade estimate.

== Data Analysis Methods
<data-analysis-methods>
Evaluation covers four dimensions, each tied to one research question:

#block[
Classification and calibration: accuracy, macro F1 as the primary
metric, macro PR-AUC, per-class precision and recall, a confusion
matrix, and ECE with 15 equal-width confidence bins. ECE is reported
before and after temperature scaling. The temperature is fitted on
validation data only.

Explanation faithfulness: Deletion AUC, Insertion AUC, and Inside-Kernel
Energy Ratio on the same 400 stratified samples for every model, plus
visual comparison of correct and incorrect predictions. Paired bootstrap
intervals are computed for differences between finalists.

Efficiency and quantization consistency: parameter count, ONNX file
size, latency per image, FP32 agreement, and operator fallback
inventory.

Field robustness: accuracy and latency on phone photographs,
scanner-to-phone drop, rater agreement, capture burden, and categorized
failure cases.

]
Final model selection uses validation metrics for classification,
calibration, and faithfulness, plus phone measurements for efficiency.
It uses gates first and a transparent score second. The gates are:
static INT8 macro F1 within 1.0 point of FP32 macro F1, static INT8 file
size at most 3 MB, and 95th-percentile phone inference latency below 200
ms per kernel. Applied to the preliminary single-seed results, only
SimAM and CoordAtt (ReLU6) pass the retention and size gates. Phone
latency is still unknown. CoordAtt (Ref), CBAM, MultiStage CoordAtt,
both compact variants, the domain-augmented baseline, and the distilled
model fail the preliminary retention gate. That gate application is
reported in the Appendix. It does not lock the final model
because confirmatory seeds may change the margins.

Candidates that pass all gates are ranked by a weighted score from 0 to
\100. Classification contributes 40% and equals validation static INT8
macro F1. Calibration contributes 20% and equals
$max \( 0 \, 100 - 5 times upright(E C E) \)$, with validation ECE
expressed in percentage points after temperature scaling. Faithfulness
contributes 20% and averages
$\( 1 - upright(D e l e t i o n med A U C) \) times 100$,
$upright(I n s e r t i o n med A U C) times 100$, and Inside-Kernel
percentage. Efficiency contributes 20%, split equally between file size
and phone latency. Size score is 100 at or below 1.5 MB and 0 at 3.0 MB,
linearly interpolated between those anchors. Latency score is 100 at or
below 20 ms and 0 at 200 ms, linearly interpolated between those
anchors. The weights reflect the user-facing priority of this research:
correct classification first, then trustworthy confidence, inspectable
behavior, and efficiency. A sensitivity check repeats the ranking with
each weight changed by 10 percentage points and the remaining weights
rescaled. If the winner changes under that check, both candidates and
the reason for the final choice are reported. If no candidate passes all
gates, the thesis reports that no deployment-ready winner exists. A
provisional model may still be used to test the application, but it will
not be called the selected final model.

Three statistical safeguards are added. First, finalists are retrained
with at least three seeds and reported as mean and standard deviation.
The repeated-seed practice follows the local precedent of Khadafi's
five-seed validation at this university. @khadafi2026brownspot Second,
finalist selection uses validation metrics and phone measurements, while
the test set is used for final reporting after selection is frozen.
Third, paired bootstrap intervals are computed for macro F1 and
faithfulness differences. These safeguards reduce, but do not erase, the
optimism created by preliminary test-set comparison. A fully untouched
holdout set would require new labeled scanner data and is recorded as
future work.

== Validity Threats and Mitigation
<validity-threats-and-mitigation>
Table @tab:validity lists the main threats to validity and how the
design mitigates each one.

#block[
#figure(
  align(center)[#table(
    columns: 3,
    align: (left,left,left,),
    table.header([#strong[Threat]], [#strong[How It Could
      Mislead]], [#strong[Mitigation]],),
    table.hline(),
    [Test set used in preliminary variant comparison], [Selected variant
    looks better than it is], [Openly stated; validation-based
    confirmatory selection; three seeds; paired bootstrap intervals],
    [Single training seed], [Small differences are noise], [Mean and
    standard deviation over at least three seeds for finalists],
    [Two-view scanner image vs one-side phone photo], [Input format
    differs before domain shift begins], [Paired two-side phone capture
    and composition; one-side sensitivity reported separately],
    [GrainSet origin and variety], [China and Cambodia kernels may not
    represent Indonesian rice], [Indonesian field kernels; rice source
    recorded; no national generalization claim],
    [Field label validity], [Accuracy measures agreement with the
    author], [Written guide, two independent raters, adjudication,
    Cohen's kappa, unresolved count],
    [Small field test set], [Per-class claims are unreliable], [Target
    240 kernels; overall Wilson interval; per-class results
    exploratory],
    [Capture burden], [Fast inference hides slow manual
    photography], [Capture time per kernel and session size reported; no
    routine-use claim without evidence],
    [Single-kernel model, pile photographs], [Users photograph
    overlapping kernels], [Guided single-kernel capture; pile detection
    declared out of scope],
    [Indicative SNI mapping], [Estimate mistaken for official
    grade], [Composition and parameter estimates only; no grade output;
    limits in Table @tab:sni-mapping],
    [Desktop latency and operator artifact], [CPU result mistaken for
    phone or architecture property], [Phone remeasurement; execution
    provider stated; operator fallback inventory],
    [XAI audit on FP32 only], [INT8 explanations may
    differ], [Faithfulness audit repeated for selected INT8 model where
    tooling allows; otherwise stated as limitation],
    [Dataset license discrepancy], [Academic use mistaken for commercial
    right], [Non-commercial academic scope until provider clarifies
    license],
  )]
  , caption: [Threats to validity and their mitigation in this research
  design]
  , kind: table
  )
 <tab:validity>
]
== Research Schedule
<research-schedule>
Table @tab:schedule shows the planned schedule. It is arranged around
the author's seventh-semester internship from March to July 2027 and the
proposal seminar at the start of the eighth semester. Field collection
is split into a pilot before the application is finished and the main
collection after the guided capture flow exists, so that the main field
images match the application input. Dates follow the academic calendar
and will be adjusted to the study program's official schedule.

#block[
#figure(
  align(center)[#table(
    columns: 2,
    align: (left,left,),
    table.header([#strong[Period]], [#strong[Activity]],),
    table.hline(),
    [December 2026 to February 2027], [Proposal finalization with the
    supervisor; Islamization endorsement; finalist seed retraining;
    temperature scaling; operator audit; labeling guide and field
    pilot],
    [March to July 2027], [Internship semester. Light work only: recruit
    second rater, source Indonesian kernels, and maintain the field
    pilot set],
    [August to September 2027], [Proposal seminar at the start of
    semester eight; proposal revision within one month as required by
    the faculty guide],
    [September to November 2027], [Final model selection; Kotlin Android
    application; main two-side field collection with independent labels;
    on-device INT8 audit],
    [December 2027 to January 2028], [Thesis writing, similarity check,
    and defense preparation],
  )]
  , caption: [Planned research schedule]
  , kind: table
  )
 <tab:schedule>
]
