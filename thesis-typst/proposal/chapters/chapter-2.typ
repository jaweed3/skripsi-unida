= LITERATURE REVIEW
<literature-review>
== Theoretical Framework
<theoretical-framework>
=== Rice Quality and SNI 6128:2020
<rice-quality-and-sni-61282020>
The physical quality of milled rice is judged from kernel composition,
such as head rice, broken kernels, groats, damaged kernels, chalky
kernels, foreign matter, and paddy grains. In Indonesia, the official
reference is SNI 6128:2020. @bsn2020sni Its general requirements include
freedom from pests, musty or sour odor, and hazardous chemicals. For
polished rice, the milling degree must be at least 95%, and moisture
content must be at most 14%. Its specific requirements divide rice into
Premium, Medium I, and Medium II classes by weight percentages. Head
rice must be at least 85%, 80%, and 75% for the three classes. Broken
rice is limited to 14.5%, 18%, and 22%. Groats, damaged kernels, chalky
kernels, and the applicable red, white, or black kernel category are
each limited to 0.5%, 2%, and 3%. Foreign matter is limited to 0.01%,
0.02%, and 0.03%. Paddy grains are limited to 1, 2, and 3 grains per 100
g.

GrainSet groups kernels into eight visual classes,@fan2023grainset which
do not correspond one to one with SNI parameters. Table @tab:sni-mapping
therefore presents an indicative mapping only. Three differences must be
kept in mind. First, SNI percentages are based on weight, while the
application counts kernels. Second, several SNI parameters, such as
moisture content, milling degree, and chemical safety, cannot be
measured from a photograph. Third, some GrainSet classes, such as
Sprouted and Unripe, have no direct SNI counterpart, and the SNI chalky
kernel parameter has no GrainSet class. The application may show a
session composition and indicative parameter estimates. It will not show
an official SNI grade.

#block[
#figure(
  align(center)[#table(
    columns: 3,
    align: (left,left,left,),
    table.header([#strong[GrainSet Class]], [#strong[Closest SNI
      Parameter]], [#strong[Note]],),
    table.hline(),
    [Normal], [Head rice], [Only if the kernel is also at least 0.8 of a
    whole kernel. Size is not verified by the classifier.],
    [Broken], [Broken rice and groats (#emph[menir])], [SNI separates
    broken kernels (more than 0.2 and less than 0.8 of a whole kernel)
    from groats (below 0.2). GrainSet uses one class.],
    [Moldy, Attacked by Pests, Fusarium and Shriveled], [Damaged
    kernels], [Closest visual counterpart. Toxin and pest presence still
    need laboratory or manual checks.],
    [Impurities], [Foreign matter and paddy grains], [SNI limits are
    very small by weight or count per 100 g, so session estimates are
    rough.],
    [Sprouted, Unripe], [No direct counterpart], [Reported as
    composition information only.],
    [No GrainSet class], [Chalky kernels, red/white/black kernels,
    moisture, milling degree], [Cannot be inferred from the eight-class
    model.],
  )]
  , caption: [Indicative mapping between GrainSet classes and SNI
  6128:2020 parameters. The mapping is an estimate for user guidance,
  not an official grading method.]
  , kind: table
  )
 <tab:sni-mapping>
]
=== Image Classification under Class Imbalance
<image-classification-under-class-imbalance>
Image classification maps an input image to one of several classes. For
class $c$, precision $P_c$ and recall $R_c$ combine into the F1-score:

$ F 1_c = frac(2 thin P_c thin R_c, P_c + R_c) \, #h(2em) upright("Macro F1") = 1 / C sum_(c = 1)^C F 1_c . $

Macro F1 averages all classes with equal weight, so it is sensitive to
minority class performance, unlike accuracy, which is dominated by the
majority class. This research also reports macro PR-AUC, the area under
the precision-recall curve averaged over classes, because it summarizes
ranking quality for rare classes better than a single threshold.

Probability calibration is measured with the Expected Calibration Error
(ECE). Guo et al. @guo2017calibration showed that modern neural networks
are often poorly calibrated, meaning their stated confidence does not
match their actual accuracy. ECE groups predictions into $M$ confidence
bins and compares bin accuracy $upright(a c c) \( B_m \)$ with bin
confidence $upright(c o n f) \( B_m \)$:

$ upright(E C E) = sum_(m = 1)^M frac(\| B_m \|, n) lr(|upright(a c c) \( B_m \) - upright(c o n f) \( B_m \)|) . $

Calibration matters for a field tool. A user who sees "92% confident"
should be able to trust that number roughly as often as it is stated.
Guo et al. also showed that temperature scaling, which divides all
logits by one positive scalar fitted on validation data, is often an
effective post-processing calibration method. @guo2017calibration
Temperature scaling does not change the predicted class. It is therefore
included as a required comparison before knowledge distillation is
credited with solving calibration.

Two training choices affect both classification and calibration. Class
weighting counteracts imbalance. Cui et al. @cui2019classbalanced
proposed weighting by the effective number of samples. This research
uses square-root inverse frequency weighting instead. The square root is
a deliberate middle point between no weighting and full inverse
frequency weighting: minority classes are emphasized, but the majority
class is not overwhelmed. Label smoothing replaces hard one-hot targets
with softened targets. @szegedy2016label It can improve generalization,
but the preliminary variants trained with label smoothing were
underconfident, with ECE values around 9% to 11%. Müller et
al. @muller2019label also showed that a teacher trained with label
smoothing transfers knowledge to a student much less effectively. Both
effects are treated as measurable variables, not as assumptions.

=== Lightweight Architectures and Attention Modules
<lightweight-architectures-and-attention-modules>
SE-ResNet50 adds Squeeze-and-Excitation blocks to ResNet-50. An SE block
squeezes each feature channel into one descriptor and reweights channels
by their global importance. @hu2018senet Fan et al. @fan2023grainset used
this architecture as the GrainSet reference model, so it is the accuracy
reference in this research, even though its file is far larger than the
phone target. EfficientNet-B0 and MobileNetV3-Large are lightweight
comparators. EfficientNet scales depth, width, and input resolution
together,@tan2019efficientnet while MobileNetV3 combines hardware-aware
architecture search with the hard-swish
activation. @howard2019mobilenetv3 MobileNetV4 introduces the Universal
Inverted Bottleneck (UIB) block, designed to run efficiently across
mobile processors, and its Conv-Small variant uses convolution blocks
only. @qin2024mobilenetv4 That variant is the base architecture modified
in this research. Swin Transformer computes attention inside shifted
local windows, which keeps its complexity linear in image size instead
of quadratic in the number of tokens. @liu2021swin It serves as a
transformer reference and as the knowledge distillation teacher.

Attention modules let a network emphasize informative features.
Coordinate Attention (CoordAtt) pools features along the horizontal and
vertical directions separately, so channel attention also carries
position information, which suits elongated objects such as rice
kernels. @hou2021coordinate CBAM applies channel attention and spatial
attention in sequence. @woo2018cbam SimAM estimates a three-dimensional
attention weight for each neuron from an energy function and adds no
parameters. @yang2021simam The ablation study compares these modules at
the final MobileNetV4-Small feature map because their parameter cost and
INT8 behavior may differ even when FP32 accuracy is similar.

Generalized Mean (GeM) pooling generalizes average and max pooling
through a learnable exponent. @radenovic2019gem The compact variants
combine GeM pooling with a 384-channel head. Compact GeM also contains
SimAM, and Compact CoordAtt contains CoordAtt with ReLU6 inside the
attention module. Their effects are therefore not isolated GeM effects.
A no-attention compact control is added in the confirmatory stage so
that pooling and head compression are not credited for gains that may
come from attention.

=== Knowledge Distillation
<knowledge-distillation>
Knowledge distillation transfers what a large teacher model has learned
to a smaller student model. Instead of training only on hard labels, the
student also matches the teacher's softened output distribution,
produced with a temperature parameter that reveals which classes the
teacher finds similar. @hinton2015distilling In this research, Swin-Tiny
is the teacher and MobileNetV4-Small with CoordAtt is the student.

The preliminary distillation result was mixed. Accuracy and macro F1
were lower than the non-distilled CoordAtt model, and static INT8
retention was worse. Calibration was much better before temperature
scaling, with ECE of 0.819%. Explanation evidence was also mixed:
Insertion AUC and Inside-Kernel ratio improved slightly, while Deletion
AUC became worse. Distillation is therefore not presented as a general
improvement. It is a candidate whose calibration benefit must survive
comparison with temperature scaling and whose INT8 cost must be counted.
The teacher checkpoint, its training recipe, and any label smoothing
used for the teacher will be recorded, following the warning of Müller
et al. @muller2019label

=== Grad-CAM and Explanation Faithfulness
<grad-cam-and-explanation-faithfulness>
Grad-CAM produces a heatmap of the image regions that most influence the
score of class $c$. @selvaraju2017gradcam The weight of channel $k$ in
feature map $A$ is the spatially averaged gradient of the class score,
and the map is a rectified weighted sum:

$ alpha_k^c = 1 / Z sum_i sum_j frac(partial y^c, partial A_(i j)^k) \, #h(2em) L_(upright("Grad-CAM"))^c = "ReLU" #h(-1em) (sum_k alpha_k^c A^k) . $

For a transformer, token features must first be reshaped into a spatial
map before Grad-CAM can be applied. A heatmap alone can mislead. Adebayo
et al. @adebayo2018sanity showed that some saliency methods barely change
when model parameters or training labels are randomized, so visual
plausibility is not evidence of faithfulness.

This research therefore audits explanations with three quantitative
measures. Deletion AUC removes the most important pixels step by step
and tracks the class score. A faithful explanation makes the score fall
quickly, so lower is better. Insertion AUC adds the most important
pixels to a blurred image. A faithful explanation restores the score
quickly, so higher is better. Both measures follow the evaluation
protocol used by Petsiuk et al. @petsiuk2018rise The Inside-Kernel Energy
Ratio is the share of Grad-CAM energy that falls inside the kernel mask
relative to total energy. It follows the energy-based pointing game used
by Wang et al. @wang2020scorecam to test whether saliency energy
concentrates on the object. Together, the three measures test whether
the model looks at the kernel and whether the highlighted region drives
the prediction. The audit is for model validation and failure analysis.
It is not a farmer-facing proof of correctness.

=== INT8 Quantization and ONNX Runtime
<int8-quantization-and-onnx-runtime>
Quantization maps a real value $r$ in FP32 to an integer $q$, for
example INT8, through a scale $S$ and a zero point
$Z$:@jacob2018quantization

$ q = "round" #h(-1em) (r / S) + Z \, #h(2em) r approx S thin \( q - Z \) . $

Jacob et al. @jacob2018quantization studied quantization-aware training,
where the network is trained with simulated quantization so that
inference can run with integer arithmetic only. This research instead
uses post-training quantization (PTQ), which quantizes an already
trained model without retraining. PTQ is attractive because every
ablation variant can be audited, but it is sensitive to activation
ranges and operator structure. Nagel et al. @nagel2019dfq showed that
weight equalization and bias correction can recover much of the loss in
data-free PTQ, which also means that a collapse under one PTQ
configuration cannot automatically be blamed on the architecture.

Two PTQ schemes are compared. In dynamic quantization, activation scales
are computed during inference. In static quantization, scales are
determined beforehand from calibration data and stored as constants. The
static form used here is QDQ, meaning QuantizeLinear and
DeQuantizeLinear nodes are inserted around operators. The official ONNX
Runtime documentation recommends static quantization for convolutional
networks and dynamic quantization mainly for recurrent and transformer
models. It also notes that dynamic quantization adds inference cost
because scales are computed on the fly. @onnxruntimequantization

The preliminary collapse must be interpreted carefully. CoordAtt with
Hardswish inside the attention module fell to 6.45% accuracy under
dynamic INT8. CoordAtt with ReLU6 inside the attention module reached
only 39.13% under dynamic INT8, although it retained performance best
under static INT8. SimAM, which uses sigmoid gating, retained static
INT8 performance well. CBAM, whose channel MLP uses ReLU, retained it
poorly. Activation choice is therefore confounded with attention type,
position, and operator graph. The confirmatory audit will inspect
quantized and fallback operators, compare activation ranges, and test
whether excluding the attention module from quantization removes the
collapse. Only then can the result be called an activation effect rather
than a tooling artifact.

ONNX Runtime is chosen because the same ONNX graph can be audited on
desktop and deployed on Android. Converting to TensorFlow Lite would
introduce a second quantization semantics and make the desktop audit
less directly comparable with the phone model. Official ONNX Runtime
mobile guidance recommends starting with the CPU execution provider for
quantized models, then trying NNAPI or XNNPACK only when needed, because
accelerator performance and operator partitioning are device
specific. @onnxruntimemobile Latency must therefore be measured on the
target Android device, with the execution provider stated.

=== Domain Shift from Scanner to Phone Camera
<domain-shift-from-scanner-to-phone-camera>
A model trained on one image distribution often degrades on another.
Zhou et al. @zhou2022domain survey this problem as domain generalization:
learning from source domains so that the model still works on an unseen
target domain. This research does not claim a domain generalization
method. It uses mild augmentation and then measures the drop on a
separate phone domain.

The domain gap has four parts. First, GrainSet uses a custom device with
controlled lighting, while phone photographs vary in light, shadow,
background, scale, and orientation. Second, each GrainSet image contains
aligned upper and lower kernel views. A single phone photograph of one
side is not the same input. The application therefore asks for paired
photographs of both sides and composes them into one two-view image. A
one-side result is reported only as a secondary sensitivity check.
Third, GrainSet rice came from China and Cambodia. Indonesian varieties
may differ in size, shape, and color. Fourth, phone image processing
changes color and sharpness before the model sees the image.

Saeedi Kelishami et al. @saeedi2024cellphone showed that consumer phone
images can support rice variety classification, but their task was
variety recognition, not defect classes, and the work is a preprint. The
proposed research therefore treats phone photographs as a separate
robustness test with independent labels. Domain-safe augmentation varies
geometry and lighting mildly while avoiding extreme color distortion,
because kernel color itself is a class cue for classes such as Unripe
and Moldy.

=== Islamic Perspective
<islamic-perspective>
The integration of Islamic values in this research rests on two
principles. The first is honesty in measure. Surah Al-Mutaffifin \[83\]:
1--3 condemns those who demand full measure when receiving and give less
when measuring or weighing for others, in the official Indonesian
translation published by the Ministry of Religious
Affairs. @kemenag2019quran A quality tool that applies the same criteria
to every farmer's harvest supports that honesty in a concrete
transaction, where an inconsistent visual judgment can quietly transfer
value from farmer to buyer.

The second principle is consuming what is lawful and good. Surah
Al-Baqarah \[2\]: 168 commands believers to eat of what is lawful and
wholesome on earth. @kemenag2019quran Detecting moldy and pest-attacked
kernels before consumption serves that command, because such kernels may
be unsafe. In the language of #emph[maqasid al-shariah], the higher
objectives of Islamic law,@auda2008maqasid the tool can support
protection of property (#emph[hifz al-mal]) through fairer pricing and
protection of life and health (#emph[hifz al-nafs]) through safer food.

These principles also set a limit on the research itself. The
application must not overstate its certainty. Calibrated confidence, an
indicative rather than official SNI output, independent field labels,
and honest reporting of domain shift limits are part of the design, not
decoration.

== Previous Studies
<previous-studies>
Table @tab:terdahulu summarizes the studies most relevant to this
proposal. Three patterns emerge.

First, deep learning classifies rice kernels accurately on controlled
datasets. Fan et al. @fan2023grainset provide the GrainSet database and
reference model. Bhupendra et al. @bhupendra2022damage classify milled
rice damage from high-magnification images. Xia et al. @xia2025overall
report a real-time variety, intactness, and chalkiness system aligned
with a Chinese national standard, but the work is a preprint and uses
industrial plain-background images.

Second, imbalance handling on GrainSet itself has been studied in
Indonesia. Anhar and Rijati @anhar2026grain reach higher headline
accuracy than the lightweight models here with a large ResNet50, under a
different data split and without edge deployment, quantization, or
explanation audit. Earlier Indonesian work by
Sumaryanti @sumaryanti2015identifikasi identified rice varieties from
digital images with handcrafted features and a neural network, reaching
70.3% average accuracy. That dissertation shows the local research
lineage and how far methods have moved, but its task was variety
identification, not defect quality.

Third, the pieces of the present research exist separately. Saeedi
Kelishami et al. @saeedi2024cellphone use phone photographs for rice
variety classification. Chen et al. @chen2026swin use Grad-CAM with a
Swin Transformer for grain counting. At this university,
Avinash @avinash2026vit audits Grad-CAM interpretability for skin disease
classification, and Khadafi @khadafi2026brownspot uses repeated seed runs
for rice leaf disease detection. The two UNIDA theses are local
precedents for audit practice, not evidence that the present rice kernel
task has been solved.

Within the studies reviewed, no work was found that, on the GrainSet
rice subset, simultaneously compares lightweight architectures with
reference and transformer models, audits explanation faithfulness
quantitatively, measures INT8 quantization behavior including operator
fallback, calibrates confidence, and deploys the result in an offline
Android application tested on independently labeled phone photographs.
The contribution claimed here is that combination and its audit
discipline, not a new architecture and not the highest GrainSet
accuracy.

#block[
#figure(
  align(center)[#table(
    columns: 4,
    align: (left,left,left,left,),
    table.header([#strong[Study]], [#strong[Focus and
      Method]], [#strong[Main Result]], [#strong[Gap for This
      Research]],),
    table.hline(),
    [Fan et al. (2023)], [GrainSet database; SE-ResNet50
    reference], [Rice subset about 31,000 images, 8 classes; 95.7%
    accuracy, 91.9% F1], [Large reference; no edge or explanation
    audit],
    [Anhar and Rijati (2026)], [GrainSet imbalance handling; weighted
    sampling and augmentation], [ResNet50 98.87% accuracy, macro F1
    0.9799], [Different split; no quantization, XAI audit, or phone
    test],
    [Bhupendra et al. (2022)], [Milled rice damage, high-magnification
    images, five CNN models], [EfficientNet-B0 98.37% accuracy, 47 MB,
    0.122 s per image], [Not GrainSet; magnification setup],
    [Xia et al. (2025), preprint], [Rice variety, intactness, and
    chalkiness system], [99.14% mAP, 97.89% classification
    accuracy], [Industrial images; no phone evaluation],
    [Saeedi Kelishami et al. (2024), preprint], [Persian rice from cell
    phone images, ResNet and U-Net], [Phone images feasible for single
    kernels], [Variety task; no quantization study],
    [Chen et al. (2026)], [Swin Transformer grain counting with Grad-CAM
    and LIME], [98% accuracy], [Counting task; no phone efficiency
    analysis],
    [Sumaryanti (2015), dissertation], [Rice variety identification with
    handcrafted features and LVQ], [70.3% average accuracy, best variety
    96.6%], [Variety task, not defect quality],
    [Avinash (2026), UNIDA thesis], [ViT-B/16 and ResNet50 skin disease
    classification with Grad-CAM], [ResNet50 71.11% accuracy; ViT
    confidence-drop audit], [Medical images; local XAI precedent],
    [Khadafi (2026), UNIDA thesis], [SSD VGG-16 brown spot disease on
    rice leaves, five seeds], [mAP 0.8254, IoU 0.5478], [Leaf detection;
    local seed precedent],
  )]
  , caption: [Summary of relevant previous studies. Preprints and
  undergraduate theses are marked as such.]
  , kind: table
  )
 <tab:terdahulu>
]
== Conceptual Framework
<conceptual-framework>
Figure @fig:framework shows the conceptual framework as a chain of
claims and evidence. The input conditions are imbalanced two-view
scanner images, a large reference model, and a different phone domain.
The mechanisms are lightweight architecture modification, calibration,
explanation audit, and INT8 quantization. The evidence must match the
claim at each step. Classification evidence cannot prove explanation
faithfulness. Desktop latency cannot prove phone latency. Scanner
accuracy cannot prove field accuracy. A failure at any step sends the
design back instead of being hidden by a good accuracy number.

#figure(
  align(center)[
    #box(stroke: 0.7pt, inset: 8pt)[Imbalanced two-view scanner images] \
    #v(4pt) ↓ #v(4pt)
    #box(stroke: 0.7pt, inset: 8pt)[Lightweight architecture + INT8 quantization] \
    #v(4pt) ↓ #v(4pt)
    #box(stroke: 0.7pt, inset: 8pt)[Grad-CAM explanation audit] \
    #v(4pt) ↓ #v(4pt)
    #box(stroke: 0.7pt, inset: 8pt)[Offline phone inference and field evidence]
  ],
  caption: [
    Conceptual framework of the proposed research. Each claim requires
    its own form of evidence.
  ]
)
<fig:framework>

== Hypotheses
<hypotheses>
The hypotheses below are confirmatory. They were formulated after the
preliminary feasibility study and will be tested with multiple seeds,
validation-based selection, operator audit, and phone photographs.
Preliminary single-seed results are the basis for the hypotheses, not
proof of them.

#block[
At least one modified MobileNetV4-Small configuration will reach mean
macro F1 no lower than SE-ResNet50 and Swin-Tiny across three seeds,
with roughly one tenth of their parameters, and will reach ECE at most
2% after validation-fitted temperature scaling or distillation.

Explanation faithfulness will differ by at least 0.03 AUC or 3
Inside-Kernel percentage points between the best and worst finalist
variants, with a paired bootstrap interval excluding zero for at least
one metric. The macro F1 winner will not necessarily be the faithfulness
winner.

Calibrated static INT8 will retain macro F1 within 1.0 point of FP32 for
CoordAtt with ReLU6 inside the attention module and will retain more
performance than CoordAtt with Hardswish inside the attention module.
Dynamic INT8 will retain less performance and will be slower than FP32
on the desktop audit. The selected static INT8 file will be at most 3
MB.

The selected static INT8 model will run offline on the target Android
phone with 95th-percentile inference latency below 200 ms per kernel.
Accuracy on independently labeled two-side phone photographs will be
lower than GrainSet scanner accuracy because of domain shift. The size
of that drop and the capture time per kernel are empirical results, not
assumed values.

]
