# Paper mapping and implementation choices

This is an implementation prepared from the supplied article, not a verified historical code recovery. The following decisions matter for reproducing an experiment.

| Paper component | Code | Mapping |
| --- | --- | --- |
| ResNet50, Figure 2, Section IV-B | `scfnet/model.py` | Shared five-level backbone, local state-dict initialization |
| LGA-M, Figures 3-4, Eqs. 1-9 | `scfnet/modules.py` | CNN/Transformer processing, spatial gate, kernel-5 channel gate and complementary two-branch softmax selection |
| MSF-M, Figures 5-6, Eqs. 10-22 | `scfnet/modules.py` | Morphological spatial attention, channel pooling, grouped DCT descriptors and residual complementary-mask fusion |
| FFP/PFEU, Figures 7-8, Eqs. 23-25 | `scfnet/modules.py` | 7/7/5/3 lateral kernels, deep 1x1/3x3, top-down fusion, background-complement enhancement and bottom-up path |
| G-CAT, Figure 9, Eqs. 26-32 | `scfnet/modules.py` | Pooled 8x8, 2048-channel global context, axial coordinate attention and global sigmoid branch |
| SCC, Eqs. 33-39 | `scfnet/constraints.py`, `engine.py` | Training-label class counts and one-to-one matched relative centers; bounded batch retries |
| Hybrid loss, Eqs. 40-45 | `scfnet/losses.py` | EIoU plus focal-modulated object/no-object/class BCE, gamma=2 |

## Backbone and feature routing

Canonical Torchvision ResNet50 gives five features at strides 2/4/8/16/32 with widths 64/256/512/1024/2048. Shared projections map them to `feature_dim=128`; sharing in Figure 2 is interpreted as a shared backbone, not forcing CNN and Transformer layers with incompatible shapes to use identical parameters. The two 512-crop detection variants share this backbone; the compact backbone is reserved for explicit numerical/demo exercises.

Four LGA stages process levels 1-4, with projected preceding-stage connections. Levels 1-2 provide local/global FFP inputs; levels 3-4 additionally pass through MSF. Level 5 passes through four CNN groups (1x1, 3x3, 1x1, 3x3) as the high-level Head input. The exact widths, internal group arrangements, attention heads/depth, positions and routing connections are not fully specified in the article. They are explicit choices here.

Each LGA stage uses a 1x1/3x3 stem, a CBL local path and one pre-normalized Transformer layer (four heads, 2x FFN, zero dropout). Attention is computed over at most `token_grid` squared pooled tokens (default 16x16), interpolated to native feature size and combined by adaptive selection. This resource-bounded tokenization is not an exact claim of a full-resolution historical Transformer. The spatial gate uses pooled channel mean/max and kernel 7. The channel gate uses spatial GAP, kernel-5 Conv1d and a learned two-way decision per channel; the two branch weights sum to one. CNN activation is LeakyReLU(0.1).

## MSF, FFP and G-CAT ambiguities

The morphology paragraph describes channel pooling with confusing downsampling/2H x 2W language, while Eqs. 10-13 and Figure 5 draw channel reductions at the input resolution. This implementation preserves spatial resolution and uses separate 3x3 convolutions of channel mean/max, followed by a 3x3 sigmoid mask. It does not add unreported fixed erosion/dilation preprocessing.

The multispectral branch does not specify its DCT frequencies or grid. The implementation pools to 7x7 and assigns channel groups eight orthonormal DCT-II frequency pairs: (0,0), (0,1), (1,0), (1,1), (0,2), (2,0), (1,2), (2,1). A two-layer MLP produces sigmoid channel weights. Channel GAP+GMP and spectral weights are averaged to remain bounded. Eqs. 20-22 are interpreted as complementary attention masks: X + (1-M_morph)X + (1-M_semantic)X. Direct subtraction of unrestricted feature values in those equations would have different behavior; this choice is explicit.

FFP uses nearest-neighbor top-down resizing and four PFEUs. PFEU computes TR from spatially gated CBL(upsampled higher feature), then applies a second sigmoid as Eq. 24 states. Equation 25's addition is followed even though nearby prose mentions multiplication. The bottom-up path resizes stride-2 features as needed for odd shapes. P1-P4 have strides 2/4/8/16; level 5 is context only.

The paper fixes G-CAT input at 8x8x2048 but does not fully specify fusion into multiple detection scales. This implementation pools and concatenates P1-P4, projects to 2048 channels, applies G-CAT with a 64-channel bottleneck, projects back to 128 and broadcasts it to each P level. Coordinate branches use sigmoid gates to bound attention. The global branch includes BatchNorm, an intermediate sigmoid and final sigmoid, consistent with the text/equation combination. No ROI-specific G-CAT is claimed.

## Detector head and assignment

The paper draws classification/regression branches and uses object/no-object terms, but supplies no full detection head, anchor table, matching thresholds or box encoding. The completion here is a four-level dense anchor detector with separate shared two-CBL classification/regression towers, objectness and sigmoid class logits. There are three anchors per location: side scales 12/24/48/96 pixels and width/height ratios 0.5/1/2. These are configurable, not learned from private dataset statistics. Object/class prior probability is initialized to 0.01.

For stride s and integer grid g, center = (2 sigmoid(t_xy) - 0.5 + g)s; size = exp(clamp(t_wh,-8,8)) * anchor_size. Anchors are centered at (g+0.5)s. Assignment uses anchor/ground-truth box IoU: >=0.5 positive, <0.4 negative, the rest ignored, plus a distinct best available anchor reserved for every target. Padding anchors are excluded using transformed valid-image rectangles. Collisions in the reserved matches are resolved by descending best-match quality. Empty images train no-object loss and do not crash.

EIoU follows the aligned-box IoU, enclosing-diagonal center penalty and separate normalized width/height penalties. BCE terms are modulated independently by (1+epsilon-exp(-BCE))^gamma, gamma=2, epsilon=1e-6. Positive objectness, negative objectness and positive one-hot class BCE are averaged separately and added to mean EIoU; four coefficients default to one. No focal alpha, centerness, auxiliary segmentation loss or undocumented SCC loss is added. Box decode and losses use FP32 under AMP.

The inference score is sigmoid(objectness) * max-class sigmoid probability; each anchor contributes only its highest-scoring class. Stock Torchvision NMS suppresses boxes within a class, with tile-level filtering then global suppression. Default low score floor=0.001, IoU=0.5, pre-NMS top-k=3000 and final original-image limit=1000 are explicit choices. Different NMS ties can produce different CPU/GPU outputs.

## Semantic condition constraints

Equations 33-39 describe exact class counts and relative-center bounds and say to retrain until constraints are satisfied, but provide no differentiable SCC loss, complete matching algorithm, inference template source or stopping bound. Hard checks are implemented directly as training diagnostics followed by bounded repeated optimizer updates on that same augmented batch. Default maximum=2; even an impossible constraint cannot create an infinite loop. Each updated batch is checked under eval/no_grad, so the decision corresponds to updated weights. Failed constraints are recorded rather than hidden. This can add substantial computation and is not asserted to duplicate unknown historical retraining logic.

Expected class counts come from that training crop's annotations, including clipped objects; ground truth is never used for prediction, validation or test. Detections above confidence 0.5 are matched one-to-one to same-class training objects at IoU>=0.3 in score order. Counts must match exactly. For matched pairs the absolute predicted center offsets must be <= absolute annotated offsets + 0.1 * image width/height. Eq. 39 does not define mixed true/false coordinate cases cleanly; failure of either coordinate fails this implementation. The text's directional sign convention differs from Eq. 37, so the hard distance test follows Eq. 39's absolute offsets, without inventing an additional orientation rule. An unmatched object makes the position test fail. For zero/one object the pairwise test is vacuous, but class counts and object matching still apply.

SCC thresholds, tolerance and retry count are configurable. Set `use_scc=false` for an explicit ablation; no ground-truth priors are automatically created for inference. Turning SCC off changes the experiment.

## Training and evaluation choices

The article specifies ImageNet-pretrained ResNet50, 512 crops, SGD and lr=0.001, but not all optimization settings. Defaults of 150 epochs, batch 4 (GPU starting profile 2), momentum=0.9, weight decay=0.0005, StepLR every 50 epochs with gamma=0.1, clip=1, seed=42 and augmentation scale range 0.8-1.2 are completion choices. `freeze_bn=true` fixes running statistics for all BatchNorm layers while training affine parameters, which supports small batches but is not stated in the article. ImageNet mean/std normalization on repeated SAR grayscale bands is a transfer-normalization choice. Default weights are random unless a complete local state dict is supplied.

Checkpoints are epoch-boundary snapshots. All optimization/RNG states and resolved split entries are restored; actual source file contents are not rehashed on every epoch. Do not change files during resume. Validation AP50 chooses the best checkpoint, never test AP. Independent 101-point AP code reports IoU 0.5:0.05:0.95 with classwise one-to-one matching; it is not pycocotools and omits crowd/area-range protocols. No paper score, parameter count, FLOPs, latency or GPU memory result is assumed or fabricated.
