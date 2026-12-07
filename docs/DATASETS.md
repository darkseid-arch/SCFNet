# SAR aircraft data and annotation setup

The paper describes FG-SAD/Gaofen challenge imagery and ten additional TerraSAR-X source images. The manuscript points to the [2021 Gaofen challenge announcement](https://www.grss-ieee.org/publications/call-for-papers/2021-gaofen-challenge-on-automated-high-resolution-earth-observation-image-interpretatio/). It reports 52 Gaofen-3 source scenes, 3850 nonoverlapping 1024 slices with 6550 aircraft, and an added TerraSAR-X collection containing 6125 aircraft. The combined experiment selects 5100 images; exact source memberships and additional data are not provided here. Do not substitute a different dataset and claim the same benchmark.

The seven configured names follow the manuscript's labels: A220, A330, A320/321, Boeing737-800, Boeing787, ARJ216 and other. The manuscript spelling ARJ216 is retained as an annotation name, not silently corrected. Your actual release may use aliases; convert names and config order explicitly. Manifest IDs are contiguous 0..6. Category-agnostic aircraft detection uses one class 0 only after an explicit label collapse.

## Native format

A manifest is a nonempty JSON list of objects with image, group, boxes and labels. Image paths resolve relative to the manifest. Boxes use continuous zero-based xyxy coordinates, with x2/y2 allowed to equal image width/height; widths/heights must be positive. Empty annotations are valid negatives. No missing-label file is assumed to mean negative. Unknown class IDs, nonfinite boxes, out-of-image boxes and duplicate image paths are rejected.

## Converters

- COCO: pass the annotation JSON to `--labels`; image names resolve below `--images`. Category names must match `--class-names` exactly. xywh converts to xyxy. Crowd annotations are rejected instead of silently becoming negative regions; the package does not claim an official COCO crowd protocol.
- VOC: pass an XML directory mirroring image-relative paths. One-based inclusive xmin/ymin/xmax/ymax are converted to continuous xyxy by subtracting one only from xmin/ymin. All labeled objects, including `difficult`, are retained as ordinary objects; a different difficult-ignore benchmark protocol needs explicit adaptation.
- YOLO: pass a TXT directory mirroring image-relative paths. Each row is zero-based class, normalized center x/y and width/height. The file must exist; an empty TXT is an explicit negative image.

For patches, `--group-regex` must capture the original large-scene ID. The default full relative stem is suitable only when each image is already a distinct scene. Automatic source identity cannot be recovered from unlabeled patch names. Converters accept `--image-scale` and `--channels` when validating image ranges; set the same normalization in the training config.

## Split and augment

Split original-scene groups before crop sampling. The default allocation is train/validation/test=70/10/20, corresponding to the paper's train/test/validation=7/2/1. `--counts` is in TRAIN VAL TEST order, operates on scene groups, and must sum to the actual number of groups. Group counts do not recreate the historical 5100 image identities. Keep official external manifests when comparing a published protocol. Training checks all provided splits for shared image/group IDs.

During training, a scale factor is sampled from 0.8-1.2, then the image is padded/cropped to 512. Horizontal/vertical flips and quarter rotations update boxes and the real-image rectangle consistently. All intersecting boxes with at least one pixel in both dimensions are retained and clipped. Their class counts are recomputed after augmentation for SCC. Anchor centers in padding are ignored. There is no automatic random mosaic, arbitrary-angle rotation or speckle denoising.

Image readers accept grayscale HW or HWC arrays with at most 16 bands. Grayscale is repeated to three channels; three selected channels feed ResNet50. TIFF and `.npy` are supported. Integer/radiometric inputs must normalize to [0,1] using `image_scale`; no hidden logarithmic or percentile stretch is applied. A complex SAR array is not a magnitude image and must be converted deliberately before use. Original-size test inference uses tiles and global NMS; resize mode is available but changes image geometry.

## Demo data

The two small Figure 10(c,d) examples bundled with the viewer are unannotated published TerraSAR-X views. They are not the full original training scenes, do not carry reconstructed ground truth, and never enter training or AP evaluation. [Attribution and separate image rights](../assets/real_imagery/README.md).
