# SCFNet

PyTorch code accompanying **SCFNet: Semantic Condition Constraint Guided Feature Aware Network for Aircraft Detection in SAR Images**.

Zhen Wang, Nan Xu, Jianxin Guo, Chuanlei Zhang and Buhong Wang. *IEEE Transactions on Geoscience and Remote Sensing*, volume 60, article 5239420, 2022.

The package provides a shared ResNet50 backbone, local-global feature awareness (LGA-M), morphological-semantic feature awareness (MSF-M), feature fusion pyramid (FFP), global coordinate attention (G-CAT), bounded training-time semantic condition constraints (SCC), and EIoU/focal detection losses. GPU training, checkpoint resume, original-size tiled inference and classwise detection evaluation are included. All source and documentation are English.

This implementation was prepared from the supplied article. The detector head, token budgets, anchor assignment, template matching and several training details are not fully specified there; choices are recorded in [implementation notes](docs/IMPLEMENTATION.md). No unavailable historical-source equivalence or reproduced paper score is claimed. No trained weights are bundled, and no model or GPU computation was run during preparation.

## Real SAR imagery demo

Open [demo.html](demo.html) locally after downloading. It immediately shows two real, unannotated TerraSAR-X publication examples from Figure 10(c,d). The standalone HTML embeds both images. Prediction boxes stay absent until an actual model detection JSON is loaded. The viewer supports image selection, confidence filtering and comparison export; it performs no neural inference and computes no benchmark metrics. See [DEMO.md](DEMO.md) and [image attribution](assets/real_imagery/README.md).

## Install on the training machine

Use Python 3.10 or 3.11 and a matching CUDA PyTorch/torchvision installation. An example baseline is:

```bash
python -m venv .venv
# Linux: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements-gpu.txt
```

Choose a current compatible wheel pair for newer hardware using the [official installer](https://pytorch.org/get-started/locally/) and [version pairs](https://docs.pytorch.org/get-started/previous-versions/). Stock torchvision NMS is required; no custom CUDA operator is bundled. Installation and memory use were not tested here.

## Prepare annotations

Obtain original SAR imagery and labels under their original terms. The article uses FG-SAD/Gaofen challenge data and an additional TerraSAR-X collection; the latter images and exact split membership are not supplied with this package. No training dataset is downloaded automatically.

Native manifests are JSON lists using **zero-based class IDs** and **continuous pixel xyxy** boxes:

```json
[{"image":"../images/scene01.png","group":"original-scene01","boxes":[[12,18,65,78]],"labels":[0]}]
```

Empty `boxes`/`labels` are valid negative images. The `group` must identify the original scene before patch extraction. Paths resolve relative to the manifest. Training, validation and test must have disjoint image paths and original-scene groups.

```bash
python prepare_data.py convert --format coco --images /data/images --labels /data/annotations.json --class-names A220 A330 "A320/321" Boeing737-800 Boeing787 ARJ216 other --output data/fg_sad/all.json
python prepare_data.py split --manifest data/fg_sad/all.json --output data/fg_sad --seed 42
```

The conversion tool also supports `--format voc` and `--format yolo`; `--labels` is then a matching annotation folder and `--image-glob "**/*.jpg"` selects your files. Use exact annotation class names and edit the config to agree. For existing patches add `--group-regex` with the first capture group identifying the original parent scene. The default split is train/validation/test = **70/10/20**, matching the paper's train/test/validation = 70/20/10 order. It operates on original groups rather than mixing patches from the same scene. See [DATASETS.md](docs/DATASETS.md).

## Train and resume

Edit the JSON data paths and label/class definitions first. The default model initializes randomly and does not download ImageNet weights. To follow the paper's backbone initialization, obtain a trusted Torchvision ResNet50 state dictionary and set `training.pretrained` to that local path. Full compatible backbone coverage is required and recorded.

```bash
python gpu.py doctor
python gpu.py train --dry-run
python gpu.py train
python run.py train --config configs/fg_sad.json --device cuda:0
python gpu.py train --precision fp16
python gpu.py train --resume artifacts/gpu/last.pt
```

The paper specifies ResNet50, ImageNet initialization, 512 crops, SGD and lr=0.001. Epoch count, batch size, momentum, weight decay, schedule, anchor settings and detailed SCC execution are implementation choices. `gpu_config.json` starts with batch 2/workers 0; `configs/fg_sad.json` uses batch 4/workers 4. Neither is a measured GPU-memory guarantee. The maximum two optimizer updates per training batch bound SCC retries; unsatisfied constraints are logged and do not cause an infinite loop. Ground-truth count/location information is used only on training batches.

Checkpoints restore the model, SGD optimizer, scheduler, AMP scaler, epoch, best validation AP50, Python/NumPy/PyTorch/CUDA RNG and DataLoader shuffle generator at epoch boundaries. Resume checks the original architecture, manifest entries, data and training settings. Initial pretrained weights are not reloaded on resume. Exact reproducibility across hardware/software or NMS ties is not guaranteed. `best.pt` is selected only by validation AP50.

For category-agnostic aircraft detection, explicitly collapse converted labels using `--single-class`, preserve the original source class list for conversion, and use `configs/aircraft_binary.json`. This changes the task and is not fine-grained FG-SAD evaluation.

## Validate and predict

```bash
python gpu.py validate --checkpoint artifacts/gpu/best.pt --manifest data/fg_sad/test.json --output artifacts/test_metrics.json
python gpu.py predict --checkpoint artifacts/gpu/best.pt --image /data/sar_image.tif --output artifacts/prediction
```

Original-size sliding-window inference shifts boxes back into the source coordinate system and applies global classwise NMS after merging tiles. Only one tile enters the GPU at a time. Predictions contain `input.png`, `detections.png`, `detections.json` and `metadata.json`. Load the input PNG and JSON into the viewer to inspect actual results. No target count or location labels are required for inference.

Evaluation reports classwise AP50/AP75 and mean AP50:95 with 101-point interpolation, plus precision/recall/F1 at an explicit confidence threshold. Matching is one-to-one within each image/class. The evaluator is not the official COCO API and does not implement crowd/area-range protocols. Counts, thresholds and absent-class handling are included in the report. No paper metrics are copied into generated results.

## Layout and checks

```text
scfnet/         Network modules, losses, SCC, data, inference and metrics
configs/        Fine-grained and category-agnostic aircraft profiles
docs/           Paper mapping, choices and dataset setup
assets/         Two real SAR publication examples and attribution
tools/          Static checks and target-machine numerical checks
gpu.py          doctor / train / validate / predict
run.py          Native train / evaluate / predict interface
demo.html       Offline real-imagery box viewer
demo.py         Optional compact detector exercise on procedural scenes
```

Static source/config/link/image checks and viewer JavaScript syntax are validated without importing model modules. A browser review also checked both real SAR examples, confidence control and reset; model boxes/counts remained absent, and no script errors were reported. Numerical target-machine checks are supplied in `tools/check_runtime.py`; see [VALIDATION.md](VALIDATION.md). No training, inference, model forward/backward, GPU probe, benchmark accuracy, timing or memory measurement was run locally.

Code: [MIT](LICENSE). Publication-derived example imagery has separate IEEE rights, identified in [THIRD_PARTY.md](THIRD_PARTY.md); it is not relicensed as MIT or Creative Commons. Original dataset terms remain separate.
