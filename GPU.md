# GPU training and validation

Create a Python 3.10/3.11 environment on the target machine. Install a matching CUDA PyTorch/torchvision pair before the other dependencies:

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements-gpu.txt
python gpu.py doctor
```

For hardware requiring newer wheels use the [official installer](https://pytorch.org/get-started/locally/) and [supported version pairs](https://docs.pytorch.org/get-started/previous-versions/). Torchvision must include its compiled NMS operator for the selected CPU/CUDA environment. No separate custom CUDA compilation is required by this package. Neither installation nor model memory was tested locally.

Edit `gpu_config.json` to set manifests, exact class order and SAR radiometric normalization. Its starting settings are full ResNet50, feature width 128, 2048-channel G-CAT, 512 crops, batch 2, workers 0 and FP32. Default initialization is random; a trusted local ResNet50 state dict is needed to use ImageNet weights as in the paper. `training.pretrained` resolves relative to the configuration file. There are no automatic downloads.

```bash
python gpu.py train --dry-run
python gpu.py train
python gpu.py train --precision fp16
python gpu.py train --resume artifacts/gpu/last.pt
python gpu.py validate --checkpoint artifacts/gpu/best.pt --manifest data/fg_sad/test.json
python gpu.py predict --checkpoint artifacts/gpu/best.pt --image /data/sar_image.tif
```

CUDA is required by the GPU launcher; CPU fallback is not silent. Native `run.py --device cpu` is available if deliberately selected. `--dry-run` does not import PyTorch or query a GPU. FP16 uses gradient scaling and BF16 requires hardware support. Decode and loss reductions use FP32. BatchNorm running statistics are fixed by default for small batches; affine parameters remain trainable.

For target-machine checks only:

```bash
python tools/check_runtime.py --device cuda:0
```

The runtime checker exercises compact-model gradients, EIoU, anchor assignment, SCC failure handling, NMS, metric matching, transformed boxes and tiled coordinates. It was not run during preparation. `python demo.py --device cuda:0` is a separate procedural compact-model exercise, not paper-data training.

If memory is insufficient, lower batch first and then crop/tile size or token grid explicitly. Width and G-CAT changes select a different architecture. SCC may perform two optimizer updates and extra post-update checks per batch; set a smaller bound or disable it only as an explicitly reported change. Scene-level evaluation can retain many merged detections in host RAM. No speed or memory promise is made. The maximum detections and pre-NMS top-k can cap dense-scene recall, so report them with results.
